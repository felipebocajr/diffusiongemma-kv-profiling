"""Report-aligned H100/FP8 validation benchmark for DiffusionGemma.

The v1-test benchmark is intentionally a validation gate, not the final
F16-versus-INT4 experiment and not a reproduction claim for the technical
report's multi-benchmark headline throughput.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import re
import shutil
import statistics
import threading
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from .capture_io import atomic_write_json, atomic_write_text, sha256_file, write_sha256sums

BENCHMARK_NAME = "v1-test benchmark"
BENCHMARK_ID = "v1_test_benchmark"
REPORT_URL = "https://arxiv.org/html/2608.00146v1"
TELEMETRY_SCHEMA_VERSION = 2
READABLE_TELEMETRY_SCHEMA_VERSIONS = frozenset({1, TELEMETRY_SCHEMA_VERSION})
VLLM_TELEMETRY_MARKER = "DGKV_V1_TEST_TELEMETRY_SCHEMA"
PERSISTENT_ROOT_ENV = "DGKV_PERSISTENT_ROOT"
MODEL_STAGE_MANIFEST = "dgkv-v1-test-model-manifest.json"
MIN_H100_MEMORY_BYTES = 80 * 10**9
MIN_VOLUME_FREE_BYTES = 25 * 1024**3

FP8_SOURCE_REPOSITORY = "google/diffusiongemma-26B-A4B-it"
FP8_MODEL_REPOSITORY = "RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic"
FP8_MODEL_REVISION = "3b3dae4697494da5a290e9c0461954449e76c4f5"
VLLM_VERSION = "0.24.0"
VLLM_REVISION = "ee0da84ab9e04ac7610e28580af62c365e898389"
PG19_REPOSITORY = "emozilla/pg19"
PG19_REVISION = "c021754c8e01c5b1cc83a1f549c1f97fbbb756b8"
PG19_SPLIT = "test"
IMAGE_PATTERN = re.compile(
    r"^ghcr\.io/felipebocajr/diffusiongemma-kv-profiling@sha256:[0-9a-f]{64}$"
)
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")


class V1TestBenchmarkError(RuntimeError):
    """Raised when the v1-test benchmark contract is not satisfied."""


@dataclass(frozen=True)
class V1TestBenchmarkConfig:
    source_repository: str
    model_repository: str
    model_revision: str
    quantization_method: str
    vllm_version: str
    vllm_revision: str
    model_runner: str
    cuda_architecture: int
    gpu_name_contains: str
    tensor_parallel_size: int
    max_num_seqs: int
    max_model_len: int
    gpu_memory_utilization: float
    attention_backend: str
    flash_attn_version: int
    kv_cache_dtype: str
    cpu_offload_gb: float
    seed: int
    batch_size: int
    input_tokens: int
    max_output_tokens: int
    canvas_length: int
    max_denoising_steps: int
    diffusion_sampler: str
    diffusion_entropy_bound: float
    confidence_threshold: float
    stability_threshold: int
    t_min: float
    t_max: float
    honor_eos: bool
    warmup_runs: int
    measurement_runs: int
    prompt_lock: str
    dataset_repository: str
    dataset_revision: str
    dataset_split: str
    document_index: int
    token_offset: int

    def engine_kwargs(self) -> dict[str, Any]:
        """Return the pinned vLLM API arguments for the validation run."""
        return {
            "model": self.model_repository,
            "revision": self.model_revision,
            "tokenizer_revision": self.model_revision,
            "trust_remote_code": False,
            "tensor_parallel_size": self.tensor_parallel_size,
            "dtype": (
                "float16" if self.kv_cache_dtype in ("fp16", "float16") else "auto"
            ),
            "seed": self.seed,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "cpu_offload_gb": self.cpu_offload_gb,
            "max_num_seqs": self.max_num_seqs,
            "max_model_len": self.max_model_len,
            "attention_config": {
                "backend": self.attention_backend,
                "flash_attn_version": self.flash_attn_version,
            },
            "kv_cache_dtype": (
                "float16" if self.kv_cache_dtype in ("fp16", "float16") else self.kv_cache_dtype
            ),
            "diffusion_config": {
                "canvas_length": self.canvas_length,
                "max_denoising_steps": self.max_denoising_steps,
            },
            "override_generation_config": {
                "max_new_tokens": None,
                "max_denoising_steps": self.max_denoising_steps,
                "t_min": self.t_min,
                "t_max": self.t_max,
                "confidence_threshold": self.confidence_threshold,
                "stability_threshold": self.stability_threshold,
                "sampler_config": {
                    "_cls_name": "EntropyBoundSamplerConfig",
                    "entropy_bound": self.diffusion_entropy_bound,
                },
            },
        }


def _mapping(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise V1TestBenchmarkError(f"{field} must be a mapping")
    return value


def _exact(value: object, expected: object, field: str) -> None:
    if value != expected:
        raise V1TestBenchmarkError(f"{field} must be {expected!r}; found {value!r}")


def _positive(value: object, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise V1TestBenchmarkError(f"{field} must be a positive number") from error
    if result <= 0:
        raise V1TestBenchmarkError(f"{field} must be a positive number")
    return result


def load_v1_test_config(path: Path) -> V1TestBenchmarkConfig:
    """Load the narrow, report-aligned v1-test contract and reject drift."""
    raw = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}, "config")
    _exact(raw.get("schema_version"), 1, "schema_version")
    _exact(raw.get("benchmark"), BENCHMARK_ID, "benchmark")
    model = _mapping(raw.get("model"), "model")
    runtime = _mapping(raw.get("runtime"), "runtime")
    generation = _mapping(raw.get("generation"), "generation")
    prompt = _mapping(raw.get("prompt"), "prompt")

    checks = (
        (model.get("source_repository"), FP8_SOURCE_REPOSITORY, "model.source_repository"),
        (model.get("repository"), FP8_MODEL_REPOSITORY, "model.repository"),
        (model.get("revision"), FP8_MODEL_REVISION, "model.revision"),
        (model.get("quantization_method"), "compressed-tensors", "model.quantization_method"),
        (model.get("weight_bits"), 8, "model.weight_bits"),
        (model.get("activation_bits"), 8, "model.activation_bits"),
        (model.get("activation_dynamic"), True, "model.activation_dynamic"),
        (runtime.get("engine"), "vllm", "runtime.engine"),
        (str(runtime.get("version")), VLLM_VERSION, "runtime.version"),
        (runtime.get("revision"), VLLM_REVISION, "runtime.revision"),
        (runtime.get("model_runner"), "v2", "runtime.model_runner"),
        (runtime.get("cuda_architecture"), 90, "runtime.cuda_architecture"),
        (runtime.get("gpu_name_contains"), "H100", "runtime.gpu_name_contains"),
        (runtime.get("tensor_parallel_size"), 1, "runtime.tensor_parallel_size"),
        (runtime.get("max_num_seqs"), 1, "runtime.max_num_seqs"),
        (runtime.get("max_model_len"), 5120, "runtime.max_model_len"),
        (runtime.get("attention_backend"), "FLASH_ATTN", "runtime.attention_backend"),
        (runtime.get("flash_attn_version"), 4, "runtime.flash_attn_version"),
        (runtime.get("kv_cache_dtype"), "fp16", "runtime.kv_cache_dtype"),
        (runtime.get("sampling_device"), "cuda", "runtime.sampling_device"),
        (runtime.get("cpu_offload_gb"), 0, "runtime.cpu_offload_gb"),
        (generation.get("seed"), 42, "generation.seed"),
        (generation.get("batch_size"), 1, "generation.batch_size"),
        (generation.get("input_tokens"), 4096, "generation.input_tokens"),
        (generation.get("max_output_tokens"), 1024, "generation.max_output_tokens"),
        (generation.get("canvas_length"), 256, "generation.canvas_length"),
        (generation.get("max_denoising_steps"), 48, "generation.max_denoising_steps"),
        (generation.get("diffusion_sampler"), "entropy_bound", "generation.diffusion_sampler"),
        (generation.get("diffusion_entropy_bound"), 0.1, "generation.diffusion_entropy_bound"),
        (generation.get("confidence_threshold"), 0.005, "generation.confidence_threshold"),
        (generation.get("stability_threshold"), 1, "generation.stability_threshold"),
        (generation.get("t_min"), 0.4, "generation.t_min"),
        (generation.get("t_max"), 0.8, "generation.t_max"),
        (generation.get("honor_eos"), True, "generation.honor_eos"),
        (generation.get("warmup_runs"), 1, "generation.warmup_runs"),
        (generation.get("measurement_runs"), 3, "generation.measurement_runs"),
        (prompt.get("dataset_repository"), PG19_REPOSITORY, "prompt.dataset_repository"),
        (prompt.get("dataset_revision"), PG19_REVISION, "prompt.dataset_revision"),
        (prompt.get("split"), PG19_SPLIT, "prompt.split"),
        (prompt.get("document_index"), 0, "prompt.document_index"),
        (prompt.get("token_offset"), 0, "prompt.token_offset"),
    )
    for actual, expected, field in checks:
        _exact(actual, expected, field)
    prompt_lock = str(prompt.get("lock_file", "")).strip()
    if not prompt_lock:
        raise V1TestBenchmarkError("prompt.lock_file must not be empty")
    utilization = _positive(runtime.get("gpu_memory_utilization"), "runtime.gpu_memory_utilization")
    if utilization != 0.85:
        raise V1TestBenchmarkError("runtime.gpu_memory_utilization must be 0.85")

    return V1TestBenchmarkConfig(
        source_repository=str(model["source_repository"]),
        model_repository=str(model["repository"]),
        model_revision=str(model["revision"]),
        quantization_method=str(model["quantization_method"]),
        vllm_version=str(runtime["version"]),
        vllm_revision=str(runtime["revision"]),
        model_runner=str(runtime["model_runner"]),
        cuda_architecture=int(runtime["cuda_architecture"]),
        gpu_name_contains=str(runtime["gpu_name_contains"]),
        tensor_parallel_size=int(runtime["tensor_parallel_size"]),
        max_num_seqs=int(runtime["max_num_seqs"]),
        max_model_len=int(runtime["max_model_len"]),
        gpu_memory_utilization=utilization,
        attention_backend=str(runtime["attention_backend"]),
        flash_attn_version=int(runtime["flash_attn_version"]),
        kv_cache_dtype=str(runtime["kv_cache_dtype"]),
        cpu_offload_gb=float(runtime["cpu_offload_gb"]),
        seed=int(generation["seed"]),
        batch_size=int(generation["batch_size"]),
        input_tokens=int(generation["input_tokens"]),
        max_output_tokens=int(generation["max_output_tokens"]),
        canvas_length=int(generation["canvas_length"]),
        max_denoising_steps=int(generation["max_denoising_steps"]),
        diffusion_sampler=str(generation["diffusion_sampler"]),
        diffusion_entropy_bound=float(generation["diffusion_entropy_bound"]),
        confidence_threshold=float(generation["confidence_threshold"]),
        stability_threshold=int(generation["stability_threshold"]),
        t_min=float(generation["t_min"]),
        t_max=float(generation["t_max"]),
        honor_eos=bool(generation["honor_eos"]),
        warmup_runs=int(generation["warmup_runs"]),
        measurement_runs=int(generation["measurement_runs"]),
        prompt_lock=prompt_lock,
        dataset_repository=str(prompt["dataset_repository"]),
        dataset_revision=str(prompt["dataset_revision"]),
        dataset_split=str(prompt["split"]),
        document_index=int(prompt["document_index"]),
        token_offset=int(prompt["token_offset"]),
    )


def token_ids_sha256(token_ids: list[int]) -> str:
    serialized = ",".join(str(item) for item in token_ids).encode("ascii")
    return hashlib.sha256(serialized).hexdigest()


def load_prompt_lock(path: Path, config: V1TestBenchmarkConfig) -> dict[str, Any]:
    """Load a token-ID-only PG-19 lock without retaining the book text."""
    payload = _mapping(json.loads(Path(path).read_text(encoding="utf-8")), "prompt lock")
    _exact(payload.get("schema_version"), 1, "prompt lock.schema_version")
    source = _mapping(payload.get("source"), "prompt lock.source")
    checks = (
        (source.get("dataset_repository"), config.dataset_repository, "prompt source.repository"),
        (source.get("dataset_revision"), config.dataset_revision, "prompt source.revision"),
        (source.get("split"), config.dataset_split, "prompt source.split"),
        (source.get("document_index"), config.document_index, "prompt source.document_index"),
        (source.get("token_offset"), config.token_offset, "prompt source.token_offset"),
        (payload.get("input_tokens"), config.input_tokens, "prompt lock.input_tokens"),
    )
    for actual, expected, field in checks:
        _exact(actual, expected, field)
    tokenizer = _mapping(payload.get("tokenizer"), "prompt lock.tokenizer")
    _exact(tokenizer.get("repository"), config.model_repository, "prompt tokenizer.repository")
    _exact(tokenizer.get("revision"), config.model_revision, "prompt tokenizer.revision")
    token_ids_raw = payload.get("token_ids")
    if not isinstance(token_ids_raw, list) or not all(isinstance(item, int) for item in token_ids_raw):
        raise V1TestBenchmarkError("prompt lock.token_ids must be a list of integers")
    token_ids = [int(item) for item in token_ids_raw]
    if len(token_ids) != config.input_tokens:
        raise V1TestBenchmarkError("prompt lock does not contain exactly 4096 token IDs")
    _exact(payload.get("token_ids_sha256"), token_ids_sha256(token_ids), "prompt lock.token_ids_sha256")
    return payload


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _is_safe_hf_snapshot_file(snapshot: Path, relative: Path) -> bool:
    """Accept a snapshot file or its standard same-model Hugging Face blob link."""
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        return False
    candidate = snapshot / relative
    if not candidate.is_file():
        return False
    target = candidate.resolve()
    blob_root = snapshot.parent.parent / "blobs"
    return _is_within(target, snapshot) or _is_within(target, blob_root)


def _snapshot_relative_path(config: V1TestBenchmarkConfig) -> Path:
    repository = config.model_repository.replace("/", "--")
    return Path("hub") / f"models--{repository}" / "snapshots" / config.model_revision


def _required_persistent_paths(output_root: Path) -> tuple[Path, Path]:
    root_raw = os.environ.get(PERSISTENT_ROOT_ENV, "")
    if not root_raw:
        raise V1TestBenchmarkError(f"{PERSISTENT_ROOT_ENV} must identify the mounted volume")
    root = Path(root_raw).resolve()
    if not root.is_dir():
        raise V1TestBenchmarkError(f"{PERSISTENT_ROOT_ENV} is not an existing directory")
    artifacts_root = root / "artifacts"
    if not _is_within(output_root, artifacts_root):
        raise V1TestBenchmarkError("output_root must be below the persistent volume artifacts directory")
    hf_home_raw = os.environ.get("HF_HOME", "")
    if not hf_home_raw:
        raise V1TestBenchmarkError("HF_HOME must be set below the persistent volume")
    hf_home = Path(hf_home_raw).resolve()
    if not _is_within(hf_home, root):
        raise V1TestBenchmarkError("HF_HOME must be below DGKV_PERSISTENT_ROOT")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise V1TestBenchmarkError("HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE must both be 1")
    return root, hf_home


def build_model_stage_manifest(
    cache_root: Path, config: V1TestBenchmarkConfig, snapshot: Path
) -> dict[str, Any]:
    """Describe a fully downloaded FP8 snapshot without retaining any credentials."""
    cache_root = Path(cache_root).resolve()
    snapshot = Path(snapshot).resolve()
    if not _is_within(snapshot, cache_root):
        raise V1TestBenchmarkError("staged snapshot must be below the Hugging Face cache root")
    expected = (cache_root / _snapshot_relative_path(config)).resolve()
    if snapshot != expected:
        raise V1TestBenchmarkError("staged snapshot path does not match the pinned model revision")
    files = [path for path in sorted(snapshot.rglob("*")) if path.is_file()]
    if not files:
        raise V1TestBenchmarkError("staged model snapshot contains no files")
    entries = [
        {
            "path": str(path.relative_to(snapshot)),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in files
    ]
    return {
        "schema_version": 1,
        "model_repository": config.model_repository,
        "model_revision": config.model_revision,
        "snapshot_relative_path": str(_snapshot_relative_path(config)),
        "files": entries,
        "total_bytes": sum(int(entry["size_bytes"]) for entry in entries),
    }


def validate_offline_model_stage(
    output_root: Path, config: V1TestBenchmarkConfig
) -> dict[str, Any]:
    """Fail closed unless the entire pinned model is present and checked on the volume."""
    root, hf_home = _required_persistent_paths(output_root)
    manifest_path = hf_home / MODEL_STAGE_MANIFEST
    if not manifest_path.is_file():
        raise V1TestBenchmarkError("offline model-stage manifest is missing")
    manifest = _mapping(json.loads(manifest_path.read_text(encoding="utf-8")), "model-stage manifest")
    _exact(manifest.get("schema_version"), 1, "model-stage manifest.schema_version")
    _exact(manifest.get("model_repository"), config.model_repository, "model-stage manifest.repository")
    _exact(manifest.get("model_revision"), config.model_revision, "model-stage manifest.revision")
    _exact(
        manifest.get("snapshot_relative_path"),
        str(_snapshot_relative_path(config)),
        "model-stage manifest.snapshot_relative_path",
    )
    snapshot = hf_home / _snapshot_relative_path(config)
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise V1TestBenchmarkError("model-stage manifest.files must be a non-empty list")
    total_bytes = 0
    for entry in files:
        item = _mapping(entry, "model-stage manifest file")
        relative = Path(str(item.get("path", "")))
        candidate = snapshot / relative
        if not _is_safe_hf_snapshot_file(snapshot, relative):
            raise V1TestBenchmarkError("offline model-stage file is missing or escapes its snapshot")
        size = int(item.get("size_bytes", -1))
        if candidate.stat().st_size != size:
            raise V1TestBenchmarkError(f"offline model-stage size mismatch: {relative}")
        if sha256_file(candidate) != item.get("sha256"):
            raise V1TestBenchmarkError(f"offline model-stage checksum mismatch: {relative}")
        total_bytes += size
    _exact(manifest.get("total_bytes"), total_bytes, "model-stage manifest.total_bytes")
    free_bytes = shutil.disk_usage(root).free
    if free_bytes < MIN_VOLUME_FREE_BYTES:
        raise V1TestBenchmarkError("persistent volume has less than 25 GiB free after model staging")
    return {
        "persistent_root": str(root),
        "hf_home": str(hf_home),
        "stage_manifest": str(manifest_path),
        "stage_manifest_sha256": sha256_file(manifest_path),
        "snapshot": str(snapshot),
        "model_bytes": total_bytes,
        "free_bytes": free_bytes,
    }


def validate_fp8_model_config(payload: Mapping[str, Any]) -> None:
    """Prove that the selected artifact contains FP8 weights and dynamic FP8 activations."""
    _exact(payload.get("architectures"), ["DiffusionGemmaForBlockDiffusion"], "architectures")
    quantization = _mapping(payload.get("quantization_config"), "quantization_config")
    _exact(quantization.get("quant_method"), "compressed-tensors", "quantization_config.quant_method")
    _exact(quantization.get("quantization_status"), "compressed", "quantization_status")
    groups = _mapping(quantization.get("config_groups"), "quantization_config.config_groups")
    if not groups:
        raise V1TestBenchmarkError("FP8 config has no quantization groups")
    for name, raw_group in groups.items():
        group = _mapping(raw_group, f"quantization group {name}")
        weights = _mapping(group.get("weights"), f"{name}.weights")
        activations = _mapping(group.get("input_activations"), f"{name}.input_activations")
        _exact(weights.get("num_bits"), 8, f"{name}.weights.num_bits")
        _exact(weights.get("type"), "float", f"{name}.weights.type")
        _exact(weights.get("dynamic"), False, f"{name}.weights.dynamic")
        _exact(activations.get("num_bits"), 8, f"{name}.input_activations.num_bits")
        _exact(activations.get("type"), "float", f"{name}.input_activations.type")
        _exact(activations.get("dynamic"), True, f"{name}.input_activations.dynamic")


def validate_resolved_generation_config(
    payload: Mapping[str, Any], config: V1TestBenchmarkConfig
) -> None:
    """Reject a model/runtime sampler that differs from the report-aligned contract."""
    sampler = _mapping(payload.get("sampler_config"), "generation_config.sampler_config")
    sampler_name = str(sampler.get("_cls_name", ""))
    if "EntropyBound" not in sampler_name:
        raise V1TestBenchmarkError("generation_config must resolve an EntropyBound sampler")
    checks = (
        (payload.get("max_denoising_steps"), config.max_denoising_steps, "max_denoising_steps"),
        (payload.get("t_min"), config.t_min, "t_min"),
        (payload.get("t_max"), config.t_max, "t_max"),
        (payload.get("confidence_threshold"), config.confidence_threshold, "confidence_threshold"),
        (payload.get("stability_threshold"), config.stability_threshold, "stability_threshold"),
        (sampler.get("entropy_bound"), config.diffusion_entropy_bound, "sampler_config.entropy_bound"),
    )
    for actual, expected, field in checks:
        _exact(actual, expected, f"generation_config.{field}")


def _validate_image_inputs(image_reference: str, source_commit: str) -> None:
    if not IMAGE_PATTERN.fullmatch(image_reference):
        raise V1TestBenchmarkError("image reference must be the immutable private GHCR digest")
    if not COMMIT_PATTERN.fullmatch(source_commit):
        raise V1TestBenchmarkError("source commit must contain 40 lowercase hexadecimal characters")


def _validate_platform(torch: Any, config: V1TestBenchmarkConfig) -> dict[str, Any]:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise V1TestBenchmarkError("the v1-test benchmark requires exactly one CUDA GPU")
    name = str(torch.cuda.get_device_name(0))
    capability = tuple(int(item) for item in torch.cuda.get_device_capability(0))
    if config.gpu_name_contains not in name or capability != (9, 0):
        raise V1TestBenchmarkError(
            f"expected one H100 with compute capability 9.0; found {name} sm_{capability[0]}{capability[1]}"
        )
    properties = torch.cuda.get_device_properties(0)
    memory_total_bytes = int(properties.total_memory)
    if memory_total_bytes < MIN_H100_MEMORY_BYTES:
        raise V1TestBenchmarkError("the v1-test benchmark requires at least 80 GB of H100 memory")
    return {
        "count": 1,
        "name": name,
        "compute_capability": "9.0",
        "memory_total_bytes": memory_total_bytes,
        "memory_total_gib": memory_total_bytes / 1024**3,
    }


def _validate_gpu_runtime_isolation(pynvml_module: Any | None = None) -> dict[str, str]:
    """Reject a target H100 that already has a compute workload attached."""
    if pynvml_module is None:
        try:
            import pynvml as pynvml_module
        except ImportError as error:
            raise V1TestBenchmarkError("pynvml is required for H100 preflight") from error
    pynvml_module.nvmlInit()
    try:
        handle = pynvml_module.nvmlDeviceGetHandleByIndex(0)
        driver = pynvml_module.nvmlSystemGetDriverVersion()
        process_getter = getattr(pynvml_module, "nvmlDeviceGetComputeRunningProcesses_v3", None)
        if process_getter is None:
            process_getter = pynvml_module.nvmlDeviceGetComputeRunningProcesses
        processes = process_getter(handle)
    finally:
        pynvml_module.nvmlShutdown()
    if processes:
        raise V1TestBenchmarkError("the H100 already has compute processes; use an isolated Pod")
    return {"driver_version": str(driver.decode() if isinstance(driver, bytes) else driver)}


def _validate_sampler_source() -> dict[str, str | int]:
    from vllm.model_executor.models import diffusion_gemma

    source_path = Path(inspect.getsourcefile(diffusion_gemma) or "")
    if not source_path.is_file():
        raise V1TestBenchmarkError("unable to inspect the DiffusionGemma sampler source")
    source = source_path.read_text(encoding="utf-8")
    banned = ("logits.cpu(", "logits.numpy(", "logits.detach().cpu(")
    detected = [needle for needle in banned if needle in source]
    if detected:
        raise V1TestBenchmarkError(f"GPU sampler source contains forbidden logits readback: {detected}")
    marker = getattr(diffusion_gemma, VLLM_TELEMETRY_MARKER, None)
    if marker != TELEMETRY_SCHEMA_VERSION:
        raise V1TestBenchmarkError("the installed vLLM lacks the v1-test telemetry patch")
    return {
        "path": str(source_path),
        "sha256": sha256_file(source_path),
        "telemetry_schema_version": int(marker),
    }


def _resolved_attention_backend(backend: Any) -> tuple[str, str]:
    name = str(getattr(backend, "name", backend))
    implementation = str(getattr(backend, "value", backend))
    return name, implementation


def _validate_resolved_cache_dtype(value: Any) -> str:
    resolved = str(value)
    normalized = resolved.lower()
    if "fp16" not in normalized and "float16" not in normalized:
        raise V1TestBenchmarkError(f"resolved KV cache dtype must be fp16; found {resolved}")
    return resolved


def _initialize_engine(
    config_path: Path, config: V1TestBenchmarkConfig, output_root: Path
) -> dict[str, Any]:
    """Validate the offline runtime and create an engine without generating text."""
    storage = validate_offline_model_stage(output_root, config)
    import torch
    import vllm
    from transformers import AutoConfig, GenerationConfig
    from vllm import LLM, SamplingParams
    from vllm.v1.attention.backends.fa_utils import is_fa_version_supported

    installed_vllm = importlib.metadata.version("vllm")
    if installed_vllm != config.vllm_version or str(vllm.__version__) != config.vllm_version:
        raise V1TestBenchmarkError(f"expected vLLM {config.vllm_version}; found {installed_vllm}")
    gpu = _validate_platform(torch, config)
    gpu.update(_validate_gpu_runtime_isolation())
    if not is_fa_version_supported(4):
        raise V1TestBenchmarkError("the installed vLLM FlashAttention extension does not support FA4")
    sampler_source = _validate_sampler_source()

    hf_config = AutoConfig.from_pretrained(
        config.model_repository,
        revision=config.model_revision,
        trust_remote_code=False,
        local_files_only=True,
    )
    resolved_revision = str(getattr(hf_config, "_commit_hash", ""))
    if resolved_revision != config.model_revision:
        raise V1TestBenchmarkError(f"model resolved to {resolved_revision!r}, not the pinned revision")
    validate_fp8_model_config(hf_config.to_dict())
    generation_config = GenerationConfig.from_pretrained(
        config.model_repository,
        revision=config.model_revision,
        local_files_only=True,
    )
    validate_resolved_generation_config(generation_config.to_dict(), config)

    lock_path = (Path(config_path).parents[1] / config.prompt_lock).resolve()
    prompt_lock = load_prompt_lock(lock_path, config)
    prompt_ids = [int(item) for item in prompt_lock["token_ids"]]
    llm = LLM(**config.engine_kwargs())
    vllm_config = llm.llm_engine.vllm_config
    attention = vllm_config.attention_config
    backend, backend_path = _resolved_attention_backend(attention.backend)
    if backend != config.attention_backend or attention.flash_attn_version != 4:
        raise V1TestBenchmarkError(
            "resolved attention backend is "
            f"{backend} ({backend_path})/FA{attention.flash_attn_version}"
        )
    cache_dtype = _validate_resolved_cache_dtype(vllm_config.cache_config.cache_dtype)
    return {
        "config": config,
        "storage": storage,
        "torch": torch,
        "sampling_params_type": SamplingParams,
        "llm": llm,
        "installed_vllm": installed_vllm,
        "gpu": gpu,
        "sampler_source": sampler_source,
        "resolved_revision": resolved_revision,
        "generation_config": generation_config,
        "prompt_lock": prompt_lock,
        "prompt_ids": prompt_ids,
        "backend": backend,
        "backend_path": backend_path,
        "attention": attention,
        "cache_dtype": cache_dtype,
    }


class _NvmlMonitor:
    """Low-frequency GPU-utilization sampling without touching model tensors."""

    def __init__(self, interval_seconds: float = 0.2) -> None:
        try:
            import pynvml
        except ImportError as error:
            raise V1TestBenchmarkError("pynvml is required to record GPU utilization") from error
        self._pynvml = pynvml
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._samples: list[dict[str, int]] = []
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        try:
            handle = self._pynvml.nvmlDeviceGetHandleByIndex(0)
            while not self._stop.is_set():
                utilization = self._pynvml.nvmlDeviceGetUtilizationRates(handle)
                memory = self._pynvml.nvmlDeviceGetMemoryInfo(handle)
                self._samples.append(
                    {
                        "gpu_percent": int(utilization.gpu),
                        "memory_percent": int(utilization.memory),
                        "memory_used_bytes": int(memory.used),
                    }
                )
                self._stop.wait(self._interval)
        except Exception as error:  # pragma: no cover - requires an NVML failure
            self._error = error

    def start(self) -> None:
        self._pynvml.nvmlInit()
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=5)
        self._pynvml.nvmlShutdown()
        if self._error is not None:
            raise V1TestBenchmarkError("NVML utilization sampling failed") from self._error
        if not self._samples:
            raise V1TestBenchmarkError("NVML recorded no utilization samples")
        gpu = [sample["gpu_percent"] for sample in self._samples]
        memory = [sample["memory_used_bytes"] for sample in self._samples]
        return {
            "sample_interval_seconds": self._interval,
            "sample_count": len(self._samples),
            "gpu_utilization_mean_percent": statistics.fmean(gpu),
            "gpu_utilization_max_percent": max(gpu),
            "memory_used_max_bytes": max(memory),
        }


def _load_telemetry_record(path: Path, request_id: str, timeout_seconds: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    while True:
        if path.is_file():
            # Read as strict JSONL.  A global backslash-n substitution used to
            # run here; json.dumps writes an embedded newline as the two-character
            # escape, so that substitution would split such a record across lines
            # and make it unparseable.  No field carries free text today, which is
            # the only reason it never corrupted a run.
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                payload = _mapping(json.loads(line), "vLLM telemetry record")
                rec_id = str(payload.get("request_id"))
                if rec_id == request_id or rec_id.startswith(f"{request_id}-"):
                    schema_version = payload.get("schema_version")
                    if schema_version not in READABLE_TELEMETRY_SCHEMA_VERSIONS:
                        raise V1TestBenchmarkError(
                            "telemetry.schema_version must be one of "
                            f"{sorted(READABLE_TELEMETRY_SCHEMA_VERSIONS)!r}; "
                            f"found {schema_version!r}"
                        )
                    return payload
        if time.monotonic() >= deadline:
            raise V1TestBenchmarkError(f"missing v1-test telemetry for request {request_id!r}")
        time.sleep(0.05)


def derive_metrics(
    *,
    output_tokens: int,
    generation_seconds: float,
    telemetry: Mapping[str, Any],
    config: V1TestBenchmarkConfig,
) -> dict[str, float | int]:
    """Compute observed and report-style throughput from completed-request telemetry."""
    if output_tokens <= 0 or output_tokens > config.max_output_tokens:
        raise V1TestBenchmarkError("output token count must be between 1 and the configured maximum")
    if generation_seconds <= 0:
        raise V1TestBenchmarkError("generation wall time must be positive")
    finalized = int(telemetry.get("finalized_tokens", -1))
    if finalized != output_tokens:
        raise V1TestBenchmarkError(
            f"telemetry finalized {finalized} tokens, but vLLM returned {output_tokens}"
        )
    denoising_forwards = int(telemetry.get("denoising_forwards", 0))
    causal_encoder_forwards = int(telemetry.get("causal_encoder_forwards", -1))
    if denoising_forwards <= 0 or causal_encoder_forwards <= 0:
        raise V1TestBenchmarkError("telemetry contains invalid forward counters")
    prefill_seconds = _positive(telemetry.get("prefill_wall_seconds"), "telemetry.prefill_wall_seconds")
    denoise_seconds = _positive(telemetry.get("denoise_wall_seconds"), "telemetry.denoise_wall_seconds")
    append_seconds = _positive(
        telemetry.get("causal_append_wall_seconds"), "telemetry.causal_append_wall_seconds"
    )
    minimum_canvases = math.ceil(output_tokens / config.canvas_length)
    canvases = causal_encoder_forwards
    if canvases != minimum_canvases:
        raise V1TestBenchmarkError(
            "telemetry causal encoder forwards do not match the finalized canvas count"
        )
    report_append_forwards = max(canvases - 1, 0)
    report_forward_equivalents = denoising_forwards + report_append_forwards
    actual_forward_equivalents = denoising_forwards + causal_encoder_forwards
    decode_seconds = denoise_seconds + append_seconds
    tpf = output_tokens / report_forward_equivalents
    t_fwd_denoise = denoise_seconds / denoising_forwards
    t_fwd_effective = decode_seconds / actual_forward_equivalents
    metrics: dict[str, float | int] = {
        "finalized_output_tokens": output_tokens,
        "canvases": canvases,
        "denoising_forwards": denoising_forwards,
        "causal_encoder_forwards": causal_encoder_forwards,
        "report_causal_append_forwards": report_append_forwards,
        "report_forward_equivalents": report_forward_equivalents,
        "actual_forward_equivalents": actual_forward_equivalents,
        "prefill_wall_seconds": prefill_seconds,
        "denoise_wall_seconds": denoise_seconds,
        "causal_append_wall_seconds": append_seconds,
        "decode_wall_seconds": decode_seconds,
        "generation_wall_seconds": generation_seconds,
        "tpf": tpf,
        "t_fwd_denoise_seconds": t_fwd_denoise,
        "t_fwd_effective_seconds": t_fwd_effective,
        "tps_observed": output_tokens / generation_seconds,
        "tps_report_style": tpf / t_fwd_denoise,
        "tps_decode_effective": output_tokens / decode_seconds,
    }
    for source_key, target_key in (
        ("prefill_cuda_seconds", "prefill_cuda_seconds"),
        ("denoise_cuda_seconds", "denoise_cuda_seconds"),
        ("causal_append_cuda_seconds", "causal_append_cuda_seconds"),
    ):
        value = telemetry.get(source_key)
        if value is not None:
            metrics[target_key] = _positive(value, f"telemetry.{source_key}")
    if "denoise_cuda_seconds" in metrics:
        metrics["t_fwd_denoise_cuda_seconds"] = (
            float(metrics["denoise_cuda_seconds"]) / denoising_forwards
        )
    return metrics


def _one_generation(
    llm: Any,
    sampling_params: Any,
    token_ids: list[int],
    telemetry_path: Path,
    config: V1TestBenchmarkConfig,
) -> dict[str, Any]:
    started = time.perf_counter()
    outputs = llm.generate({"prompt_token_ids": token_ids}, sampling_params, use_tqdm=False)
    generation_seconds = time.perf_counter() - started
    if len(outputs) != 1 or len(outputs[0].outputs) != 1:
        raise V1TestBenchmarkError("batch size 1 must return exactly one completion")
    request = outputs[0]
    completion = request.outputs[0]
    generated_ids = [int(item) for item in completion.token_ids]
    telemetry = _load_telemetry_record(telemetry_path, str(request.request_id))
    metrics = derive_metrics(
        output_tokens=len(generated_ids),
        generation_seconds=generation_seconds,
        telemetry=telemetry,
        config=config,
    )
    return {
        **metrics,
        "request_id": str(request.request_id),
        "finish_reason": str(getattr(completion, "finish_reason", "")),
        "stop_reason": str(getattr(completion, "stop_reason", "")),
        "generated_token_ids": generated_ids,
        "generated_token_ids_sha256": token_ids_sha256(generated_ids),
        "telemetry": telemetry,
    }


def summarize_measurements(measurements: list[Mapping[str, Any]]) -> dict[str, float]:
    if len(measurements) != 3:
        raise V1TestBenchmarkError("the v1-test benchmark requires exactly three measurements")
    summary: dict[str, float] = {}
    for name in (
        "tps_observed",
        "tpf",
        "t_fwd_denoise_seconds",
        "tps_report_style",
        "t_fwd_effective_seconds",
        "tps_decode_effective",
        "generation_wall_seconds",
    ):
        values = [float(item[name]) for item in measurements]
        summary[f"{name}_median"] = statistics.median(values)
        summary[f"{name}_min"] = min(values)
        summary[f"{name}_max"] = max(values)
    return summary


def _artifact_readme(summary: Mapping[str, Any], profile_cuda: bool) -> str:
    return f"""# H100/FP8 v1-test benchmark

This artifact is a **v1 validation**, not the complete/final experiment and not a
direct reproduction of the DiffusionGemma report's 1,456 TPS headline. That
headline combines a seven-benchmark TPF aggregate with a PG-19 forward-time
microbenchmark. See {REPORT_URL}.

The artifact reports both end-to-end `TPS_observed` and derived
`TPS_report_style = TPF / t_fwd_denoise`. The latter is explicitly derived,
while `TPS_decode_effective` exposes the measured decode-side wall time.

- Median observed TPS: {summary['tps_observed_median']:.3f}
- Median TPF: {summary['tpf_median']:.3f}
- Median report-style TPS: {summary['tps_report_style_median']:.3f}
- CUDA profile captured: {'yes' if profile_cuda else 'no'}
"""


def _runtime_manifest(
    initialized: Mapping[str, Any],
    *,
    mode: str,
    image_reference: str,
    source_commit: str,
) -> dict[str, Any]:
    """Return the common, non-secret evidence for a preflight or smoke artifact."""
    config = initialized["config"]
    return {
        "schema_version": 1,
        "benchmark": BENCHMARK_ID,
        "benchmark_name": BENCHMARK_NAME,
        "mode": mode,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "image_reference": image_reference,
        "source_commit": source_commit,
        "model": {
            "repository": config.model_repository,
            "revision": initialized["resolved_revision"],
            "quantization_method": config.quantization_method,
        },
        "runtime": {
            "vllm_version": initialized["installed_vllm"],
            "vllm_revision": config.vllm_revision,
            "torch_version": str(initialized["torch"].__version__),
            "torch_cuda": str(initialized["torch"].version.cuda),
            "attention_backend": initialized["backend"],
            "attention_backend_path": initialized["backend_path"],
            "flash_attn_version": int(initialized["attention"].flash_attn_version),
            "kv_cache_dtype": initialized["cache_dtype"],
            "sampler_source": initialized["sampler_source"],
            "resolved_generation_config": initialized["generation_config"].to_dict(),
        },
        "gpu": initialized["gpu"],
        "offline_model_stage": initialized["storage"],
        "prompt": {
            "token_count": len(initialized["prompt_ids"]),
            "token_ids_sha256": token_ids_sha256(initialized["prompt_ids"]),
        },
    }


def run_v1_test_preflight(
    config_path: Path,
    output_root: Path,
    *,
    image_reference: str | None = None,
    source_commit: str | None = None,
) -> Path:
    """Initialize and validate the target engine without generating any text."""
    config = load_v1_test_config(config_path)
    output_root = Path(output_root).resolve()
    image_reference = image_reference or os.environ.get("DGKV_IMAGE_REFERENCE", "")
    source_commit = source_commit or os.environ.get("DGKV_SOURCE_COMMIT", "")
    _validate_image_inputs(image_reference, source_commit)
    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "1":
        raise V1TestBenchmarkError("VLLM_USE_V2_MODEL_RUNNER must be 1")
    initialized = _initialize_engine(config_path, config, output_root)
    manifest = _runtime_manifest(
        initialized, mode="preflight", image_reference=image_reference, source_commit=source_commit
    )
    manifest["generated_text"] = False
    manifest_path = output_root / "results" / "preflight_manifest.json"
    atomic_write_json(manifest_path, manifest)
    write_sha256sums(output_root, [manifest_path])
    del initialized["llm"]
    initialized["torch"].cuda.empty_cache()
    return manifest_path


def run_v1_test_smoke(
    config_path: Path,
    output_root: Path,
    *,
    image_reference: str | None = None,
    source_commit: str | None = None,
) -> Path:
    """Run one explicitly non-timed generation in a separate H100 process."""
    config = load_v1_test_config(config_path)
    output_root = Path(output_root).resolve()
    image_reference = image_reference or os.environ.get("DGKV_IMAGE_REFERENCE", "")
    source_commit = source_commit or os.environ.get("DGKV_SOURCE_COMMIT", "")
    _validate_image_inputs(image_reference, source_commit)
    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "1":
        raise V1TestBenchmarkError("VLLM_USE_V2_MODEL_RUNNER must be 1")
    telemetry_path = output_root / "raw" / "vllm_telemetry.jsonl"
    if telemetry_path.exists():
        raise V1TestBenchmarkError(f"refusing to mix telemetry into existing file: {telemetry_path}")
    os.environ["DGKV_V1_TELEMETRY_PATH"] = str(telemetry_path)
    os.environ["DGKV_V1_TELEMETRY_PROFILE"] = "0"
    initialized = _initialize_engine(config_path, config, output_root)
    sampling = initialized["sampling_params_type"](
        max_tokens=config.max_output_tokens,
        ignore_eos=False,
        seed=config.seed,
    )
    smoke = _one_generation(
        initialized["llm"], sampling, initialized["prompt_ids"], telemetry_path, config
    )
    if not smoke["finish_reason"]:
        raise V1TestBenchmarkError("smoke generation did not report a finish reason")
    manifest = _runtime_manifest(
        initialized, mode="smoke", image_reference=image_reference, source_commit=source_commit
    )
    manifest["generated_text"] = True
    manifest["timed_benchmark"] = False
    manifest["smoke"] = smoke
    result_path = output_root / "results" / "smoke.json"
    manifest_path = output_root / "results" / "smoke_manifest.json"
    atomic_write_json(result_path, smoke)
    atomic_write_json(manifest_path, manifest)
    write_sha256sums(output_root, [telemetry_path, result_path, manifest_path])
    return manifest_path


def run_v1_test_benchmark(
    config_path: Path,
    output_root: Path,
    *,
    image_reference: str | None = None,
    source_commit: str | None = None,
    profile_cuda: bool = False,
) -> Path:
    """Run one excluded warmup plus three PG-19 measurements in one engine."""
    config = load_v1_test_config(config_path)
    output_root = Path(output_root).resolve()
    image_reference = image_reference or os.environ.get("DGKV_IMAGE_REFERENCE", "")
    source_commit = source_commit or os.environ.get("DGKV_SOURCE_COMMIT", "")
    _validate_image_inputs(image_reference, source_commit)
    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "1":
        raise V1TestBenchmarkError("VLLM_USE_V2_MODEL_RUNNER must be 1")

    telemetry_path = output_root / "raw" / "vllm_telemetry.jsonl"
    if telemetry_path.exists():
        raise V1TestBenchmarkError(f"refusing to mix telemetry into existing file: {telemetry_path}")
    configured_telemetry = os.environ.get("DGKV_V1_TELEMETRY_PATH")
    if configured_telemetry and Path(configured_telemetry).resolve() != telemetry_path:
        raise V1TestBenchmarkError("DGKV_V1_TELEMETRY_PATH must target this artifact")
    os.environ["DGKV_V1_TELEMETRY_PATH"] = str(telemetry_path)
    os.environ["DGKV_V1_TELEMETRY_PROFILE"] = "1" if profile_cuda else "0"
    initialized = _initialize_engine(config_path, config, output_root)
    llm = initialized["llm"]
    sampling_params_type = initialized["sampling_params_type"]
    prompt_ids = initialized["prompt_ids"]

    # Deliberately omit SamplingParams.temperature: DiffusionGemma's custom
    # sampler resolves its schedule from generation_config instead.
    sampling = sampling_params_type(
        max_tokens=config.max_output_tokens,
        ignore_eos=False,
        seed=config.seed,
    )
    warmups = [
        _one_generation(llm, sampling, prompt_ids, telemetry_path, config)
        for _ in range(config.warmup_runs)
    ]

    monitor = _NvmlMonitor()
    monitor.start()
    try:
        measurements = [
            _one_generation(llm, sampling, prompt_ids, telemetry_path, config)
            for _ in range(config.measurement_runs)
        ]
    finally:
        utilization = monitor.stop()

    results = output_root / "results"
    paths: list[Path] = []
    for index, measurement in enumerate(measurements, start=1):
        destination = results / f"measurement_{index:02d}.json"
        atomic_write_json(destination, {"schema_version": 1, "run_index": index, **measurement})
        paths.append(destination)
    prompt_destination = output_root / "input" / "pg19_prompt_lock.json"
    atomic_write_json(prompt_destination, initialized["prompt_lock"])
    paths.append(prompt_destination)

    summary = summarize_measurements(measurements)
    manifest = {
        "schema_version": 1,
        "benchmark": BENCHMARK_ID,
        "benchmark_name": BENCHMARK_NAME,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "validation_only": True,
        "not_final_experiment_benchmark": True,
        "not_report_headline_reproduction": True,
        "technical_report_url": REPORT_URL,
        "image_reference": image_reference,
        "source_commit": source_commit,
        "model": {
            "source_repository": config.source_repository,
            "repository": config.model_repository,
            "revision": initialized["resolved_revision"],
            "quantization_method": config.quantization_method,
        },
        "runtime": {
            "vllm_version": initialized["installed_vllm"],
            "vllm_revision": config.vllm_revision,
            "model_runner": config.model_runner,
            "torch_version": str(initialized["torch"].__version__),
            "torch_cuda": str(initialized["torch"].version.cuda),
            "attention_backend": initialized["backend"],
            "attention_backend_path": initialized["backend_path"],
            "flash_attn_version": int(initialized["attention"].flash_attn_version),
            "kv_cache_dtype": initialized["cache_dtype"],
            "sampler_source": initialized["sampler_source"],
            "resolved_generation_config": initialized["generation_config"].to_dict(),
            "sampling_params": {
                "max_tokens": config.max_output_tokens,
                "ignore_eos": False,
                "seed": config.seed,
                "temperature_override": None,
            },
        },
        "gpu": initialized["gpu"],
        "offline_model_stage": initialized["storage"],
        "prompt": {
            "lock_path": str(prompt_destination.relative_to(output_root)),
            "lock_sha256": sha256_file(prompt_destination),
            "token_count": len(prompt_ids),
            "token_ids_sha256": token_ids_sha256(prompt_ids),
            "source": initialized["prompt_lock"]["source"],
            "document": initialized["prompt_lock"]["document"],
            "tokenizer": initialized["prompt_lock"]["tokenizer"],
        },
        "protocol": asdict(config),
        "warmup": {
            "excluded": True,
            "runs": len(warmups),
            "generation_wall_seconds": [item["generation_wall_seconds"] for item in warmups],
        },
        "summary": summary,
        "gpu_monitor": utilization,
        "telemetry": {
            "path": str(telemetry_path.relative_to(output_root)),
            "profile_cuda": profile_cuda,
            "sha256": sha256_file(telemetry_path),
        },
    }
    manifest_path = results / "v1_test_manifest.json"
    atomic_write_json(manifest_path, manifest)
    readme_path = output_root / "README.md"
    atomic_write_text(readme_path, _artifact_readme(summary, profile_cuda))
    paths.extend((telemetry_path, manifest_path, readme_path))
    write_sha256sums(output_root, paths)
    return manifest_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/h100_fp8_v1_test.yaml")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--image-reference")
    parser.add_argument("--source-commit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preflight",
        action="store_true",
        help="initialize and validate the offline H100 runtime without generating text",
    )
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="run one non-timed generation in a separate smoke artifact",
    )
    parser.add_argument(
        "--profile-cuda",
        action="store_true",
        help="enable separate CUDA-event profiling; do not use this output as the timed result",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.profile_cuda and (args.preflight or args.smoke):
        raise V1TestBenchmarkError("--profile-cuda is only valid for the timed benchmark")
    if args.preflight:
        destination = run_v1_test_preflight(
            Path(args.config),
            Path(args.output_root),
            image_reference=args.image_reference,
            source_commit=args.source_commit,
        )
    elif args.smoke:
        destination = run_v1_test_smoke(
            Path(args.config),
            Path(args.output_root),
            image_reference=args.image_reference,
            source_commit=args.source_commit,
        )
    else:
        destination = run_v1_test_benchmark(
            Path(args.config),
            Path(args.output_root),
            image_reference=args.image_reference,
            source_commit=args.source_commit,
            profile_cuda=args.profile_cuda,
        )
    print(destination)


if __name__ == "__main__":
    main()
