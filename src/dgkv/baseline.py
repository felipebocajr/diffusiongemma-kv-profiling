"""Pinned H100/FP8/vLLM baseline gate for the DiffusionGemma experiment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import os
import re
import statistics
import threading
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from .capture_io import atomic_write_json, sha256_file, write_sha256sums

FP8_SOURCE_REPOSITORY = "google/diffusiongemma-26B-A4B-it"
FP8_MODEL_REPOSITORY = "RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic"
FP8_MODEL_REVISION = "3b3dae4697494da5a290e9c0461954449e76c4f5"
VLLM_VERSION = "0.24.0"
VLLM_REVISION = "ee0da84ab9e04ac7610e28580af62c365e898389"
IMAGE_PATTERN = re.compile(
    r"^ghcr\.io/felipebocajr/diffusiongemma-kv-profiling@sha256:[0-9a-f]{64}$"
)
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")


class BaselineError(RuntimeError):
    """Raised when the Phase 0 baseline contract is not satisfied."""


@dataclass(frozen=True)
class BaselineConfig:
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
    cpu_offload_gb: float
    seed: int
    batch_size: int
    input_tokens: int
    output_tokens: int
    canvas_length: int
    max_denoising_steps: int
    diffusion_sampler: str
    diffusion_entropy_bound: float
    temperature: float
    ignore_eos: bool
    warmup_runs: int
    measurement_runs: int
    prompt_seed: str

    def engine_kwargs(self) -> dict[str, Any]:
        """Return only arguments supported by the pinned vLLM LLM API."""
        return {
            "model": self.model_repository,
            "revision": self.model_revision,
            "tokenizer_revision": self.model_revision,
            "trust_remote_code": False,
            "tensor_parallel_size": self.tensor_parallel_size,
            "dtype": "auto",
            "seed": self.seed,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "cpu_offload_gb": self.cpu_offload_gb,
            "max_num_seqs": self.max_num_seqs,
            "max_model_len": self.max_model_len,
            "attention_config": {
                "backend": self.attention_backend,
                "flash_attn_version": self.flash_attn_version,
            },
            "diffusion_config": {
                "canvas_length": self.canvas_length,
                "max_denoising_steps": self.max_denoising_steps,
            },
            "hf_overrides": {
                "diffusion_sampler": self.diffusion_sampler,
                "diffusion_entropy_bound": self.diffusion_entropy_bound,
            },
            "override_generation_config": {
                "max_new_tokens": None,
                "max_denoising_steps": self.max_denoising_steps,
            },
        }


def _mapping(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise BaselineError(f"{field} must be a mapping")
    return value


def _exact(value: object, expected: object, field: str) -> None:
    if value != expected:
        raise BaselineError(f"{field} must be {expected!r}; found {value!r}")


def load_baseline_config(path: Path) -> BaselineConfig:
    """Load and reject any drift from the intentionally narrow Phase 0 contract."""
    raw = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}, "config")
    _exact(raw.get("schema_version"), 1, "schema_version")
    _exact(raw.get("phase"), "h100_fp8_baseline", "phase")
    model = _mapping(raw.get("model"), "model")
    runtime = _mapping(raw.get("runtime"), "runtime")
    generation = _mapping(raw.get("generation"), "generation")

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
        (runtime.get("sampling_device"), "cuda", "runtime.sampling_device"),
        (runtime.get("cpu_offload_gb"), 0, "runtime.cpu_offload_gb"),
        (generation.get("seed"), 42, "generation.seed"),
        (generation.get("batch_size"), 1, "generation.batch_size"),
        (generation.get("input_tokens"), 4096, "generation.input_tokens"),
        (generation.get("output_tokens"), 1024, "generation.output_tokens"),
        (generation.get("canvas_length"), 256, "generation.canvas_length"),
        (generation.get("max_denoising_steps"), 48, "generation.max_denoising_steps"),
        (generation.get("diffusion_sampler"), "entropy_bound", "generation.diffusion_sampler"),
        (generation.get("diffusion_entropy_bound"), 0.1, "generation.diffusion_entropy_bound"),
        (generation.get("temperature"), 0.0, "generation.temperature"),
        (generation.get("ignore_eos"), True, "generation.ignore_eos"),
        (generation.get("warmup_runs"), 1, "generation.warmup_runs"),
        (generation.get("measurement_runs"), 3, "generation.measurement_runs"),
    )
    for actual, expected, field in checks:
        _exact(actual, expected, field)
    prompt_seed = str(generation.get("prompt_seed", "")).strip()
    if not prompt_seed:
        raise BaselineError("generation.prompt_seed must not be empty")
    utilization = float(runtime.get("gpu_memory_utilization", 0))
    if utilization != 0.85:
        raise BaselineError("runtime.gpu_memory_utilization must be 0.85")

    return BaselineConfig(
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
        cpu_offload_gb=float(runtime["cpu_offload_gb"]),
        seed=int(generation["seed"]),
        batch_size=int(generation["batch_size"]),
        input_tokens=int(generation["input_tokens"]),
        output_tokens=int(generation["output_tokens"]),
        canvas_length=int(generation["canvas_length"]),
        max_denoising_steps=int(generation["max_denoising_steps"]),
        diffusion_sampler=str(generation["diffusion_sampler"]),
        diffusion_entropy_bound=float(generation["diffusion_entropy_bound"]),
        temperature=float(generation["temperature"]),
        ignore_eos=bool(generation["ignore_eos"]),
        warmup_runs=int(generation["warmup_runs"]),
        measurement_runs=int(generation["measurement_runs"]),
        prompt_seed=prompt_seed,
    )


def fixed_token_ids(tokenizer: Any, config: BaselineConfig) -> list[int]:
    """Build exactly 4096 deterministic, ordinary-text token IDs."""
    seed_ids = [int(item) for item in tokenizer.encode(config.prompt_seed, add_special_tokens=False)]
    excluded = {
        int(item)
        for item in (getattr(tokenizer, "pad_token_id", None),)
        if item is not None
    }
    eos_ids = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_ids, int):
        excluded.add(eos_ids)
    elif eos_ids is not None:
        excluded.update(int(item) for item in eos_ids)
    seed_ids = [item for item in seed_ids if item not in excluded]
    if not seed_ids:
        raise BaselineError("prompt seed produced no usable token IDs")

    token_ids: list[int] = []
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if isinstance(bos_id, int) and bos_id not in excluded:
        token_ids.append(bos_id)
    while len(token_ids) < config.input_tokens:
        remaining = config.input_tokens - len(token_ids)
        token_ids.extend(seed_ids[:remaining])
    if len(token_ids) != 4096:
        raise BaselineError("fixed input must contain exactly 4096 tokens")
    return token_ids


def token_ids_sha256(token_ids: list[int]) -> str:
    serialized = ",".join(str(item) for item in token_ids).encode("ascii")
    return hashlib.sha256(serialized).hexdigest()


def validate_fp8_model_config(payload: dict[str, Any]) -> None:
    """Prove that the selected artifact contains FP8 weights and dynamic FP8 activations."""
    _exact(payload.get("architectures"), ["DiffusionGemmaForBlockDiffusion"], "architectures")
    quantization = _mapping(payload.get("quantization_config"), "quantization_config")
    _exact(quantization.get("quant_method"), "compressed-tensors", "quantization_config.quant_method")
    _exact(quantization.get("quantization_status"), "compressed", "quantization_status")
    groups = _mapping(quantization.get("config_groups"), "quantization_config.config_groups")
    if not groups:
        raise BaselineError("FP8 config has no quantization groups")
    for name, raw_group in groups.items():
        group = _mapping(raw_group, f"quantization group {name}")
        weights = _mapping(group.get("weights"), f"{name}.weights")
        activations = _mapping(group.get("input_activations"), f"{name}.input_activations")
        for values, field, dynamic in (
            (weights, "weights", False),
            (activations, "input_activations", True),
        ):
            _exact(values.get("num_bits"), 8, f"{name}.{field}.num_bits")
            _exact(values.get("type"), "float", f"{name}.{field}.type")
            _exact(values.get("dynamic"), dynamic, f"{name}.{field}.dynamic")


def _validate_image_inputs(image_reference: str, source_commit: str) -> None:
    if not IMAGE_PATTERN.fullmatch(image_reference):
        raise BaselineError("image reference must be the immutable private GHCR digest")
    if not COMMIT_PATTERN.fullmatch(source_commit):
        raise BaselineError("source commit must contain 40 lowercase hexadecimal characters")


def _validate_platform(torch: Any, config: BaselineConfig) -> dict[str, Any]:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise BaselineError("the baseline requires exactly one CUDA GPU")
    name = str(torch.cuda.get_device_name(0))
    capability = tuple(int(item) for item in torch.cuda.get_device_capability(0))
    if config.gpu_name_contains not in name or capability != (9, 0):
        raise BaselineError(f"expected one H100 with compute capability 9.0; found {name} sm_{capability[0]}{capability[1]}")
    properties = torch.cuda.get_device_properties(0)
    return {
        "count": 1,
        "name": name,
        "compute_capability": "9.0",
        "memory_total_bytes": int(properties.total_memory),
    }


def _validate_sampler_source() -> dict[str, str]:
    from vllm.model_executor.models import diffusion_gemma

    source_path = Path(inspect.getsourcefile(diffusion_gemma) or "")
    if not source_path.is_file():
        raise BaselineError("unable to inspect the pinned DiffusionGemma sampler source")
    source = source_path.read_text(encoding="utf-8")
    banned = ("logits.cpu(", "logits.numpy(", "logits.detach().cpu(")
    detected = [needle for needle in banned if needle in source]
    if detected:
        raise BaselineError(f"GPU sampler source contains forbidden logits readback: {detected}")
    return {"path": str(source_path), "sha256": sha256_file(source_path)}


def _resolved_attention_backend(backend: Any) -> tuple[str, str]:
    """Return the semantic backend name and its concrete implementation path."""
    name = str(getattr(backend, "name", backend))
    implementation = str(getattr(backend, "value", backend))
    return name, implementation


class _NvmlMonitor:
    """Low-frequency utilization sampling without touching model tensors."""

    def __init__(self, interval_seconds: float = 0.2) -> None:
        try:
            import pynvml
        except ImportError as error:
            raise BaselineError("pynvml is required to record baseline GPU utilization") from error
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
            raise BaselineError("NVML utilization sampling failed") from self._error
        if not self._samples:
            raise BaselineError("NVML recorded no utilization samples")
        gpu = [sample["gpu_percent"] for sample in self._samples]
        memory = [sample["memory_used_bytes"] for sample in self._samples]
        return {
            "sample_interval_seconds": self._interval,
            "sample_count": len(self._samples),
            "gpu_utilization_mean_percent": statistics.fmean(gpu),
            "gpu_utilization_max_percent": max(gpu),
            "memory_used_max_bytes": max(memory),
        }


def _one_generation(llm: Any, sampling_params: Any, token_ids: list[int], expected: int) -> dict[str, Any]:
    started = time.perf_counter()
    outputs = llm.generate({"prompt_token_ids": token_ids}, sampling_params, use_tqdm=False)
    elapsed = time.perf_counter() - started
    if len(outputs) != 1 or len(outputs[0].outputs) != 1:
        raise BaselineError("batch size 1 must return exactly one completion")
    completion = outputs[0].outputs[0]
    generated_ids = [int(item) for item in completion.token_ids]
    if len(generated_ids) != expected:
        raise BaselineError(f"baseline generated {len(generated_ids)} tokens; expected {expected}")
    return {
        "output_tokens": len(generated_ids),
        "generation_seconds": elapsed,
        "observed_tps": len(generated_ids) / elapsed,
        "finish_reason": str(getattr(completion, "finish_reason", "")),
        "generated_token_ids": generated_ids,
        "generated_token_ids_sha256": token_ids_sha256(generated_ids),
    }


def summarize_measurements(measurements: list[dict[str, Any]]) -> dict[str, float]:
    if len(measurements) != 3:
        raise BaselineError("the baseline requires exactly three measurements")
    tps = [float(item["observed_tps"]) for item in measurements]
    times = [float(item["generation_seconds"]) for item in measurements]
    return {
        "observed_tps_median": statistics.median(tps),
        "observed_tps_min": min(tps),
        "observed_tps_max": max(tps),
        "generation_seconds_median": statistics.median(times),
    }


def run_h100_fp8_baseline(
    config_path: Path,
    output_root: Path,
    *,
    image_reference: str | None = None,
    source_commit: str | None = None,
) -> Path:
    """Execute one warmup and three measured requests in a single pinned engine."""
    config = load_baseline_config(config_path)
    output_root = Path(output_root).resolve()
    image_reference = image_reference or os.environ.get("DGKV_IMAGE_REFERENCE", "")
    source_commit = source_commit or os.environ.get("DGKV_SOURCE_COMMIT", "")
    _validate_image_inputs(image_reference, source_commit)
    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "1":
        raise BaselineError("VLLM_USE_V2_MODEL_RUNNER must be 1")

    import torch
    import vllm
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.v1.attention.backends.fa_utils import is_fa_version_supported

    installed_vllm = importlib.metadata.version("vllm")
    if installed_vllm != config.vllm_version or str(vllm.__version__) != config.vllm_version:
        raise BaselineError(f"expected vLLM {config.vllm_version}; found {installed_vllm}")
    gpu = _validate_platform(torch, config)
    if not is_fa_version_supported(4):
        raise BaselineError("the installed vLLM FlashAttention extension does not support FA4")
    sampler_source = _validate_sampler_source()

    hf_config = AutoConfig.from_pretrained(
        config.model_repository,
        revision=config.model_revision,
        trust_remote_code=False,
    )
    resolved_revision = str(getattr(hf_config, "_commit_hash", ""))
    if resolved_revision != config.model_revision:
        raise BaselineError(f"model resolved to {resolved_revision!r}, not the pinned revision")
    validate_fp8_model_config(hf_config.to_dict())
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_repository,
        revision=config.model_revision,
        trust_remote_code=False,
    )
    prompt_ids = fixed_token_ids(tokenizer, config)

    llm = LLM(**config.engine_kwargs())
    vllm_config = llm.llm_engine.vllm_config
    attention = vllm_config.attention_config
    backend, backend_path = _resolved_attention_backend(attention.backend)
    if backend != config.attention_backend or attention.flash_attn_version != 4:
        raise BaselineError(
            "resolved attention backend is "
            f"{backend} ({backend_path})/FA{attention.flash_attn_version}"
        )

    sampling = SamplingParams(
        temperature=config.temperature,
        max_tokens=config.output_tokens,
        ignore_eos=config.ignore_eos,
        seed=config.seed,
    )
    warmups = [
        _one_generation(llm, sampling, prompt_ids, config.output_tokens)
        for _ in range(config.warmup_runs)
    ]

    monitor = _NvmlMonitor()
    monitor.start()
    try:
        measurements = [
            _one_generation(llm, sampling, prompt_ids, config.output_tokens)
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

    manifest = {
        "schema_version": 1,
        "phase": "h100_fp8_baseline",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "image_reference": image_reference,
        "source_commit": source_commit,
        "model": {
            "source_repository": config.source_repository,
            "repository": config.model_repository,
            "revision": resolved_revision,
            "quantization_method": config.quantization_method,
        },
        "runtime": {
            "vllm_version": installed_vllm,
            "vllm_revision": config.vllm_revision,
            "model_runner": config.model_runner,
            "torch_version": str(torch.__version__),
            "torch_cuda": str(torch.version.cuda),
            "attention_backend": backend,
            "attention_backend_path": backend_path,
            "flash_attn_version": int(attention.flash_attn_version),
            "kv_cache_dtype": str(vllm_config.cache_config.cache_dtype),
            "sampler_source": sampler_source,
        },
        "gpu": gpu,
        "input": {
            "token_count": len(prompt_ids),
            "token_ids_sha256": token_ids_sha256(prompt_ids),
        },
        "protocol": asdict(config),
        "warmup": {
            "excluded": True,
            "runs": len(warmups),
            "generation_seconds": [item["generation_seconds"] for item in warmups],
        },
        "summary": summarize_measurements(measurements),
        "gpu_monitor": utilization,
    }
    manifest_path = results / "baseline_manifest.json"
    atomic_write_json(manifest_path, manifest)
    paths.append(manifest_path)
    write_sha256sums(output_root, paths)
    return manifest_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/h100_fp8_baseline.yaml")
    parser.add_argument("--output-root", default="outputs/h100_fp8_baseline")
    parser.add_argument("--image-reference")
    parser.add_argument("--source-commit")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    destination = run_h100_fp8_baseline(
        Path(args.config),
        Path(args.output_root),
        image_reference=args.image_reference,
        source_commit=args.source_commit,
    )
    print(destination)


if __name__ == "__main__":
    main()
