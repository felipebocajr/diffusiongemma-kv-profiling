"""One-process workers used by the H100 experiment orchestrator."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import io
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from typing import Any

from dgkv.capture_io import atomic_write_json, atomic_write_text, sha256_file
from dgkv.int4_runtime.config import H100INT4Config, load_h100_int4_config
from dgkv.int4_runtime.input_stage import (
    InputStageError,
    config_contract_sha256,
    load_offline_gsm8k_rows,
    load_offline_humaneval_rows,
    offline_model_stage_summary,
    validate_offline_h100_inputs,
)
from dgkv.int4_runtime.layout import (
    CACHE_MODE_BF16,
    CACHE_MODE_DIRECT,
    CACHE_MODE_VALIDATE,
    READER_PARITY_ATOL_ENV,
    READER_PARITY_PATH_ENV,
    READER_PARITY_RTOL_ENV,
    DGKVLayerScaleBankSpec,
    DGKVPagedPayloadSpec,
    DGKVRequestMetadataSpec,
    cache_capacity_bytes,
    dense_cache_capacity_bytes,
    diffusion_gemma_layer_geometry,
)
from dgkv.int4_runtime.profile_report import (
    ProfileReportError,
    build_profile_tables,
    summarize_profile_components,
    write_profile_plots,
)
from dgkv.int4_runtime.release_audit import run_release_audit
from dgkv.v1_test_benchmark import (
    _load_telemetry_record,
    _resolved_attention_backend,
    _validate_gpu_runtime_isolation,
    _validate_image_inputs,
    _validate_platform,
    _validate_sampler_source,
    derive_metrics,
    load_prompt_lock,
    load_v1_test_config,
    token_ids_sha256,
    validate_fp8_model_config,
    validate_resolved_generation_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
V1_CONFIG_PATH = PROJECT_ROOT / "configs" / "h100_fp8_v1_test.yaml"


class ExperimentWorkerError(RuntimeError):
    """Raised when an isolated experiment process violates its contract."""


QUALITY_CHECKPOINT_SCHEMA_VERSION = 3
RESULT_ENVELOPE_SCHEMA_VERSION = 2
RUN_KIND_FORMAL = "formal"
RUN_KIND_SMOKE = "smoke"
# A smoke run exercises every stage type, but only on the head of each
# quality dataset.  Its root, manifest, and summary are marked non-formal.
SMOKE_GSM8K_EXAMPLES = 8
SMOKE_HUMANEVAL_EXAMPLES = 4
VALIDATION_PROCESS_ID = "04-numerical-validation"
# vLLM's CUDA rotary kernel rounds after each operation while the backend
# rounds once; relative to the largest |K|, rounding stays near 1e-2.  A key
# rotated twice or paired on the wrong channels is off by order one.
ROPE_PARITY_MAX_RELATIVE_ERROR = 0.05
# The materialized reference runs FlashAttention over a dense prefix; the
# packed reader is a tiled Triton kernel.  Both accumulate in fp32 and emit
# bfloat16, but in different orders, so a handful of elements per run land
# just past a 2% tolerance.  Demanding zero such elements fails a correct
# reader, so the gate bounds how far one element may drift *and* how many may
# drift at all.  A defect is caught by one or the other: a wrong index, mask,
# or window shifts elements by order one, and anything systematic shifts far
# more than one element in ten thousand.  Neither replaces the sharp check —
# `lse_max_abs_error` compares the softmax normalizer, which moves by roughly
# a key's own weight if the two readers ever attend different key sets.
READER_PARITY_MAX_TOLERANCE_RATIO = 4.0
READER_PARITY_MAX_VIOLATION_RATE = 1e-4


def _canonical_sha256(value: Any) -> str:
    """Return a stable digest for an immutable JSON-compatible contract."""
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(encoded.encode("utf-8")).hexdigest()


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ExperimentWorkerError(f"{label} is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ExperimentWorkerError(f"{label} is invalid JSON: {path}") from error
    if not isinstance(payload, dict):
        raise ExperimentWorkerError(f"{label} must be a JSON object: {path}")
    return payload


def _artifact_file(artifact_root: Path, raw_path: object, label: str) -> Path:
    """Resolve an artifact reference and reject paths outside the artifact root."""
    if not isinstance(raw_path, str) or not raw_path:
        raise ExperimentWorkerError(f"{label} must be a non-empty path")
    candidate = Path(raw_path)
    unresolved = candidate if candidate.is_absolute() else artifact_root / candidate
    if unresolved.is_symlink():
        raise ExperimentWorkerError(f"{label} must not be a symlink: {unresolved}")
    path = unresolved.resolve()
    try:
        path.relative_to(artifact_root.resolve())
    except ValueError as error:
        raise ExperimentWorkerError(f"{label} must stay below the artifact root") from error
    if not path.is_file() or path.is_symlink():
        raise ExperimentWorkerError(f"{label} is missing: {path}")
    return path


def _write_result(process_root: Path, payload: dict[str, Any]) -> Path:
    destination = process_root / "result.json"
    if destination.exists():
        raise ExperimentWorkerError(f"refusing to overwrite {destination}")
    atomic_write_json(destination, payload)
    return destination


def _release_identity() -> tuple[str, str]:
    image = os.environ.get("DGKV_IMAGE_REFERENCE", "")
    commit = os.environ.get("DGKV_SOURCE_COMMIT", "")
    _validate_image_inputs(image, commit)
    embedded = PROJECT_ROOT / "SOURCE_COMMIT"
    if not embedded.is_file() or embedded.is_symlink():
        raise ExperimentWorkerError("the release image must contain a regular SOURCE_COMMIT")
    image_commit = embedded.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", image_commit):
        raise ExperimentWorkerError("the image SOURCE_COMMIT is not a full commit hash")
    if image_commit != commit:
        raise ExperimentWorkerError("DGKV_SOURCE_COMMIT does not match the image SOURCE_COMMIT")
    return image, commit


def _validate_h100(config: H100INT4Config) -> tuple[Any, dict[str, Any]]:
    import torch

    if str(torch.__version__) != config.torch_version:
        raise ExperimentWorkerError(
            f"expected PyTorch {config.torch_version}; found {torch.__version__}"
        )
    if str(torch.version.cuda) != config.torch_cuda_version:
        raise ExperimentWorkerError(
            f"expected CUDA {config.torch_cuda_version}; found {torch.version.cuda}"
        )
    gpu = _validate_platform(
        torch,
        load_v1_test_config(V1_CONFIG_PATH),
    )
    gpu.update(_validate_gpu_runtime_isolation())
    if tuple(torch.cuda.get_device_capability(0)) != (9, 0):
        raise ExperimentWorkerError("the experiment requires sm_90")
    gpu.update(
        {
            "torch_version": str(torch.__version__),
            "torch_cuda": str(torch.version.cuda),
        }
    )
    return torch, gpu


def _stage_data(config: H100INT4Config, process_root: Path) -> dict[str, Any]:
    """Validate pre-staged H100 inputs without downloading on the GPU pod."""
    try:
        inputs = validate_offline_h100_inputs(config, process_root)
    except InputStageError as error:
        raise ExperimentWorkerError(f"offline H100 input validation failed: {error}") from error
    source_path = Path(str(inputs["inputs_manifest"])).resolve()
    source_sha256 = str(inputs["inputs_manifest_sha256"])
    if not source_path.is_file() or sha256_file(source_path) != source_sha256:
        raise ExperimentWorkerError("staged inputs manifest changed during offline validation")
    snapshot_path = process_root / "inputs_manifest.json"
    if snapshot_path.exists():
        if not snapshot_path.is_file() or sha256_file(snapshot_path) != source_sha256:
            raise ExperimentWorkerError("artifact inputs manifest snapshot is inconsistent")
    else:
        snapshot_bytes = source_path.read_bytes()
        if sha256(snapshot_bytes).hexdigest() != source_sha256:
            raise ExperimentWorkerError("staged inputs manifest changed while being copied")
        atomic_write_text(snapshot_path, snapshot_bytes.decode("utf-8"))
    payload = {
        "schema_version": 1,
        "stage": "data",
        "offline_only": True,
        **{
            key: value
            for key, value in inputs.items()
            if key not in {"inputs_manifest", "inputs_manifest_sha256"}
        },
        "inputs_manifest": str(snapshot_path),
        "inputs_manifest_sha256": sha256_file(snapshot_path),
        "inputs_manifest_source_path": str(source_path),
        "inputs_manifest_source_sha256": source_sha256,
    }
    atomic_write_json(process_root / "data_manifest.json", payload)
    return payload


def _validate_data_stage_snapshot(
    config: H100INT4Config,
    artifact_root: Path,
    *,
    full_content: bool = False,
) -> dict[str, Any]:
    """Require every later worker to use the exact input identity stage 00 sealed.

    The H100 must not silently switch to a revised GSM8K lock or model-stage
    manifest while a resumable experiment is in progress.  Revalidating the
    live offline inputs first catches damaged staged files; comparing their
    manifest hash to stage 00 then catches a coherent-but-different restage.

    Stage 00 hashes the whole model.  Later stages compare the size and mtime
    fingerprint it recorded instead of re-hashing ~27 GB once or twice per
    stage; ``full_content`` re-hashes everything to seal the run at aggregate.
    """
    data_result_path = artifact_root / "processes" / "00-data-stage" / "result.json"
    data_result = _read_json_object(data_result_path, "stage 00 data result")
    snapshot = _artifact_file(
        artifact_root,
        data_result.get("inputs_manifest"),
        "stage 00 inputs manifest snapshot",
    )
    snapshot_sha256 = data_result.get("inputs_manifest_sha256")
    if not isinstance(snapshot_sha256, str) or snapshot_sha256 != sha256_file(snapshot):
        raise ExperimentWorkerError("stage 00 inputs manifest snapshot checksum is invalid")
    model = data_result.get("model")
    fingerprint = model.get("fingerprint") if isinstance(model, Mapping) else None
    if not isinstance(fingerprint, Mapping):
        raise ExperimentWorkerError("stage 00 did not record the staged model fingerprint")
    try:
        current = validate_offline_h100_inputs(
            config,
            artifact_root,
            model_fingerprint=None if full_content else fingerprint,
        )
    except InputStageError as error:
        raise ExperimentWorkerError(f"offline H100 input validation failed: {error}") from error
    if current.get("inputs_manifest_sha256") != snapshot_sha256:
        raise ExperimentWorkerError(
            "staged inputs no longer match the immutable stage 00 inputs manifest"
        )
    source_sha256 = data_result.get("inputs_manifest_source_sha256")
    if source_sha256 != snapshot_sha256 or current.get("inputs_manifest_sha256") != source_sha256:
        raise ExperimentWorkerError("stage 00 inputs manifest provenance is inconsistent")
    if full_content and current["model"].get("fingerprint") != fingerprint:
        raise ExperimentWorkerError("staged model files changed after stage 00 hashed them")
    return current


def _load_locked_prompt(config: H100INT4Config) -> tuple[list[int], Any]:
    v1_config = load_v1_test_config(V1_CONFIG_PATH)
    prompt_path = Path(config.prompt_lock)
    if not prompt_path.is_absolute():
        prompt_path = PROJECT_ROOT / prompt_path
    lock = load_prompt_lock(prompt_path, v1_config)
    return [int(value) for value in lock["token_ids"]], v1_config


def _gpu_state() -> dict[str, Any]:
    """Record clocks, temperature, and power so throttling is visible beside timings."""
    fields = ("clocks.sm", "clocks.mem", "temperature.gpu", "power.draw")
    try:
        completed = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        values = [value.strip() for value in completed.stdout.strip().splitlines()[0].split(",")]
    except (OSError, IndexError, subprocess.SubprocessError) as error:
        return {"available": False, "error": f"{type(error).__name__}: {error}"}
    return {"available": True, **dict(zip(fields, values, strict=False))}


def _initialize_engine(
    config: H100INT4Config,
    mode: str,
    process_root: Path,
    *,
    min_output_tokens: int = 0,
    require_isolated_gpu: bool = True,
    reader_parity_path: Path | None = None,
) -> dict[str, Any]:
    image, commit = _release_identity()
    prompt_ids, v1_config = _load_locked_prompt(config)
    # The worker entry point already matched every staged model file against
    # the stage 00 fingerprint; this only records the provenance.
    try:
        storage = offline_model_stage_summary(config)
    except InputStageError as error:
        raise ExperimentWorkerError(f"offline model stage is invalid: {error}") from error
    import torch
    import vllm
    from transformers import AutoConfig, GenerationConfig
    from vllm import LLM, SamplingParams
    from vllm.v1.attention.backends.fa_utils import is_fa_version_supported

    installed = importlib.metadata.version("vllm")
    if installed != config.vllm_version or str(vllm.__version__) != config.vllm_version:
        raise ExperimentWorkerError(f"expected vLLM {config.vllm_version}; found {installed}")
    if str(torch.__version__) != config.torch_version:
        raise ExperimentWorkerError(
            f"expected PyTorch {config.torch_version}; found {torch.__version__}"
        )
    if str(torch.version.cuda) != config.torch_cuda_version:
        raise ExperimentWorkerError(
            f"expected CUDA {config.torch_cuda_version}; found {torch.version.cuda}"
        )
    gpu = _validate_platform(torch, v1_config)
    if require_isolated_gpu:
        gpu.update(_validate_gpu_runtime_isolation())
    if not is_fa_version_supported(4):
        raise ExperimentWorkerError("the image does not contain FlashAttention-4")
    sampler_source = _validate_sampler_source()
    hf_config = AutoConfig.from_pretrained(
        config.execution_repository,
        revision=config.execution_revision,
        trust_remote_code=False,
        local_files_only=True,
    )
    validate_fp8_model_config(hf_config.to_dict())
    generation_config = GenerationConfig.from_pretrained(
        config.execution_repository,
        revision=config.execution_revision,
        local_files_only=True,
    )
    validate_resolved_generation_config(generation_config.to_dict(), v1_config)
    if mode in (CACHE_MODE_DIRECT, CACHE_MODE_VALIDATE):
        os.environ["DGKV_INT4_RUNTIME_MODE"] = mode
    else:
        os.environ.pop("DGKV_INT4_RUNTIME_MODE", None)
    for name in (READER_PARITY_PATH_ENV, READER_PARITY_ATOL_ENV, READER_PARITY_RTOL_ENV):
        os.environ.pop(name, None)
    if mode == CACHE_MODE_VALIDATE:
        if reader_parity_path is None:
            raise ExperimentWorkerError("the validation engine requires a reader-parity path")
        os.environ[READER_PARITY_PATH_ENV] = str(reader_parity_path)
        os.environ[READER_PARITY_ATOL_ENV] = repr(config.direct_attention_atol)
        os.environ[READER_PARITY_RTOL_ENV] = repr(config.direct_attention_rtol)
    engine_kwargs = config.engine_kwargs(mode)
    if engine_kwargs.get("enforce_eager") is not True:
        raise ExperimentWorkerError(
            "the formal H100 comparison requires enforce_eager=True for every cache mode"
        )
    llm = LLM(**engine_kwargs)
    resolved = llm.llm_engine.vllm_config
    resolved_backend = resolved.attention_config.backend
    backend_name, backend_path = _resolved_attention_backend(resolved_backend)
    if backend_name == "CUSTOM":
        backend_path = str(resolved_backend.get_path())
    expected_backend = "FLASH_ATTN" if mode == CACHE_MODE_BF16 else "CUSTOM"
    if backend_name != expected_backend:
        raise ExperimentWorkerError(
            f"resolved backend {backend_name} ({backend_path}); expected {expected_backend}"
        )
    expected_cache = "bfloat16" if mode == CACHE_MODE_BF16 else config.int4_cache_dtype
    if str(resolved.cache_config.cache_dtype) != expected_cache:
        raise ExperimentWorkerError(
            f"resolved cache dtype {resolved.cache_config.cache_dtype}; expected {expected_cache}"
        )
    if mode != CACHE_MODE_BF16 and backend_path != config.int4_backend_class:
        raise ExperimentWorkerError(
            f"CUSTOM resolved to {backend_path}; expected {config.int4_backend_class}"
        )
    sampling = SamplingParams(
        min_tokens=min_output_tokens,
        max_tokens=config.max_output_tokens,
        ignore_eos=False,
        seed=config.seed,
        stop_token_ids=list(config.eos_token_ids),
    )
    return {
        "llm": llm,
        "tokenizer": llm.get_tokenizer(),
        "sampling": sampling,
        "prompt_ids": prompt_ids,
        "v1_config": v1_config,
        "torch": torch,
        "runtime": {
            "image_reference": image,
            "source_commit": commit,
            "vllm_version": installed,
            "vllm_revision": config.vllm_revision,
            "torch_version": str(torch.__version__),
            "torch_cuda": str(torch.version.cuda),
            "model_repository": config.execution_repository,
            "model_revision": config.execution_revision,
            "model_dtype": str(resolved.model_config.dtype),
            "cache_dtype": str(resolved.cache_config.cache_dtype),
            "attention_backend": backend_name,
            "attention_backend_path": backend_path,
            "flash_attn_version": int(resolved.attention_config.flash_attn_version),
            "enforce_eager": True,
            "cuda_graph_replay": False,
            "sampler_source": sampler_source,
            "sampling": {
                "min_tokens": min_output_tokens,
                "max_tokens": config.max_output_tokens,
                "ignore_eos": False,
                "stop_token_ids": list(config.eos_token_ids),
            },
            "gpu": gpu,
            "offline_model_stage": storage,
        },
    }


def _termination_kind(
    token_ids: list[int],
    *,
    finish_reason: str,
    stop_reason: str,
    config: H100INT4Config,
) -> str:
    """Normalize vLLM's version-dependent termination surface into one contract."""
    normalized = " ".join((finish_reason, stop_reason)).strip().lower()
    if any(token_id in config.eos_token_ids for token_id in token_ids) or any(
        marker in normalized for marker in ("eos", "end_of_turn", "stop")
    ):
        return "eos"
    if len(token_ids) >= config.max_output_tokens or any(
        marker in normalized for marker in ("length", "max_tokens", "max token")
    ):
        return "max_output_tokens"
    if normalized:
        return "runtime_stop"
    return "unknown"


def _one_generation(
    initialized: Mapping[str, Any],
    config: H100INT4Config,
    telemetry_path: Path,
) -> dict[str, Any]:
    """Generate once, excluding post-terminal telemetry work from observed TPS."""
    started = time.perf_counter()
    outputs = initialized["llm"].generate(
        {"prompt_token_ids": initialized["prompt_ids"]},
        initialized["sampling"],
        use_tqdm=False,
    )
    llm_return_wall_seconds = time.perf_counter() - started
    if len(outputs) != 1 or len(outputs[0].outputs) != 1:
        raise ExperimentWorkerError("batch size one returned an unexpected output count")
    request = outputs[0]
    completion = request.outputs[0]
    token_ids = [int(value) for value in completion.token_ids]
    finish_reason = str(getattr(completion, "finish_reason", ""))
    stop_reason = str(getattr(completion, "stop_reason", ""))
    telemetry = _load_telemetry_record(telemetry_path, str(request.request_id))
    generation_seconds, post_terminal_telemetry_seconds = _terminal_generation_timing(
        telemetry,
        llm_return_wall_seconds=llm_return_wall_seconds,
    )
    metrics = derive_metrics(
        output_tokens=len(token_ids),
        generation_seconds=generation_seconds,
        telemetry=telemetry,
        config=initialized["v1_config"],
    )
    return {
        **metrics,
        # ``generation_wall_seconds`` above ends when vLLM marks the request
        # terminal. Counter snapshots, optional CUDA-event synchronization,
        # JSONL writing, and fsync occur only afterward.
        "llm_generate_return_wall_seconds": llm_return_wall_seconds,
        "post_terminal_telemetry_seconds": post_terminal_telemetry_seconds,
        "timing_scope": "request_terminal_excludes_post_request_telemetry",
        "request_id": str(request.request_id),
        "finish_reason": finish_reason,
        "stop_reason": stop_reason,
        "termination_kind": _termination_kind(
            token_ids,
            finish_reason=finish_reason,
            stop_reason=stop_reason,
            config=config,
        ),
        "generated_token_ids": token_ids,
        "generated_token_ids_sha256": token_ids_sha256(token_ids),
        "generated_text": str(getattr(completion, "text", "")),
        "telemetry": telemetry,
    }


def _assert_minimum_output(config: H100INT4Config, generation: Mapping[str, Any]) -> None:
    """Enforce the PG-19 minimum-output contract after the evidence is saved."""
    finalized = len(generation.get("generated_token_ids", ()))
    if finalized < config.min_output_tokens:
        raise ExperimentWorkerError(
            "main PG-19 generation stopped before generation.min_output_tokens: "
            f"{finalized} < {config.min_output_tokens}"
        )


def _terminal_generation_timing(
    telemetry: Mapping[str, Any],
    *,
    llm_return_wall_seconds: float,
) -> tuple[float, float]:
    """Validate the terminal timestamp captured before post-request diagnostics.

    The vLLM patch records ``request_wall_seconds`` at terminal request state,
    before GPU counter readbacks and artifact I/O. The outer ``LLM.generate``
    duration remains as auditable diagnostic evidence but is deliberately not
    used for observed throughput.
    """
    if not math.isfinite(llm_return_wall_seconds) or llm_return_wall_seconds <= 0:
        raise ExperimentWorkerError("LLM.generate wall time must be positive and finite")
    value = telemetry.get("request_wall_seconds")
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ExperimentWorkerError("telemetry is missing a numeric request_wall_seconds")
    request_wall_seconds = float(value)
    if not math.isfinite(request_wall_seconds) or request_wall_seconds <= 0:
        raise ExperimentWorkerError("telemetry request_wall_seconds must be positive and finite")
    if request_wall_seconds > llm_return_wall_seconds:
        raise ExperimentWorkerError(
            "telemetry request_wall_seconds exceeds the LLM.generate return duration"
        )
    return request_wall_seconds, llm_return_wall_seconds - request_wall_seconds


def _assert_int4_runtime_contract(mode: str, telemetry: Mapping[str, Any]) -> None:
    if mode == CACHE_MODE_BF16:
        if "int4_runtime" in telemetry:
            raise ExperimentWorkerError("KV_BF16 unexpectedly reported INT4 runtime behavior")
        return
    runtime = telemetry.get("int4_runtime")
    if not isinstance(runtime, dict):
        raise ExperimentWorkerError("INT4 telemetry is missing runtime mechanism counters")
    if runtime.get("request_valid") is not True:
        raise ExperimentWorkerError("INT4 metadata or packed payload was invalidated")
    prohibited = (
        "attention_fallbacks",
        "denoiser_persistent_writes",
        "committed_group_rewrites",
        "invalid_nibble_codes",
    )
    nonzero = {name: int(runtime.get(name, -1)) for name in prohibited if runtime.get(name) != 0}
    if nonzero:
        raise ExperimentWorkerError(f"INT4 runtime recorded prohibited behavior: {nonzero}")
    if int(runtime.get("current_fa4_calls", 0)) <= 0:
        raise ExperimentWorkerError("current-token FA4 calls were not recorded")
    if int(runtime.get("causal_group_layer_writes", 0)) <= 0:
        raise ExperimentWorkerError("causal packed-cache writes were not recorded")
    if mode == CACHE_MODE_VALIDATE:
        if int(runtime.get("whole_cache_f16_materializations", 0)) <= 0:
            raise ExperimentWorkerError("validation did not materialize the committed cache")
        if int(runtime.get("whole_cache_f16_bytes", 0)) <= 0:
            raise ExperimentWorkerError("validation did not record materialized dense bytes")
        if int(runtime.get("f16_shadow_allocated_bytes", -1)) != 0:
            raise ExperimentWorkerError("validation must not keep a copy of the original K/V")
        return
    direct_prohibited = (
        "whole_cache_f16_materializations",
        "whole_cache_f16_bytes",
        "f16_shadow_allocated_bytes",
    )
    direct_nonzero = {
        name: int(runtime.get(name, -1))
        for name in direct_prohibited
        if runtime.get(name) != 0
    }
    if direct_nonzero:
        raise ExperimentWorkerError(
            f"INT4_CANVAS256 recorded whole-cache F16 state: {direct_nonzero}"
        )
    for name in (
        "packed_attention_calls",
        "packed_payload_logical_bytes",
        "scale_bank_logical_bytes",
    ):
        if int(runtime.get(name, 0)) <= 0:
            raise ExperimentWorkerError(f"INT4_CANVAS256 did not record {name}")


def _reader_parity_summary(path: Path, config: H100INT4Config) -> dict[str, Any]:
    """Aggregate the in-engine reader and RoPE comparisons of the validation run."""
    if not path.is_file():
        raise ExperimentWorkerError("validation recorded no reader-parity evidence")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ExperimentWorkerError(
                f"reader-parity record {line_number} is not valid JSON"
            ) from error
        if not isinstance(record, dict) or not isinstance(record.get("layer"), int):
            raise ExperimentWorkerError(f"reader-parity record {line_number} is malformed")
        records.append(record)
    if not records:
        raise ExperimentWorkerError("validation recorded no reader-parity evidence")
    compared = [record for record in records if "output_max_abs_error" in record]
    if not compared:
        raise ExperimentWorkerError("validation never compared the readers on a committed prefix")

    rope_errors = [
        float(row["rope_max_abs_error"]) / max(float(row["rope_reference_max_abs"]), 1e-6)
        for row in records
    ]
    per_layer: list[dict[str, Any]] = []
    for layer in sorted({int(row["layer"]) for row in records}):
        layer_rows = [row for row in records if int(row["layer"]) == layer]
        layer_compared = [row for row in layer_rows if "output_max_abs_error" in row]
        entry: dict[str, Any] = {
            "layer": layer,
            "forwards": len(layer_rows),
            "prefix_comparisons": len(layer_compared),
            "rope_max_relative_error": max(
                float(row["rope_max_abs_error"])
                / max(float(row["rope_reference_max_abs"]), 1e-6)
                for row in layer_rows
            ),
        }
        for prefix, _ in PARITY_READERS:
            statistics = _reader_parity_statistics(layer_compared, prefix)
            for field in (
                "output_max_abs_error",
                "output_max_tolerance_ratio",
                "output_violations",
                "lse_max_abs_error",
            ):
                entry[f"{prefix}{field}"] = statistics[field]
        per_layer.append(entry)
    timed = _reader_parity_statistics(compared, "")
    legacy = _reader_parity_statistics(compared, "legacy_")
    summary: dict[str, Any] = {
        "records": len(records),
        "prefix_comparisons": len(compared),
        "layers_compared": sorted({int(row["layer"]) for row in compared}),
        "rope_max_relative_error": max(rope_errors),
        **timed,
        "legacy_reader": legacy,
        "tolerances": {
            "output_atol": config.direct_attention_atol,
            "output_rtol": config.direct_attention_rtol,
            "lse_max_abs_error": config.lse_max_abs_error,
            "rope_max_relative_error": ROPE_PARITY_MAX_RELATIVE_ERROR,
            "output_max_tolerance_ratio": READER_PARITY_MAX_TOLERANCE_RATIO,
            "output_violation_rate": READER_PARITY_MAX_VIOLATION_RATE,
        },
        "per_layer": per_layer,
    }
    failures: list[str] = []
    if summary["layers_compared"] != list(range(30)):
        failures.append(f"only layers {summary['layers_compared']} compared a committed prefix")
    if summary["rope_max_relative_error"] > ROPE_PARITY_MAX_RELATIVE_ERROR:
        failures.append(
            f"backend RoPE differs from vLLM by {summary['rope_max_relative_error']:.4g} "
            "of the largest |K|"
        )
    for (_, reader), statistics in zip(PARITY_READERS, (timed, legacy), strict=True):
        failures.extend(_reader_parity_failures(reader, statistics, config))
    summary["failures"] = failures
    summary["passed"] = not failures
    return summary


# The validation mode compares two packed-prefix readers with its materialized
# reference: the timed path under unprefixed keys, and the packed tiled reader
# it replaced, an independent implementation of the same attention.
PARITY_READERS = (("", "timed prefix read"), ("legacy_", "legacy tiled reader"))


def _reader_parity_statistics(rows: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    """One reader's worst-case and total disagreement with the reference."""

    def worst(field: str) -> float:
        return max((float(row[prefix + field]) for row in rows if prefix + field in row), default=0.0)

    def total(field: str) -> int:
        return sum(int(row.get(prefix + field, 0)) for row in rows)

    statistics: dict[str, Any] = {
        "output_max_abs_error": worst("output_max_abs_error"),
        "output_max_tolerance_ratio": worst("output_max_tolerance_ratio"),
        "output_violations": total("output_violations"),
        "output_elements": total("output_elements"),
        "output_nonfinite": total("output_nonfinite"),
        "lse_max_abs_error": worst("lse_max_abs_error"),
        "lse_finiteness_mismatches": total("lse_finiteness_mismatches"),
    }
    statistics["output_violation_rate"] = (
        statistics["output_violations"] / statistics["output_elements"]
        if statistics["output_elements"]
        else 1.0
    )
    return statistics


def _reader_parity_failures(
    reader: str, statistics: Mapping[str, Any], config: H100INT4Config
) -> list[str]:
    failures = []
    if not statistics["output_elements"]:
        failures.append(f"reader-parity evidence records no compared elements for the {reader}")
    if statistics["output_nonfinite"]:
        failures.append(f"{reader} produced {statistics['output_nonfinite']} non-finite elements")
    if statistics["output_max_tolerance_ratio"] > READER_PARITY_MAX_TOLERANCE_RATIO:
        failures.append(
            f"{reader} differs from the materialized reference by "
            f"{statistics['output_max_tolerance_ratio']:.4g} of the allowed tolerance"
        )
    if statistics["output_violation_rate"] > READER_PARITY_MAX_VIOLATION_RATE:
        failures.append(
            f"{reader} exceeds tolerance on {statistics['output_violations']} of "
            f"{statistics['output_elements']} elements "
            f"(rate {statistics['output_violation_rate']:.3g})"
        )
    if (
        statistics["lse_max_abs_error"] > config.lse_max_abs_error
        or statistics["lse_finiteness_mismatches"]
    ):
        failures.append(
            f"{reader} LSE differs by {statistics['lse_max_abs_error']:.4g} "
            f"with {statistics['lse_finiteness_mismatches']} finiteness mismatches"
        )
    return failures


def _trace_comparison(artifact_root: Path, generation: Mapping[str, Any]) -> dict[str, Any]:
    """Describe how the DIRECT trace relates to the validation trace; never a gate.

    The two readers accumulate in different orders, and one flipped sampling
    decision changes every later canvas.  Reader equivalence is established
    per forward by the validation stage; this records the end-to-end outcome.
    """
    path = artifact_root / "processes" / VALIDATION_PROCESS_ID / "result.json"
    payload = _read_json_object(path, f"{VALIDATION_PROCESS_ID} result")
    if payload.get("stage") != "numerical" or payload.get("mode") != CACHE_MODE_VALIDATE:
        raise ExperimentWorkerError(f"{VALIDATION_PROCESS_ID} does not contain the VALIDATE trace")
    reference = _require_mapping(payload.get("generation"), f"{VALIDATION_PROCESS_ID}.generation")
    validation_ids = [int(value) for value in reference.get("generated_token_ids", [])]
    direct_ids = [int(value) for value in generation.get("generated_token_ids", [])]
    common = 0
    for left, right in zip(validation_ids, direct_ids, strict=False):
        if left != right:
            break
        common += 1
    return {
        "reference_process_id": VALIDATION_PROCESS_ID,
        "reference_result_path": str(path),
        "reference_result_sha256": sha256_file(path),
        "identical": validation_ids == direct_ids,
        "common_prefix_tokens": common,
        "validation_tokens": len(validation_ids),
        "direct_tokens": len(direct_ids),
        "validation_termination_kind": reference.get("termination_kind"),
        "direct_termination_kind": generation.get("termination_kind"),
        "gate": False,
    }


def _run_generation_stage(
    config: H100INT4Config,
    mode: str,
    process_root: Path,
    artifact_root: Path,
    stage: str,
    profile_cuda: bool,
) -> dict[str, Any]:
    attempt = 1
    while (process_root / f"vllm_telemetry_attempt_{attempt:02d}.jsonl").exists():
        attempt += 1
    telemetry_path = process_root / f"vllm_telemetry_attempt_{attempt:02d}.jsonl"
    reader_parity_path = (
        process_root / f"reader_parity_attempt_{attempt:02d}.jsonl"
        if mode == CACHE_MODE_VALIDATE
        else None
    )
    os.environ["DGKV_V1_TELEMETRY_PATH"] = str(telemetry_path)
    os.environ["DGKV_V1_TELEMETRY_PROFILE"] = "1" if profile_cuda else "0"
    os.environ["DGKV_PROFILE_COMPONENTS"] = (
        "1" if stage == "profile" and profile_cuda else "0"
    )
    initialized = _initialize_engine(
        config,
        mode,
        process_root,
        min_output_tokens=config.min_output_tokens,
        reader_parity_path=reader_parity_path,
    )
    gpu_before = _gpu_state()
    generation = _one_generation(initialized, config, telemetry_path)
    gpu_after = _gpu_state()
    # Persist what was generated before any contract check can raise.  The
    # first stage-03 run failed after 1,024 tokens and kept only counters, so
    # nothing showed whether the output itself was sound.
    atomic_write_json(
        process_root / f"generation_attempt_{attempt:02d}.json",
        {"schema_version": 1, "stage": stage, "mode": mode, "generation": generation},
    )
    print(
        f"[worker] {stage} {mode}: {generation['finalized_output_tokens']} tokens, "
        f"termination={generation['termination_kind']}, "
        f"wall={generation['generation_wall_seconds']:.2f}s",
        flush=True,
    )
    _assert_minimum_output(config, generation)
    _assert_int4_runtime_contract(mode, generation["telemetry"])
    payload: dict[str, Any] = {
        "schema_version": 1,
        "stage": stage,
        "mode": mode,
        "measurement_eligible": stage == "throughput" and mode in config.formal_comparison_modes,
        "profile_cuda": profile_cuda,
        "attempt": attempt,
        "telemetry_path": str(telemetry_path),
        "runtime": initialized["runtime"],
        "gpu_state": {"before": gpu_before, "after": gpu_after},
        "generation": generation,
    }
    if reader_parity_path is not None:
        parity = _reader_parity_summary(reader_parity_path, config)
        atomic_write_json(process_root / f"reader_parity_summary_attempt_{attempt:02d}.json", parity)
        payload["reader_parity"] = parity
        payload["reader_parity_path"] = str(reader_parity_path)
        payload["reader_parity_sha256"] = sha256_file(reader_parity_path)
        if not parity["passed"]:
            raise ExperimentWorkerError(
                "validation reader parity failed: " + "; ".join(parity["failures"])
            )
    if stage == "numerical" and mode == CACHE_MODE_DIRECT:
        payload["trace_comparison"] = _trace_comparison(artifact_root, generation)
    return payload


def _validate_capacity_measurement(
    *,
    tensor_contract_bytes: int,
    expected_total_bytes: int,
    cuda_allocated_delta_bytes: int,
) -> int:
    """Validate logical tensor bytes without treating allocator rounding as payload."""
    if tensor_contract_bytes != expected_total_bytes:
        raise ExperimentWorkerError(
            "allocated tensors disagree with the capacity contract: "
            f"{tensor_contract_bytes} logical bytes versus {expected_total_bytes} expected"
        )
    allocator_overhead_bytes = cuda_allocated_delta_bytes - tensor_contract_bytes
    if allocator_overhead_bytes < 0:
        raise ExperimentWorkerError(
            "CUDA allocator accounting is smaller than the tensor contract: "
            f"{cuda_allocated_delta_bytes} allocated bytes versus "
            f"{tensor_contract_bytes} logical bytes"
        )
    return allocator_overhead_bytes


def _memory_allocator_overhead(result: Mapping[str, Any]) -> int:
    included = result.get("included")
    if not isinstance(included, Mapping):
        raise ExperimentWorkerError("memory result is missing included byte accounting")
    total_bytes = int(included["total_bytes"])
    tensor_contract_bytes = int(result.get("tensor_contract_bytes", total_bytes))
    measured_delta = int(result["cuda_memory_allocated_delta_bytes"])
    derived = _validate_capacity_measurement(
        tensor_contract_bytes=tensor_contract_bytes,
        expected_total_bytes=total_bytes,
        cuda_allocated_delta_bytes=measured_delta,
    )
    reported = result.get("cuda_allocator_overhead_bytes")
    if reported is not None and int(reported) != derived:
        raise ExperimentWorkerError(
            "memory result reports allocator overhead inconsistent with its byte accounting"
        )
    return derived


def _allocate_memory(
    config: H100INT4Config,
    mode: str,
    capacity: int,
) -> dict[str, Any]:
    torch, gpu = _validate_h100(config)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before_allocated = int(torch.cuda.memory_allocated())
    before_reserved = int(torch.cuda.memory_reserved())
    num_blocks = (capacity + config.block_size - 1) // config.block_size
    max_groups = (capacity + 255) // 256
    tensors: list[Any] = []
    metadata_tensor_bytes: dict[str, int] = {}
    if mode == CACHE_MODE_BF16:
        expected = dense_cache_capacity_bytes(capacity, block_size=config.block_size)
        for layer_index in range(30):
            geometry = diffusion_gemma_layer_geometry(layer_index)
            tensors.append(
                torch.empty(
                    2,
                    num_blocks,
                    config.block_size,
                    geometry.num_kv_heads,
                    geometry.head_dim,
                    # The dense baseline cache holds the model's activations.
                    dtype=torch.bfloat16,
                    device="cuda",
                )
            )
    elif mode == CACHE_MODE_DIRECT:
        expected = cache_capacity_bytes(
            capacity,
            request_slots=1,
            block_size=config.block_size,
        )
        for layer_index in range(30):
            geometry = diffusion_gemma_layer_geometry(layer_index)
            payload_spec = DGKVPagedPayloadSpec(
                num_blocks,
                config.block_size,
                geometry.num_kv_heads,
                geometry.head_dim,
            )
            scale_spec = DGKVLayerScaleBankSpec(
                1,
                max_groups,
                geometry.num_kv_heads,
                geometry.head_dim,
            )
            tensors.append(torch.empty(payload_spec.shape, dtype=torch.uint8, device="cuda"))
            tensors.append(torch.empty(scale_spec.shape, dtype=torch.float16, device="cuda"))
        DGKVRequestMetadataSpec(1, max_groups, capacity).validate()
        metadata_tensors = {
            "group_start": torch.empty((1, max_groups), dtype=torch.int32, device="cuda"),
            "group_valid_length": torch.empty(
                (1, max_groups), dtype=torch.int32, device="cuda"
            ),
            "group_state": torch.empty((1, max_groups), dtype=torch.uint8, device="cuda"),
            "group_count": torch.empty((1,), dtype=torch.int32, device="cuda"),
            "token_to_group": torch.empty((1, capacity), dtype=torch.int32, device="cuda"),
            "original_position": torch.empty((1, capacity), dtype=torch.int32, device="cuda"),
            "request_valid": torch.empty((1,), dtype=torch.bool, device="cuda"),
            "dgkv_committed_tokens": torch.empty((1,), dtype=torch.int32, device="cuda"),
            # The model state owns this scheduler-row-to-request-slot map.  It
            # is read by every packed reader launch, so the logical capacity
            # contract must reserve it too.
            "dgkv_request_slots": torch.empty((1,), dtype=torch.int32, device="cuda"),
            "layer_write_mask": torch.empty((1, max_groups), dtype=torch.int32, device="cuda"),
            "pending_group_control": torch.empty((1, 3), dtype=torch.int32, device="cuda"),
        }
        metadata_tensor_bytes = {
            name: tensor.numel() * tensor.element_size()
            for name, tensor in metadata_tensors.items()
        }
        if sum(metadata_tensor_bytes.values()) != expected["metadata_bytes"]:
            raise ExperimentWorkerError(
                "INT4 metadata tensor allocation disagrees with the logical metadata contract"
            )
        tensors.extend(metadata_tensors.values())
    else:
        raise ExperimentWorkerError("memory stage accepts only formal comparison modes")
    tensor_contract_bytes = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
    torch.cuda.synchronize()
    after_allocated = int(torch.cuda.memory_allocated())
    after_reserved = int(torch.cuda.memory_reserved())
    measured_delta = after_allocated - before_allocated
    allocator_overhead_bytes = _validate_capacity_measurement(
        tensor_contract_bytes=tensor_contract_bytes,
        expected_total_bytes=expected["total_bytes"],
        cuda_allocated_delta_bytes=measured_delta,
    )
    return {
        "schema_version": 1,
        "stage": "memory",
        "mode": mode,
        "token_capacity": capacity,
        "measurement_scope": "cache_capacity_only",
        "included": expected,
        "excluded": [
            "model_weights",
            "activations",
            "cuda_workspaces",
            "allocator_overhead",
            "fragmentation",
            "mechanism_telemetry_counters",
        ],
        "tensor_contract_bytes": tensor_contract_bytes,
        "metadata_tensor_bytes": metadata_tensor_bytes,
        "cuda_memory_allocated_delta_bytes": measured_delta,
        "cuda_allocator_overhead_bytes": allocator_overhead_bytes,
        "cuda_memory_reserved_delta_bytes": after_reserved - before_reserved,
        "gpu": gpu,
    }


_NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_GSM8K_FINAL_ANSWER = re.compile(r"####\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_PYTHON_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
_TERMINATION_KINDS = frozenset({"eos", "max_output_tokens", "runtime_stop", "unknown"})
# Quality prompts go through the model's own chat template, as the PG-19 lock
# does: DiffusionGemma is instruction-tuned and a bare completion prompt would
# measure prompt-format mismatch in both modes rather than the KV cache.
QUALITY_PROMPT_FORMAT = "chat_template_user_turn"
GSM8K_USER_TEMPLATE = (
    "Solve the following grade-school math problem. Reason step by step, then "
    "write the final answer as a number on its own last line in the form "
    "'#### <number>'.\n\n{question}"
)
GSM8K_EXTRACTION = "final-hash-line-else-last-number-v1"
HUMANEVAL_USER_TEMPLATE = (
    "Complete the following Python function. Reply with the complete function, "
    "including its signature and any imports it needs, in a single ```python "
    "code block.\n\n```python\n{prompt}\n```"
)
HUMANEVAL_EXTRACTION = "entry-point-python-block-else-continuation-v1"
QUALITY_PROGRESS_INTERVAL = 25
_SANDBOX_ERROR_CHARS = 2000


def _canonical_number(value: str) -> str:
    """Normalize one numeric answer so 18, 18.0, and 1,8 style variants compare."""
    cleaned = value.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        number = Decimal(cleaned)
    except InvalidOperation:
        return cleaned
    if not number.is_finite():
        return cleaned
    if number == number.to_integral_value():
        return str(int(number))
    return format(number.normalize(), "f")


def _extract_gsm8k_answer(text: str) -> tuple[str, str]:
    """Return the predicted answer and how it was found.

    The prompt asks for a final ``#### <number>`` line (strict match); when
    the model omits it, the last number in the reply is used (flexible match),
    as common GSM8K harnesses do.
    """
    finals = _GSM8K_FINAL_ANSWER.findall(text)
    if finals:
        return _canonical_number(finals[-1]), "final_hash_line"
    numbers = _NUMBER.findall(text.replace("$", ""))
    if numbers:
        return _canonical_number(numbers[-1]), "last_number"
    return "", "none"


def _gsm8k_rows(config: H100INT4Config) -> tuple[list[dict[str, str | int]], dict[str, Any]]:
    """Load the staging-verified GSM8K lock; quality never downloads data on H100."""
    try:
        return load_offline_gsm8k_rows(config)
    except InputStageError as error:
        raise ExperimentWorkerError(f"offline GSM8K validation failed: {error}") from error


def _quality_example_count(config: H100INT4Config, benchmark: str, run_kind: str) -> int:
    if run_kind == RUN_KIND_SMOKE:
        return SMOKE_GSM8K_EXAMPLES if benchmark == "gsm8k" else SMOKE_HUMANEVAL_EXAMPLES
    if run_kind != RUN_KIND_FORMAL:
        raise ExperimentWorkerError(f"unsupported run kind: {run_kind}")
    if benchmark == "gsm8k":
        return config.gsm8k_expected_examples
    return config.humaneval_expected_examples


def _quality_selected_rows(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Return the first ``count`` rows by index; the full lock is always verified."""
    ordered = sorted(rows, key=lambda row: int(row["index"]))
    if [int(row["index"]) for row in ordered[:count]] != list(range(count)):
        raise ExperimentWorkerError("quality lock indices are not contiguous from zero")
    return ordered[:count]


def _int4_violation_limit(examples: int) -> int:
    """Largest number of INT4 request-contract violations a quality stage tolerates.

    A single invalidated request is recorded and excluded from the
    contract-valid accuracy instead of discarding hours of results; more than
    one percent indicates a systematic runtime defect and aborts the stage.
    """
    return max(2, math.ceil(0.01 * examples))


def _gsm8k_user_message(question: str) -> str:
    return GSM8K_USER_TEMPLATE.format(question=question)


def _humaneval_user_message(prompt: str) -> str:
    return HUMANEVAL_USER_TEMPLATE.format(prompt=prompt.rstrip())


def _chat_prompt_ids(tokenizer: Any, user_message: str) -> list[int]:
    """Render one user turn with the model's chat template, as the PG-19 lock does."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return [int(value) for value in tokenizer.encode(str(text), add_special_tokens=False)]


def _quality_prompt_identity(benchmark: str) -> dict[str, str]:
    template = GSM8K_USER_TEMPLATE if benchmark == "gsm8k" else HUMANEVAL_USER_TEMPLATE
    extraction = GSM8K_EXTRACTION if benchmark == "gsm8k" else HUMANEVAL_EXTRACTION
    return {
        "format": QUALITY_PROMPT_FORMAT,
        "user_template": template,
        "template_sha256": sha256(template.encode("utf-8")).hexdigest(),
        "extraction": extraction,
    }


def _quality_identity(
    config: H100INT4Config,
    mode: str,
    initialized: Mapping[str, Any],
    gsm8k: Mapping[str, Any],
    *,
    examples: int,
) -> dict[str, Any]:
    runtime = initialized.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ExperimentWorkerError("quality engine has no runtime provenance")
    return {
        "schema_version": QUALITY_CHECKPOINT_SCHEMA_VERSION,
        "stage": "quality",
        "mode": mode,
        "release_identity": {
            "image_reference": runtime.get("image_reference"),
            "source_commit": runtime.get("source_commit"),
        },
        "config_contract_sha256": config_contract_sha256(config),
        "model": {
            "repository": config.execution_repository,
            "revision": config.execution_revision,
        },
        "dataset": {
            "repository": config.gsm8k_repository,
            "revision": config.gsm8k_revision,
            "examples": examples,
            "lock_sha256": gsm8k.get("sha256"),
            "manifest_sha256": gsm8k.get("manifest_sha256"),
        },
        "prompt": _quality_prompt_identity("gsm8k"),
        "sampling": {
            "seed": config.seed,
            "min_tokens": 0,
            "max_tokens": config.max_output_tokens,
            "ignore_eos": False,
        },
    }


def _quality_checkpoint_manifest(
    process_root: Path,
    identity: Mapping[str, Any],
    *,
    expected_examples: int,
) -> tuple[Path, str]:
    """Create or validate the immutable identity for a resumable quality run."""
    path = process_root / "quality_checkpoint_manifest.json"
    identity_payload = dict(identity)
    identity_sha256 = _canonical_sha256(identity_payload)
    expected = {
        "schema_version": QUALITY_CHECKPOINT_SCHEMA_VERSION,
        "identity": identity_payload,
        "identity_sha256": identity_sha256,
        "expected_examples": expected_examples,
    }
    if path.exists():
        actual = _read_json_object(path, "quality checkpoint manifest")
        if actual != expected:
            raise ExperimentWorkerError(
                "quality checkpoint identity does not match this release, config, dataset, "
                "prompt, or sampling contract"
            )
    else:
        legacy = process_root / "per_example.jsonl"
        if legacy.exists():
            raise ExperimentWorkerError(
                "legacy quality checkpoint cannot be resumed without a schema-v2 identity manifest"
            )
        atomic_write_json(path, expected)
    return path, identity_sha256


def _quality_record_path(records_root: Path, index: int) -> Path:
    return records_root / f"{index:04d}.json"


def _quality_expected_answer(row: Mapping[str, Any]) -> str:
    answer = row.get("answer")
    if not isinstance(answer, str):
        raise ExperimentWorkerError("GSM8K row has no answer")
    numbers = _NUMBER.findall(answer.split("####")[-1].replace("$", ""))
    return _canonical_number(numbers[-1]) if numbers else ""


def _quality_question_sha256(row: Mapping[str, Any]) -> str:
    question = row.get("question")
    if not isinstance(question, str):
        raise ExperimentWorkerError("GSM8K row has no question")
    return sha256(_gsm8k_user_message(question).encode("utf-8")).hexdigest()


def _quality_telemetry(
    mode: str,
    telemetry_path: Path,
    request_id: str,
) -> tuple[dict[str, Any], str | None]:
    """Load one request's telemetry and name its INT4 contract violation, if any.

    A KV_BF16 request reporting INT4 behavior stays fatal: it would mean the
    wrong cache ran.  An INT4 request whose packed state was invalidated is
    recorded against its example and bounded by ``_int4_violation_limit``.
    """
    telemetry = _load_telemetry_record(telemetry_path, request_id)
    try:
        _assert_int4_runtime_contract(mode, telemetry)
    except ExperimentWorkerError as error:
        if mode != CACHE_MODE_DIRECT:
            raise
        return telemetry, str(error)
    return telemetry, None


_QUALITY_TELEMETRY_NAME = re.compile(r"^quality_telemetry_attempt_[0-9]{2,}\.jsonl$")


def _next_quality_telemetry_path(process_root: Path) -> Path:
    """Allocate a fresh per-attempt telemetry file without appending retries."""
    legacy = process_root / "quality_telemetry.jsonl"
    if legacy.exists():
        raise ExperimentWorkerError(
            "legacy quality telemetry cannot be resumed under the schema-v2 checkpoint contract"
        )
    attempt = 1
    while (process_root / f"quality_telemetry_attempt_{attempt:02d}.jsonl").exists():
        attempt += 1
    return process_root / f"quality_telemetry_attempt_{attempt:02d}.jsonl"


def _validate_request_evidence(
    record: Mapping[str, Any],
    *,
    mode: str,
    config: H100INT4Config,
    artifact_root: Path,
    label: str,
) -> tuple[list[int], str, dict[str, Any], str | None]:
    """Shared per-example checks: tokens, termination, telemetry, INT4 contract."""
    token_ids = record.get("generated_token_ids")
    if not isinstance(token_ids, list) or not all(isinstance(value, int) for value in token_ids):
        raise ExperimentWorkerError(f"{label} has invalid generated token IDs")
    if record.get("generated_token_ids_sha256") != token_ids_sha256(token_ids):
        raise ExperimentWorkerError(f"{label} has an invalid token hash")
    if record.get("finalized_output_tokens") != len(token_ids):
        raise ExperimentWorkerError(f"{label} has inconsistent token accounting")
    if record.get("termination_kind") not in _TERMINATION_KINDS:
        raise ExperimentWorkerError(f"{label} has an invalid termination kind")
    if not isinstance(record.get("finish_reason"), str) or not isinstance(record.get("stop_reason"), str):
        raise ExperimentWorkerError(f"{label} has invalid termination provenance")
    expected_termination = _termination_kind(
        token_ids,
        finish_reason=str(record["finish_reason"]),
        stop_reason=str(record["stop_reason"]),
        config=config,
    )
    if record.get("termination_kind") != expected_termination:
        raise ExperimentWorkerError(f"{label} termination kind does not match its completion")
    request_id = record.get("telemetry_request_id")
    if not isinstance(request_id, str) or not request_id:
        raise ExperimentWorkerError(f"{label} has no telemetry request ID")
    telemetry_path = _artifact_file(artifact_root, record.get("telemetry_path"), f"{label} telemetry")
    if not _QUALITY_TELEMETRY_NAME.fullmatch(telemetry_path.name):
        raise ExperimentWorkerError(f"{label} uses an invalid telemetry attempt path")
    telemetry, violation = _quality_telemetry(mode, telemetry_path, request_id)
    if record.get("int4_contract_violation") != violation:
        raise ExperimentWorkerError(f"{label} INT4 contract status does not match its telemetry")
    runtime = telemetry.get("int4_runtime")
    if mode == CACHE_MODE_DIRECT:
        if not isinstance(runtime, dict):
            raise ExperimentWorkerError(f"{label} has no INT4 mechanism counters")
        if record.get("int4_runtime") != runtime:
            raise ExperimentWorkerError(f"{label} INT4 counters do not match telemetry")
    elif record.get("int4_runtime") is not None:
        raise ExperimentWorkerError(f"KV_BF16 {label} contains INT4 counters")
    return token_ids, expected_termination, telemetry, violation


def _validate_quality_record(
    record: Mapping[str, Any],
    row: Mapping[str, Any],
    *,
    mode: str,
    config: H100INT4Config,
    identity_sha256: str,
    artifact_root: Path,
) -> dict[str, Any]:
    index = row.get("index")
    if not isinstance(index, int):
        raise ExperimentWorkerError("GSM8K row has an invalid index")
    if record.get("schema_version") != QUALITY_CHECKPOINT_SCHEMA_VERSION:
        raise ExperimentWorkerError(f"quality checkpoint {index} has an unsupported schema")
    expected = {
        "index": index,
        "mode": mode,
        "checkpoint_identity_sha256": identity_sha256,
        "question_sha256": _quality_question_sha256(row),
        "expected_answer": _quality_expected_answer(row),
    }
    mismatch = {key: {"expected": value, "actual": record.get(key)} for key, value in expected.items()
                if record.get(key) != value}
    if mismatch:
        raise ExperimentWorkerError(f"quality checkpoint {index} identity mismatch: {mismatch}")
    _validate_request_evidence(
        record,
        mode=mode,
        config=config,
        artifact_root=artifact_root,
        label=f"quality checkpoint {index}",
    )
    generated_text = record.get("generated_text")
    predicted_answer = record.get("predicted_answer")
    if not isinstance(generated_text, str) or not isinstance(predicted_answer, str):
        raise ExperimentWorkerError(f"quality checkpoint {index} has invalid generated text")
    if (predicted_answer, record.get("extraction_method")) != _extract_gsm8k_answer(generated_text):
        raise ExperimentWorkerError(f"quality checkpoint {index} predicted answer does not match its text")
    expected_match = predicted_answer == _quality_expected_answer(row)
    if record.get("exact_match") is not expected_match:
        raise ExperimentWorkerError(f"quality checkpoint {index} exact_match is inconsistent")
    return dict(record)


def _quality_mechanism_summary(
    *,
    mode: str,
    records: list[Mapping[str, Any]],
    artifact_root: Path,
    checkpoint_manifest_path: Path,
) -> dict[str, Any]:
    termination_kinds = Counter(str(record["termination_kind"]) for record in records)
    violations = [
        {"index": int(record["index"]), "reason": str(record["int4_contract_violation"])}
        for record in records
        if record.get("int4_contract_violation")
    ]
    summary: dict[str, Any] = {
        "schema_version": QUALITY_CHECKPOINT_SCHEMA_VERSION,
        "stage": "quality",
        "mode": mode,
        "requests": len(records),
        "all_request_contracts_valid": not violations,
        "int4_contract_violations": violations,
        "int4_contract_violation_limit": _int4_violation_limit(len(records)),
        "termination_kinds": dict(sorted(termination_kinds.items())),
        "checkpoint_manifest_path": str(checkpoint_manifest_path),
        "checkpoint_manifest_sha256": sha256_file(checkpoint_manifest_path),
    }
    telemetry_paths: dict[str, Path] = {}
    for index, record in enumerate(records):
        path = _artifact_file(
            artifact_root,
            record.get("telemetry_path"),
            f"quality checkpoint {index} telemetry",
        )
        telemetry_paths[str(path)] = path
    summary["telemetry_files"] = [
        {"path": path, "sha256": sha256_file(candidate)}
        for path, candidate in sorted(telemetry_paths.items())
    ]
    if mode == CACHE_MODE_DIRECT:
        # Mechanism totals cover contract-valid requests only; violating
        # requests are listed above with their reasons.
        totals: Counter[str] = Counter()
        for record in records:
            runtime = record.get("int4_runtime")
            if not isinstance(runtime, Mapping):
                raise ExperimentWorkerError("INT4 quality record is missing mechanism counters")
            if record.get("int4_contract_violation"):
                continue
            for name, value in runtime.items():
                if name != "request_valid":
                    totals[name] += int(value)
        summary["int4_runtime_counter_totals"] = dict(sorted(totals.items()))
        summary["request_valid_count"] = len(records) - len(violations)
    return summary


def _quality_progress(
    benchmark: str,
    mode: str,
    *,
    done: int,
    total: int,
    correct: int,
    violations: int,
    started: float,
) -> None:
    """Report progress; this also keeps the orchestrator's silence watchdog fed."""
    elapsed = time.monotonic() - started
    print(
        f"[quality {benchmark} {mode}] {done}/{total} correct={correct} "
        f"int4_violations={violations} elapsed={elapsed:.0f}s",
        flush=True,
    )


def _generate_chat_request(
    initialized: Mapping[str, Any],
    user_message: str,
    label: str,
) -> tuple[Any, Any, list[int]]:
    prompt_ids = _chat_prompt_ids(initialized["tokenizer"], user_message)
    outputs = initialized["llm"].generate(
        {"prompt_token_ids": prompt_ids}, initialized["sampling"], use_tqdm=False
    )
    if len(outputs) != 1 or len(outputs[0].outputs) != 1:
        raise ExperimentWorkerError(f"{label} returned an unexpected output count")
    return outputs[0], outputs[0].outputs[0], prompt_ids


def _completion_evidence(
    request: Any,
    completion: Any,
    prompt_ids: list[int],
    *,
    mode: str,
    config: H100INT4Config,
    telemetry_path: Path,
) -> dict[str, Any]:
    token_ids = [int(value) for value in completion.token_ids]
    finish_reason = str(getattr(completion, "finish_reason", ""))
    stop_reason = str(getattr(completion, "stop_reason", ""))
    telemetry, violation = _quality_telemetry(mode, telemetry_path, str(request.request_id))
    return {
        "prompt_tokens": len(prompt_ids),
        "prompt_token_ids_sha256": token_ids_sha256(prompt_ids),
        "generated_text": str(completion.text),
        "generated_token_ids": token_ids,
        "generated_token_ids_sha256": token_ids_sha256(token_ids),
        "finalized_output_tokens": len(token_ids),
        "finish_reason": finish_reason,
        "stop_reason": stop_reason,
        "termination_kind": _termination_kind(
            token_ids,
            finish_reason=finish_reason,
            stop_reason=stop_reason,
            config=config,
        ),
        "telemetry_request_id": str(request.request_id),
        "telemetry_path": str(telemetry_path),
        "int4_runtime": telemetry.get("int4_runtime"),
        "int4_contract_violation": violation,
    }


def _check_violation_limit(benchmark: str, mode: str, violations: int, total: int) -> None:
    limit = _int4_violation_limit(total)
    if violations > limit:
        raise ExperimentWorkerError(
            f"{benchmark} {mode} recorded {violations} INT4 request-contract violations; "
            f"more than {limit} indicates a systematic runtime defect"
        )


def _run_quality(
    config: H100INT4Config,
    mode: str,
    process_root: Path,
    artifact_root: Path,
    run_kind: str,
) -> dict[str, Any]:
    telemetry_path = _next_quality_telemetry_path(process_root)
    os.environ["DGKV_V1_TELEMETRY_PATH"] = str(telemetry_path)
    os.environ["DGKV_V1_TELEMETRY_PROFILE"] = "0"
    os.environ["DGKV_PROFILE_COMPONENTS"] = "0"
    initialized = _initialize_engine(config, mode, process_root)
    all_rows, gsm8k = _gsm8k_rows(config)
    expected_examples = _quality_example_count(config, "gsm8k", run_kind)
    rows = _quality_selected_rows(all_rows, expected_examples)
    checkpoint_manifest_path, identity_sha256 = _quality_checkpoint_manifest(
        process_root,
        _quality_identity(config, mode, initialized, gsm8k, examples=expected_examples),
        expected_examples=expected_examples,
    )
    records_root = process_root / "per_example"
    records_root.mkdir(parents=True, exist_ok=True)
    completed: dict[int, dict[str, Any]] = {}
    expected_paths = {
        _quality_record_path(records_root, int(row["index"])).name for row in rows
    }
    actual_paths = {path.name for path in records_root.glob("*.json")}
    unexpected = actual_paths - expected_paths
    if unexpected:
        raise ExperimentWorkerError(f"quality checkpoint contains unexpected records: {sorted(unexpected)}")
    for row in rows:
        index = int(row["index"])
        record_path = _quality_record_path(records_root, index)
        if record_path.exists():
            completed[index] = _validate_quality_record(
                _read_json_object(record_path, f"quality checkpoint {index}"),
                row,
                mode=mode,
                config=config,
                identity_sha256=identity_sha256,
                artifact_root=artifact_root,
            )
    started = time.monotonic()
    correct = sum(bool(record["exact_match"]) for record in completed.values())
    violations = sum(bool(record.get("int4_contract_violation")) for record in completed.values())
    for row in rows:
        index = int(row["index"])
        if index in completed:
            continue
        question = row.get("question")
        if not isinstance(question, str):
            raise ExperimentWorkerError(f"GSM8K row {index} has no question")
        request, completion, prompt_ids = _generate_chat_request(
            initialized, _gsm8k_user_message(question), f"GSM8K row {index}"
        )
        evidence = _completion_evidence(
            request,
            completion,
            prompt_ids,
            mode=mode,
            config=config,
            telemetry_path=telemetry_path,
        )
        predicted, method = _extract_gsm8k_answer(evidence["generated_text"])
        expected = _quality_expected_answer(row)
        record = {
            "schema_version": QUALITY_CHECKPOINT_SCHEMA_VERSION,
            "index": index,
            "mode": mode,
            "checkpoint_identity_sha256": identity_sha256,
            "question_sha256": _quality_question_sha256(row),
            "expected_answer": expected,
            "predicted_answer": predicted,
            "extraction_method": method,
            "exact_match": predicted == expected,
            **evidence,
        }
        record_path = _quality_record_path(records_root, index)
        atomic_write_json(record_path, record)
        completed[index] = _validate_quality_record(
            record,
            row,
            mode=mode,
            config=config,
            identity_sha256=identity_sha256,
            artifact_root=artifact_root,
        )
        correct += int(record["exact_match"])
        violations += int(bool(record["int4_contract_violation"]))
        _check_violation_limit("gsm8k", mode, violations, expected_examples)
        if len(completed) % QUALITY_PROGRESS_INTERVAL == 0 or len(completed) == expected_examples:
            _quality_progress(
                "gsm8k",
                mode,
                done=len(completed),
                total=expected_examples,
                correct=correct,
                violations=violations,
                started=started,
            )
    ordered = [completed[index] for index in range(expected_examples)]
    correct = sum(bool(row["exact_match"]) for row in ordered)
    checkpoint = process_root / "per_example.jsonl"
    atomic_write_text(
        checkpoint,
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in ordered),
    )
    mechanism_summary = _quality_mechanism_summary(
        mode=mode,
        records=ordered,
        artifact_root=artifact_root,
        checkpoint_manifest_path=checkpoint_manifest_path,
    )
    mechanism_summary_path = process_root / "quality_mechanism_summary.json"
    atomic_write_json(mechanism_summary_path, mechanism_summary)
    return {
        "schema_version": 1,
        "stage": "quality",
        "benchmark": "gsm8k",
        "mode": mode,
        "run_kind": run_kind,
        "dataset_repository": config.gsm8k_repository,
        "dataset_revision": config.gsm8k_revision,
        "examples": len(ordered),
        "correct": correct,
        "exact_match": correct / len(ordered),
        "per_example_path": str(checkpoint),
        "per_example_sha256": sha256_file(checkpoint),
        "quality_checkpoint_manifest_path": str(checkpoint_manifest_path),
        "quality_checkpoint_manifest_sha256": sha256_file(checkpoint_manifest_path),
        "quality_mechanism_summary_path": str(mechanism_summary_path),
        "quality_mechanism_summary_sha256": sha256_file(mechanism_summary_path),
        # Keep the sealed telemetry references in the outer result as well.
        # The parent validates every result reference before it marks this
        # quality process complete, rather than deferring a missing or linked
        # telemetry file until aggregate.
        "telemetry_files": mechanism_summary["telemetry_files"],
        "termination_kinds": mechanism_summary["termination_kinds"],
        "runtime": initialized["runtime"],
    }


def _humaneval_rows(config: H100INT4Config) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load the staging-verified HumanEval lock; quality never downloads data on H100."""
    try:
        return load_offline_humaneval_rows(config)
    except InputStageError as error:
        raise ExperimentWorkerError(f"offline HumanEval validation failed: {error}") from error


def _extract_code_completion(generated_text: str, entry_point: str) -> str:
    """Return the code to append after the HumanEval prompt.

    A reply's ```python block that defines ``entry_point`` is taken whole, so
    helper functions and imports survive; the prompt's stub is then simply
    redefined.  Without such a block the first code block, or else the raw
    reply, is treated as a continuation of the prompt's function body.
    """
    blocks = _PYTHON_BLOCK.findall(generated_text)
    definition = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", re.MULTILINE)
    for block in blocks:
        if definition.search(block):
            return block.rstrip()
    if blocks:
        return blocks[0].rstrip()
    return generated_text.rstrip()


def _humaneval_program(prompt: str, extracted_code: str, test: str, entry_point: str) -> str:
    return f"{prompt}\n{extracted_code}\n\n{test}\ncheck({entry_point})\n"


def _execute_code_sandbox(
    full_code: str,
    timeout_seconds: float = 5.0,
) -> tuple[bool, str]:
    """Run one program in an isolated interpreter, scratch directory, and bare environment."""
    with tempfile.TemporaryDirectory(prefix="dgkv-humaneval-") as workdir:
        environment = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": workdir,
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", full_code],
                cwd=workdir,
                env=environment,
                timeout=timeout_seconds,
                capture_output=True,
                text=True,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"Timed out after {timeout_seconds}s"
        except Exception as exc:
            return False, f"Sandbox execution error: {exc}"
    passed = proc.returncode == 0
    error_msg = "" if passed else (proc.stderr.strip() or f"Process exited with {proc.returncode}")
    return passed, error_msg[-_SANDBOX_ERROR_CHARS:]


def _quality_humaneval_identity(
    config: H100INT4Config,
    mode: str,
    initialized: Mapping[str, Any],
    humaneval: Mapping[str, Any],
    *,
    examples: int,
) -> dict[str, Any]:
    runtime = initialized.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ExperimentWorkerError("quality engine has no runtime provenance")
    return {
        "schema_version": QUALITY_CHECKPOINT_SCHEMA_VERSION,
        "stage": "quality",
        "benchmark": "humaneval",
        "mode": mode,
        "release_identity": {
            "image_reference": runtime.get("image_reference"),
            "source_commit": runtime.get("source_commit"),
        },
        "config_contract_sha256": config_contract_sha256(config),
        "model": {
            "repository": config.execution_repository,
            "revision": config.execution_revision,
        },
        "dataset": {
            "repository": config.humaneval_repository,
            "revision": config.humaneval_revision,
            "examples": examples,
            "lock_sha256": humaneval.get("sha256"),
            "manifest_sha256": humaneval.get("manifest_sha256"),
        },
        "prompt": _quality_prompt_identity("humaneval"),
        "sampling": {
            "seed": config.seed,
            "min_tokens": 0,
            "max_tokens": config.max_output_tokens,
            "ignore_eos": False,
        },
    }


def _validate_humaneval_record(
    record: Mapping[str, Any],
    row: Mapping[str, Any],
    *,
    mode: str,
    config: H100INT4Config,
    identity_sha256: str,
    artifact_root: Path,
) -> dict[str, Any]:
    index = row.get("index")
    if not isinstance(index, int):
        raise ExperimentWorkerError("HumanEval row has an invalid index")
    if record.get("schema_version") != QUALITY_CHECKPOINT_SCHEMA_VERSION:
        raise ExperimentWorkerError(f"quality humaneval checkpoint {index} has an unsupported schema")
    prompt = row.get("prompt")
    entry_point = row.get("entry_point")
    if not isinstance(prompt, str) or not isinstance(entry_point, str):
        raise ExperimentWorkerError("HumanEval row has no prompt or entry point")
    expected = {
        "index": index,
        "task_id": row.get("task_id"),
        "mode": mode,
        "benchmark": "humaneval",
        "checkpoint_identity_sha256": identity_sha256,
        "prompt_sha256": sha256(_humaneval_user_message(prompt).encode("utf-8")).hexdigest(),
    }
    mismatch = {
        key: {"expected": value, "actual": record.get(key)}
        for key, value in expected.items()
        if record.get(key) != value
    }
    if mismatch:
        raise ExperimentWorkerError(f"quality humaneval checkpoint {index} identity mismatch: {mismatch}")
    label = f"quality humaneval checkpoint {index}"
    token_ids, termination, telemetry, violation = _validate_request_evidence(
        record,
        mode=mode,
        config=config,
        artifact_root=artifact_root,
        label=label,
    )
    generated_text = record.get("generated_text")
    if not isinstance(generated_text, str):
        raise ExperimentWorkerError(f"{label} has invalid generated text")
    if record.get("extracted_code") != _extract_code_completion(generated_text, entry_point):
        raise ExperimentWorkerError(f"{label} extracted code does not match its text")
    passed = record.get("passed")
    if not isinstance(passed, bool):
        raise ExperimentWorkerError(f"{label} passed field must be a boolean")
    if record.get("exact_match") is not passed:
        raise ExperimentWorkerError(f"{label} exact_match is inconsistent with passed")
    return {
        "schema_version": QUALITY_CHECKPOINT_SCHEMA_VERSION,
        "index": index,
        "task_id": row["task_id"],
        "mode": mode,
        "benchmark": "humaneval",
        "checkpoint_identity_sha256": identity_sha256,
        "prompt_sha256": expected["prompt_sha256"],
        "passed": passed,
        "exact_match": passed,
        "error_message": str(record.get("error_message", "")),
        "generated_text": generated_text,
        "extracted_code": str(record.get("extracted_code", "")),
        "prompt_tokens": record.get("prompt_tokens"),
        "prompt_token_ids_sha256": record.get("prompt_token_ids_sha256"),
        "generated_token_ids": token_ids,
        "generated_token_ids_sha256": token_ids_sha256(token_ids),
        "finalized_output_tokens": len(token_ids),
        "finish_reason": str(record["finish_reason"]),
        "stop_reason": str(record["stop_reason"]),
        "termination_kind": termination,
        "telemetry_path": str(record["telemetry_path"]),
        "telemetry_request_id": str(record["telemetry_request_id"]),
        "int4_runtime": telemetry.get("int4_runtime"),
        "int4_contract_violation": violation,
    }


def _run_quality_humaneval(
    config: H100INT4Config,
    mode: str,
    process_root: Path,
    artifact_root: Path,
    run_kind: str,
) -> dict[str, Any]:
    telemetry_path = _next_quality_telemetry_path(process_root)
    os.environ["DGKV_V1_TELEMETRY_PATH"] = str(telemetry_path)
    os.environ["DGKV_V1_TELEMETRY_PROFILE"] = "0"
    os.environ["DGKV_PROFILE_COMPONENTS"] = "0"
    initialized = _initialize_engine(config, mode, process_root)
    all_rows, humaneval = _humaneval_rows(config)
    expected_examples = _quality_example_count(config, "humaneval", run_kind)
    rows = _quality_selected_rows(all_rows, expected_examples)
    checkpoint_manifest_path, identity_sha256 = _quality_checkpoint_manifest(
        process_root,
        _quality_humaneval_identity(
            config, mode, initialized, humaneval, examples=expected_examples
        ),
        expected_examples=expected_examples,
    )
    records_root = process_root / "per_example"
    records_root.mkdir(parents=True, exist_ok=True)
    completed: dict[int, dict[str, Any]] = {}
    expected_paths = {
        _quality_record_path(records_root, int(row["index"])).name for row in rows
    }
    actual_paths = {path.name for path in records_root.glob("*.json")}
    unexpected = actual_paths - expected_paths
    if unexpected:
        raise ExperimentWorkerError(f"quality checkpoint contains unexpected records: {sorted(unexpected)}")
    for row in rows:
        index = int(row["index"])
        record_path = _quality_record_path(records_root, index)
        if record_path.exists():
            completed[index] = _validate_humaneval_record(
                _read_json_object(record_path, f"quality humaneval checkpoint {index}"),
                row,
                mode=mode,
                config=config,
                identity_sha256=identity_sha256,
                artifact_root=artifact_root,
            )
    started = time.monotonic()
    passed_count = sum(bool(record["passed"]) for record in completed.values())
    violations = sum(bool(record.get("int4_contract_violation")) for record in completed.values())
    for row in rows:
        index = int(row["index"])
        if index in completed:
            continue
        prompt = row.get("prompt")
        test = row.get("test")
        entry_point = row.get("entry_point")
        if not isinstance(prompt, str) or not isinstance(test, str) or not isinstance(entry_point, str):
            raise ExperimentWorkerError(f"HumanEval row {index} is missing required fields")
        request, completion, prompt_ids = _generate_chat_request(
            initialized, _humaneval_user_message(prompt), f"HumanEval row {index}"
        )
        evidence = _completion_evidence(
            request,
            completion,
            prompt_ids,
            mode=mode,
            config=config,
            telemetry_path=telemetry_path,
        )
        extracted_code = _extract_code_completion(evidence["generated_text"], entry_point)
        passed, error_msg = _execute_code_sandbox(
            _humaneval_program(prompt, extracted_code, test, entry_point),
            timeout_seconds=config.humaneval_execution_timeout,
        )
        record = {
            "schema_version": QUALITY_CHECKPOINT_SCHEMA_VERSION,
            "index": index,
            "task_id": row["task_id"],
            "mode": mode,
            "benchmark": "humaneval",
            "checkpoint_identity_sha256": identity_sha256,
            "prompt_sha256": sha256(_humaneval_user_message(prompt).encode("utf-8")).hexdigest(),
            "passed": passed,
            "exact_match": passed,
            "error_message": error_msg,
            "extracted_code": extracted_code,
            **evidence,
        }
        validated = _validate_humaneval_record(
            record,
            row,
            mode=mode,
            config=config,
            identity_sha256=identity_sha256,
            artifact_root=artifact_root,
        )
        atomic_write_json(_quality_record_path(records_root, index), validated)
        completed[index] = validated
        passed_count += int(passed)
        violations += int(bool(record["int4_contract_violation"]))
        _check_violation_limit("humaneval", mode, violations, expected_examples)
        if len(completed) % QUALITY_PROGRESS_INTERVAL == 0 or len(completed) == expected_examples:
            _quality_progress(
                "humaneval",
                mode,
                done=len(completed),
                total=expected_examples,
                correct=passed_count,
                violations=violations,
                started=started,
            )
    ordered = [completed[index] for index in range(expected_examples)]
    passed_count = sum(bool(row["passed"]) for row in ordered)
    checkpoint = process_root / "per_example.jsonl"
    atomic_write_text(
        checkpoint,
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in ordered),
    )
    mechanism_summary = _quality_mechanism_summary(
        mode=mode,
        records=ordered,
        artifact_root=artifact_root,
        checkpoint_manifest_path=checkpoint_manifest_path,
    )
    mechanism_summary_path = process_root / "quality_mechanism_summary.json"
    atomic_write_json(mechanism_summary_path, mechanism_summary)
    return {
        "schema_version": 1,
        "stage": "quality",
        "benchmark": "humaneval",
        "mode": mode,
        "run_kind": run_kind,
        "dataset_repository": config.humaneval_repository,
        "dataset_revision": config.humaneval_revision,
        "examples": len(ordered),
        "correct": passed_count,
        "exact_match": passed_count / len(ordered),
        "pass_at_1": passed_count / len(ordered),
        "per_example_path": str(checkpoint),
        "per_example_sha256": sha256_file(checkpoint),
        "quality_checkpoint_manifest_path": str(checkpoint_manifest_path),
        "quality_checkpoint_manifest_sha256": sha256_file(checkpoint_manifest_path),
        "quality_mechanism_summary_path": str(mechanism_summary_path),
        "quality_mechanism_summary_sha256": sha256_file(mechanism_summary_path),
        "telemetry_files": mechanism_summary["telemetry_files"],
        "termination_kinds": mechanism_summary["termination_kinds"],
        "runtime": initialized["runtime"],
    }


def _validate_quality_mechanism(
    mechanism: Mapping[str, Any],
    records: Mapping[int, Mapping[str, Any]],
    *,
    mode: str,
    expected_examples: int,
    label: str,
) -> None:
    """Recompute the INT4 mechanism summary from contract-valid records."""
    violations = [
        {"index": int(index), "reason": str(record["int4_contract_violation"])}
        for index, record in sorted(records.items())
        if record.get("int4_contract_violation")
    ]
    if mechanism.get("int4_contract_violations") != violations:
        raise ExperimentWorkerError(f"{label} violation list does not match its records")
    if mechanism.get("all_request_contracts_valid") is not (not violations):
        raise ExperimentWorkerError(f"{label} contract-validity flag does not match its records")
    if len(violations) > _int4_violation_limit(expected_examples):
        raise ExperimentWorkerError(f"{label} exceeds the INT4 request-contract violation limit")
    if mode != CACHE_MODE_DIRECT:
        if violations or mechanism.get("int4_runtime_counter_totals") is not None:
            raise ExperimentWorkerError(f"KV_BF16 {label} mechanism summary contains INT4 counters")
        return
    if mechanism.get("request_valid_count") != expected_examples - len(violations):
        raise ExperimentWorkerError(f"{label} does not prove request validity for every valid example")
    totals = _require_mapping(mechanism.get("int4_runtime_counter_totals"), f"{label} INT4 counters")
    for name in (
        "attention_fallbacks",
        "denoiser_persistent_writes",
        "committed_group_rewrites",
        "invalid_nibble_codes",
        "whole_cache_f16_materializations",
        "whole_cache_f16_bytes",
        "f16_shadow_allocated_bytes",
    ):
        if int(totals.get(name, -1)) != 0:
            raise ExperimentWorkerError(f"{label} recorded prohibited {name}")
    for name in (
        "packed_attention_calls",
        "packed_payload_logical_bytes",
        "scale_bank_logical_bytes",
    ):
        if int(totals.get(name, 0)) <= 0:
            raise ExperimentWorkerError(f"{label} did not record {name}")
    recomputed: Counter[str] = Counter()
    for record in records.values():
        runtime = record.get("int4_runtime")
        if not isinstance(runtime, Mapping):
            raise ExperimentWorkerError(f"{label} checkpoint has no INT4 counters")
        if record.get("int4_contract_violation"):
            continue
        if runtime.get("request_valid") is not True:
            raise ExperimentWorkerError(f"{label} checkpoint does not prove request validity")
        for name, value in runtime.items():
            if name != "request_valid":
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ExperimentWorkerError(f"{label} checkpoint has invalid counter {name}")
                recomputed[name] += value
    if dict(sorted(recomputed.items())) != dict(totals):
        raise ExperimentWorkerError(f"{label} mechanism totals do not match request telemetry")


def _validate_humaneval_result(
    artifact_root: Path,
    config: H100INT4Config,
    result: Mapping[str, Any],
    *,
    expected_examples: int,
) -> dict[int, dict[str, Any]]:
    mode = str(result.get("mode"))
    label = f"quality humaneval {mode}"
    _validate_eager_runtime(result, label=label)
    if int(result.get("examples", -1)) != expected_examples:
        raise ExperimentWorkerError(f"{label} has an incomplete HumanEval result")
    per_example_path = _artifact_file(
        artifact_root,
        result.get("per_example_path"),
        f"{label} per-example JSONL",
    )
    if result.get("per_example_sha256") != sha256_file(per_example_path):
        raise ExperimentWorkerError(f"{label} per-example JSONL checksum is invalid")
    checkpoint_path = _artifact_file(
        artifact_root,
        result.get("quality_checkpoint_manifest_path"),
        f"{label} checkpoint manifest",
    )
    if result.get("quality_checkpoint_manifest_sha256") != sha256_file(checkpoint_path):
        raise ExperimentWorkerError(f"{label} checkpoint manifest checksum is invalid")
    checkpoint = _read_json_object(checkpoint_path, f"{label} checkpoint manifest")
    all_rows, humaneval = _humaneval_rows(config)
    rows = _quality_selected_rows(all_rows, expected_examples)
    expected_identity = _quality_humaneval_identity(
        config,
        mode,
        {"runtime": result.get("release_identity")},
        humaneval,
        examples=expected_examples,
    )
    expected_checkpoint = {
        "schema_version": QUALITY_CHECKPOINT_SCHEMA_VERSION,
        "identity": expected_identity,
        "identity_sha256": _canonical_sha256(expected_identity),
        "expected_examples": expected_examples,
    }
    if checkpoint != expected_checkpoint:
        raise ExperimentWorkerError(
            f"{label} checkpoint manifest does not match the immutable quality contract"
        )
    mechanism_path = _artifact_file(
        artifact_root,
        result.get("quality_mechanism_summary_path"),
        f"{label} mechanism summary",
    )
    if result.get("quality_mechanism_summary_sha256") != sha256_file(mechanism_path):
        raise ExperimentWorkerError(f"{label} mechanism summary checksum is invalid")
    mechanism = _read_json_object(mechanism_path, f"{label} mechanism summary")
    if (
        mechanism.get("schema_version") != QUALITY_CHECKPOINT_SCHEMA_VERSION
        or mechanism.get("stage") != "quality"
        or mechanism.get("mode") != mode
        or mechanism.get("requests") != expected_examples
    ):
        raise ExperimentWorkerError(f"{label} mechanism summary is incomplete")
    if (
        mechanism.get("checkpoint_manifest_path") != str(checkpoint_path)
        or mechanism.get("checkpoint_manifest_sha256") != sha256_file(checkpoint_path)
    ):
        raise ExperimentWorkerError(f"{label} mechanism summary does not bind its checkpoint manifest")
    records = _quality_records(per_example_path, mode=mode, expected_examples=expected_examples)
    identity_sha256 = expected_checkpoint["identity_sha256"]
    validated_records: dict[int, dict[str, Any]] = {}
    request_ids: set[str] = set()
    process_id = result.get("process_id", "")
    for row in rows:
        index = int(row["index"])
        validated_records[index] = _validate_humaneval_record(
            records[index],
            row,
            mode=mode,
            config=config,
            identity_sha256=identity_sha256,
            artifact_root=artifact_root,
        )
        if process_id:
            per_index_path = _artifact_file(
                artifact_root,
                f"processes/{process_id}/per_example/{index:04d}.json",
                f"{label} per-index checkpoint {index}",
            )
            if _read_json_object(per_index_path, f"{label} per-index checkpoint {index}") != validated_records[index]:
                raise ExperimentWorkerError(f"{label} ordered JSONL differs from atomic checkpoint {index}")
        request_id = str(validated_records[index]["telemetry_request_id"])
        if request_id in request_ids:
            raise ExperimentWorkerError(f"{label} reuses telemetry request ID {request_id}")
        request_ids.add(request_id)
    _validate_quality_mechanism(
        mechanism,
        validated_records,
        mode=mode,
        expected_examples=expected_examples,
        label=label,
    )
    return validated_records


def _csv_content(rows: list[dict[str, Any]], fields: list[str]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    atomic_write_text(path, _csv_content(rows, fields))


def _read_csv_text(path: Path) -> str:
    """Read a CSV back exactly as written, without newline translation.

    ``csv.DictWriter`` terminates rows with CRLF, and ``Path.read_text`` opens
    in universal-newline mode, which silently rewrites CRLF to LF. Comparing
    the two therefore always differed, which is how the aggregate stage
    rejected a profile report byte-identical to its own telemetry. A ``newline``
    argument only reached ``Path.read_text`` in Python 3.13, so decode the
    bytes instead.
    """
    return path.read_bytes().decode("utf-8")


def _manifest_context(
    artifact_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    manifest = _read_json_object(artifact_root / "run_manifest.json", "run manifest")
    if manifest.get("schema_version") != RESULT_ENVELOPE_SCHEMA_VERSION:
        raise ExperimentWorkerError("aggregate requires a schema-v2 run manifest")
    if manifest.get("experiment") != "h100_fp8_int4":
        raise ExperimentWorkerError("aggregate requires the H100 FP8 INT4 experiment manifest")
    for field in (
        "release_identity",
        "config_sha256",
        "config_snapshot",
        "config_snapshot_sha256",
        "process_plan_sha256",
        "process_plan",
        "run_kind",
    ):
        if field not in manifest:
            raise ExperimentWorkerError(f"run manifest is missing {field}")
    if not isinstance(manifest["release_identity"], Mapping):
        raise ExperimentWorkerError("run manifest.release_identity must be an object")
    plan = manifest["process_plan"]
    if not isinstance(plan, list) or not plan:
        raise ExperimentWorkerError("run manifest.process_plan must be a non-empty list")
    if _canonical_sha256(plan) != manifest["process_plan_sha256"]:
        raise ExperimentWorkerError("run manifest process_plan_sha256 does not match its process plan")
    config_snapshot = _artifact_file(
        artifact_root,
        manifest["config_snapshot"],
        "run manifest config snapshot",
    )
    if (
        config_snapshot.name != "h100_fp8_int4.config.yaml"
        or manifest["config_snapshot_sha256"] != manifest["config_sha256"]
        or sha256_file(config_snapshot) != manifest["config_sha256"]
    ):
        raise ExperimentWorkerError("run manifest config snapshot is invalid or changed")
    normalized_plan: list[dict[str, Any]] = []
    process_ids: set[str] = set()
    for raw_spec in plan:
        if not isinstance(raw_spec, Mapping):
            raise ExperimentWorkerError("run manifest contains a non-object process specification")
        spec = dict(raw_spec)
        expected_spec_fields = {
            "process_id",
            "stage",
            "mode",
            "capacity",
            "profile_cuda",
            "depends_on",
            "run_kind",
        }
        process_id = spec.get("process_id")
        stage = spec.get("stage")
        if not isinstance(process_id, str) or not process_id or not isinstance(stage, str) or not stage:
            raise ExperimentWorkerError("run manifest process specification is missing process_id or stage")
        if stage == "quality":
            if "benchmark" not in spec:
                raise ExperimentWorkerError("run manifest quality process specification is missing benchmark")
            expected_spec_fields.add("benchmark")
        elif "benchmark" in spec:
            raise ExperimentWorkerError("run manifest process specification includes unexpected benchmark")
        if set(spec) != expected_spec_fields:
            raise ExperimentWorkerError("run manifest process specification is not complete")
        if "benchmark" in spec and (not isinstance(spec["benchmark"], str) or not spec["benchmark"]):
            raise ExperimentWorkerError("run manifest process specification has invalid benchmark")
        if spec.get("run_kind") != manifest.get("run_kind"):
            raise ExperimentWorkerError("run manifest mixes process specifications of another run kind")
        if process_id in process_ids:
            raise ExperimentWorkerError("run manifest has duplicate process IDs")
        process_ids.add(process_id)
        dependencies = spec.get("depends_on")
        if not isinstance(dependencies, list) or not all(
            isinstance(process_id, str) and process_id for process_id in dependencies
        ):
            raise ExperimentWorkerError("run manifest process specification has invalid dependencies")
        normalized_plan.append(spec)
    aggregate_specs = [spec for spec in normalized_plan if spec["stage"] == "aggregate"]
    if len(aggregate_specs) != 1 or normalized_plan[-1] != aggregate_specs[0]:
        raise ExperimentWorkerError("run manifest must end with exactly one aggregate process")
    state = _read_json_object(artifact_root / "state.json", "experiment state")
    if state.get("schema_version") != RESULT_ENVELOPE_SCHEMA_VERSION:
        raise ExperimentWorkerError("aggregate requires schema-v2 experiment state")
    for field in ("experiment", "release_identity", "config_sha256", "process_plan_sha256"):
        if state.get(field) != manifest.get(field):
            raise ExperimentWorkerError(f"experiment state {field} does not match the manifest")
    if not isinstance(state.get("processes"), Mapping):
        raise ExperimentWorkerError("experiment state.processes must be an object")
    if set(state["processes"]) != process_ids:
        raise ExperimentWorkerError("experiment state process IDs do not match the manifest")
    specs_by_id = {str(spec["process_id"]): spec for spec in normalized_plan}
    for process_id, spec in specs_by_id.items():
        record = state["processes"].get(process_id)
        if not isinstance(record, Mapping):
            raise ExperimentWorkerError(f"experiment state record is invalid: {process_id}")
        for field, expected in spec.items():
            if record.get(field) != expected:
                raise ExperimentWorkerError(
                    f"experiment state {process_id}.{field} does not match the process plan"
                )
        status = record.get("status")
        if status not in {"pending", "running", "failed", "complete"}:
            raise ExperimentWorkerError(f"experiment state has invalid status for {process_id}")
    return manifest, state, normalized_plan


def _completed_results(
    artifact_root: Path,
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], dict[str, Any], Path]]]:
    """Load only complete, immutable schema-v2 results in canonical plan order."""
    manifest, state, plan = _manifest_context(artifact_root)
    expected_specs = [spec for spec in plan if spec["stage"] != "aggregate"]
    expected_ids = {str(spec["process_id"]) for spec in expected_specs}
    actual_paths = {
        path.parent.name: path
        for path in (artifact_root / "processes").glob("*/result.json")
    }
    if set(actual_paths) != expected_ids:
        missing = sorted(expected_ids - set(actual_paths))
        extra = sorted(set(actual_paths) - expected_ids)
        raise ExperimentWorkerError(
            f"aggregate result set is incomplete or unexpected; missing={missing}, extra={extra}"
        )
    completed: list[tuple[dict[str, Any], dict[str, Any], Path]] = []
    for spec in expected_specs:
        process_id = str(spec["process_id"])
        state_record = state["processes"].get(process_id)
        if not isinstance(state_record, Mapping) or state_record.get("status") != "complete":
            raise ExperimentWorkerError(f"{process_id} is not marked complete in schema-v2 state")
        if state_record.get("returncode") != 0:
            raise ExperimentWorkerError(f"{process_id} does not record a successful worker return code")
        result_path = _artifact_file(
            artifact_root,
            state_record.get("result"),
            f"state result for {process_id}",
        )
        if result_path != actual_paths[process_id].resolve():
            raise ExperimentWorkerError(f"state result path for {process_id} does not match its process root")
        result_sha256 = state_record.get("result_sha256")
        if not isinstance(result_sha256, str) or result_sha256 != sha256_file(result_path):
            raise ExperimentWorkerError(f"state result hash for {process_id} is missing or invalid")
        payload = _read_json_object(result_path, f"result for {process_id}")
        if payload.get("schema_version") != RESULT_ENVELOPE_SCHEMA_VERSION:
            raise ExperimentWorkerError(f"{process_id} did not receive a schema-v2 result envelope")
        expected_fields = {
            "process_id": process_id,
            "stage": spec["stage"],
            "mode": spec["mode"],
            "capacity": spec["capacity"],
            "profile_cuda": bool(spec["profile_cuda"]),
            "process_spec": spec,
            "release_identity": manifest["release_identity"],
            "config_sha256": manifest["config_sha256"],
            "process_plan_sha256": manifest["process_plan_sha256"],
        }
        mismatch = {
            field: {"expected": value, "actual": payload.get(field)}
            for field, value in expected_fields.items()
            if payload.get(field) != value
        }
        if mismatch:
            raise ExperimentWorkerError(f"result envelope for {process_id} is inconsistent: {mismatch}")
        completed.append((spec, payload, result_path))
    return manifest, completed


def _stage_results(
    completed: list[tuple[dict[str, Any], dict[str, Any], Path]],
    stage: str,
) -> list[tuple[dict[str, Any], dict[str, Any], Path]]:
    return [entry for entry in completed if entry[0]["stage"] == stage]


def _require_mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ExperimentWorkerError(f"{label} must be an object")
    return value


def _require_nonnegative_number(value: object, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ExperimentWorkerError(f"{label} must be a finite number") from error
    if not math.isfinite(number) or number < 0:
        raise ExperimentWorkerError(f"{label} must be a non-negative finite number")
    return number


def _require_positive_number(value: object, label: str) -> float:
    number = _require_nonnegative_number(value, label)
    if number <= 0:
        raise ExperimentWorkerError(f"{label} must be a positive finite number")
    return number


def _validate_profile_result(
    artifact_root: Path,
    spec: Mapping[str, Any],
    result: Mapping[str, Any],
    config: H100INT4Config,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if result.get("profile_cuda") is not True:
        raise ExperimentWorkerError(f"{spec['process_id']} did not enable CUDA profiling")
    generation = _require_mapping(result.get("generation"), f"{spec['process_id']}.generation")
    telemetry = _require_mapping(generation.get("telemetry"), f"{spec['process_id']}.telemetry")
    if telemetry.get("profile_cuda") is not True:
        raise ExperimentWorkerError(f"{spec['process_id']} did not record CUDA Event telemetry")
    for field in (
        "prefill_cuda_seconds",
        "denoise_cuda_seconds",
        "causal_append_cuda_seconds",
    ):
        _require_positive_number(telemetry.get(field), f"{spec['process_id']}.{field}")
    telemetry_path = _artifact_file(
        artifact_root,
        result.get("telemetry_path"),
        f"{spec['process_id']} telemetry path",
    )
    _validate_main_generation_result(
        result,
        label=str(spec["process_id"]),
        config=config,
    )
    try:
        return build_profile_tables(
            process_id=str(spec["process_id"]),
            mode=str(result["mode"]),
            telemetry_path=telemetry_path,
            telemetry=telemetry,
        )
    except ProfileReportError as error:
        raise ExperimentWorkerError(
            f"{spec['process_id']} has invalid schema-2 profile telemetry: {error}"
        ) from error


def _assemble_profile_tables(
    config: H100INT4Config,
    artifact_root: Path,
    profiles: list[tuple[dict[str, Any], dict[str, Any], Path]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if len(profiles) != len(config.formal_comparison_modes) or {
        entry[1].get("mode") for entry in profiles
    } != set(config.formal_comparison_modes):
        raise ExperimentWorkerError("profile report requires exactly two CUDA Event results")
    tables = [
        _validate_profile_result(artifact_root, spec, result, config)
        for spec, result, _ in profiles
    ]
    profile_rows = [table[0] for table in tables]
    step_rows = [row for table in tables for row in table[1]]
    component_rows = [row for table in tables for row in table[2]]
    mode_order = {mode: index for index, mode in enumerate(config.formal_comparison_modes)}
    profile_rows.sort(key=lambda row: mode_order[str(row["mode"])])
    step_rows.sort(key=lambda row: (mode_order[str(row["mode"])], int(row["step_index"])))
    component_rows.sort(
        key=lambda row: (
            mode_order[str(row["mode"])],
            int(row["step_index"]),
            str(row["component"]),
        )
    )
    for mode in config.formal_comparison_modes:
        denoise_prefixes = {
            int(row["prefix_tokens_before"])
            for row in step_rows
            if row["mode"] == mode and row["phase"] == "denoise"
        }
        required_prefixes = {config.input_tokens, config.input_tokens + config.canvas_length}
        if not required_prefixes.issubset(denoise_prefixes):
            raise ExperimentWorkerError(
                f"{mode} profile is missing guaranteed denoise prefix buckets: "
                f"{sorted(required_prefixes - denoise_prefixes)}"
            )
    return profile_rows, step_rows, component_rows


def _write_profile_report(
    config: H100INT4Config,
    artifact_root: Path,
    profiles: list[tuple[dict[str, Any], dict[str, Any], Path]],
) -> dict[str, Any]:
    profile_rows, step_rows, component_rows = _assemble_profile_tables(
        config, artifact_root, profiles
    )
    profile_csv = artifact_root / "results" / "profile.csv"
    _write_csv(profile_csv, profile_rows, list(profile_rows[0]))
    profile_steps_csv = artifact_root / "results" / "profile_steps.csv"
    _write_csv(profile_steps_csv, step_rows, list(step_rows[0]))
    profile_components_csv = artifact_root / "results" / "profile_components.csv"
    _write_csv(profile_components_csv, component_rows, list(component_rows[0]))
    summary_rows = summarize_profile_components(component_rows)
    profile_summary_csv = artifact_root / "results" / "profile_summary.csv"
    _write_csv(profile_summary_csv, summary_rows, list(summary_rows[0]))
    plots = write_profile_plots(
        output_dir=artifact_root / "results" / "plots",
        step_rows=step_rows,
        component_rows=component_rows,
    )
    return {
        "schema_version": 1,
        "stage": "profile-report",
        "profile_rows": len(profile_rows),
        "profile_step_rows": len(step_rows),
        "profile_component_rows": len(component_rows),
        "profile_csv": str(profile_csv),
        "profile_csv_sha256": sha256_file(profile_csv),
        "profile_steps_csv": str(profile_steps_csv),
        "profile_steps_csv_sha256": sha256_file(profile_steps_csv),
        "profile_components_csv": str(profile_components_csv),
        "profile_components_csv_sha256": sha256_file(profile_components_csv),
        "profile_summary_csv": str(profile_summary_csv),
        "profile_summary_csv_sha256": sha256_file(profile_summary_csv),
        "profile_denoise_by_prefix_plot": str(plots["denoise_by_prefix"]),
        "profile_denoise_by_prefix_plot_sha256": sha256_file(plots["denoise_by_prefix"]),
        "profile_causal_append_plot": str(plots["causal_append"]),
        "profile_causal_append_plot_sha256": sha256_file(plots["causal_append"]),
        "profile_end_to_end_plot": str(plots["end_to_end"]),
        "profile_end_to_end_plot_sha256": sha256_file(plots["end_to_end"]),
    }


_PROFILE_ARTIFACT_FIELDS = (
    "profile_csv",
    "profile_steps_csv",
    "profile_components_csv",
    "profile_summary_csv",
    "profile_denoise_by_prefix_plot",
    "profile_causal_append_plot",
    "profile_end_to_end_plot",
)


def _validate_profile_report_result(
    artifact_root: Path,
    result: Mapping[str, Any],
) -> dict[str, Path]:
    if result.get("stage") != "profile-report":
        raise ExperimentWorkerError("profile report result has an invalid stage")
    paths: dict[str, Path] = {}
    for field in _PROFILE_ARTIFACT_FIELDS:
        path = _artifact_file(artifact_root, result.get(field), field)
        if result.get(f"{field}_sha256") != sha256_file(path):
            raise ExperimentWorkerError(f"profile report has an invalid checksum for {field}")
        paths[field] = path
    return paths


def _completed_profile_results(
    artifact_root: Path,
) -> list[tuple[dict[str, Any], dict[str, Any], Path]]:
    manifest, state, plan = _manifest_context(artifact_root)
    profiles = [spec for spec in plan if spec["stage"] == "profile"]
    completed = []
    for spec in profiles:
        process_id = str(spec["process_id"])
        state_record = state["processes"].get(process_id)
        if (
            not isinstance(state_record, Mapping)
            or state_record.get("status") != "complete"
            or state_record.get("returncode") != 0
        ):
            raise ExperimentWorkerError(f"{process_id} is not a completed profile")
        result_path = _artifact_file(
            artifact_root, state_record.get("result"), f"profile result {process_id}"
        )
        if state_record.get("result_sha256") != sha256_file(result_path):
            raise ExperimentWorkerError(f"{process_id} profile result checksum is invalid")
        result = _read_json_object(result_path, f"profile result {process_id}")
        expected = {
            "schema_version": RESULT_ENVELOPE_SCHEMA_VERSION,
            "process_id": process_id,
            "stage": "profile",
            "mode": spec["mode"],
            "capacity": None,
            "profile_cuda": True,
            "process_spec": spec,
            "release_identity": manifest["release_identity"],
            "config_sha256": manifest["config_sha256"],
            "process_plan_sha256": manifest["process_plan_sha256"],
        }
        for field, value in expected.items():
            if result.get(field) != value:
                raise ExperimentWorkerError(f"{process_id} profile envelope is inconsistent")
        completed.append((spec, result, result_path))
    return completed


def _run_profile_report(config: H100INT4Config, artifact_root: Path) -> dict[str, Any]:
    return _write_profile_report(config, artifact_root, _completed_profile_results(artifact_root))


def _quality_records(
    path: Path,
    *,
    mode: str,
    expected_examples: int,
) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line:
            raise ExperimentWorkerError(f"quality JSONL contains a blank line at {line_number}")
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ExperimentWorkerError(
                f"quality JSONL contains invalid JSON at line {line_number}"
            ) from error
        if not isinstance(record, dict) or not isinstance(record.get("index"), int):
            raise ExperimentWorkerError(f"quality JSONL has an invalid record at line {line_number}")
        index = int(record["index"])
        if index in records or record.get("mode") != mode:
            raise ExperimentWorkerError(f"quality JSONL has duplicate or mismatched record {index}")
        if record.get("termination_kind") not in _TERMINATION_KINDS:
            raise ExperimentWorkerError(f"quality JSONL has an invalid termination kind at index {index}")
        records[index] = record
    expected_indices = set(range(expected_examples))
    if set(records) != expected_indices:
        raise ExperimentWorkerError("quality JSONL does not have exactly the canonical GSM8K indices")
    return records


def _validate_quality_result(
    artifact_root: Path,
    config: H100INT4Config,
    result: Mapping[str, Any],
    *,
    expected_examples: int,
) -> dict[int, dict[str, Any]]:
    mode = str(result.get("mode"))
    label = f"quality {mode}"
    _validate_eager_runtime(result, label=label)
    if int(result.get("examples", -1)) != expected_examples:
        raise ExperimentWorkerError(f"{label} has an incomplete GSM8K result")
    per_example_path = _artifact_file(
        artifact_root,
        result.get("per_example_path"),
        f"{label} per-example JSONL",
    )
    if result.get("per_example_sha256") != sha256_file(per_example_path):
        raise ExperimentWorkerError(f"{label} per-example JSONL checksum is invalid")
    checkpoint_path = _artifact_file(
        artifact_root,
        result.get("quality_checkpoint_manifest_path"),
        f"{label} checkpoint manifest",
    )
    if result.get("quality_checkpoint_manifest_sha256") != sha256_file(checkpoint_path):
        raise ExperimentWorkerError(f"{label} checkpoint manifest checksum is invalid")
    checkpoint = _read_json_object(checkpoint_path, f"{label} checkpoint manifest")
    all_rows, gsm8k = _gsm8k_rows(config)
    rows = _quality_selected_rows(all_rows, expected_examples)
    # The envelope's release identity is the one the orchestrator sealed.
    expected_identity = _quality_identity(
        config, mode, {"runtime": result.get("release_identity")}, gsm8k, examples=expected_examples
    )
    expected_checkpoint = {
        "schema_version": QUALITY_CHECKPOINT_SCHEMA_VERSION,
        "identity": expected_identity,
        "identity_sha256": _canonical_sha256(expected_identity),
        "expected_examples": expected_examples,
    }
    if checkpoint != expected_checkpoint:
        raise ExperimentWorkerError(
            f"{label} checkpoint manifest does not match the immutable quality contract"
        )
    mechanism_path = _artifact_file(
        artifact_root,
        result.get("quality_mechanism_summary_path"),
        f"{label} mechanism summary",
    )
    if result.get("quality_mechanism_summary_sha256") != sha256_file(mechanism_path):
        raise ExperimentWorkerError(f"{label} mechanism summary checksum is invalid")
    mechanism = _read_json_object(mechanism_path, f"{label} mechanism summary")
    if (
        mechanism.get("schema_version") != QUALITY_CHECKPOINT_SCHEMA_VERSION
        or mechanism.get("stage") != "quality"
        or mechanism.get("mode") != mode
        or mechanism.get("requests") != expected_examples
    ):
        raise ExperimentWorkerError(f"{label} mechanism summary is incomplete")
    if (
        mechanism.get("checkpoint_manifest_path") != str(checkpoint_path)
        or mechanism.get("checkpoint_manifest_sha256") != sha256_file(checkpoint_path)
    ):
        raise ExperimentWorkerError(
            f"{label} mechanism summary does not bind its checkpoint manifest"
        )
    records = _quality_records(per_example_path, mode=mode, expected_examples=expected_examples)
    identity_sha256 = expected_checkpoint["identity_sha256"]
    validated_records: dict[int, dict[str, Any]] = {}
    request_ids: set[str] = set()
    for row in rows:
        index = int(row["index"])
        validated_records[index] = _validate_quality_record(
            records[index],
            row,
            mode=mode,
            config=config,
            identity_sha256=identity_sha256,
            artifact_root=artifact_root,
        )
        per_index_path = _artifact_file(
            artifact_root,
            f"processes/{result['process_id']}/per_example/{index:04d}.json",
            f"{label} per-index checkpoint {index}",
        )
        if _read_json_object(per_index_path, f"{label} per-index checkpoint {index}") != validated_records[index]:
            raise ExperimentWorkerError(
                f"{label} ordered JSONL differs from atomic checkpoint {index}"
            )
        request_id = str(validated_records[index]["telemetry_request_id"])
        if request_id in request_ids:
            raise ExperimentWorkerError(f"{label} reuses telemetry request ID {request_id}")
        request_ids.add(request_id)
    expected_telemetry_files: dict[str, str] = {}
    for index, record in validated_records.items():
        telemetry_path = _artifact_file(
            artifact_root,
            record.get("telemetry_path"),
            f"{label} checkpoint {index} telemetry",
        )
        expected_telemetry_files[str(telemetry_path)] = sha256_file(telemetry_path)
    telemetry_files = mechanism.get("telemetry_files")
    expected_telemetry_payload = [
        {"path": path, "sha256": digest}
        for path, digest in sorted(expected_telemetry_files.items())
    ]
    if telemetry_files != expected_telemetry_payload:
        raise ExperimentWorkerError(f"{label} telemetry files do not match its checkpoints")
    if result.get("telemetry_files") != expected_telemetry_payload:
        raise ExperimentWorkerError(
            f"{label} result telemetry files do not match its checkpoints"
        )
    if dict(sorted(Counter(record["termination_kind"] for record in records.values()).items())) != mechanism.get(
        "termination_kinds"
    ):
        raise ExperimentWorkerError(f"{label} termination summary does not match its records")
    correct = sum(bool(record["exact_match"]) for record in validated_records.values())
    if result.get("correct") != correct or result.get("exact_match") != correct / expected_examples:
        raise ExperimentWorkerError(f"{label} accuracy does not match its checkpoint records")
    if result.get("termination_kinds") != mechanism.get("termination_kinds"):
        raise ExperimentWorkerError(f"{label} result termination summary is inconsistent")
    _validate_quality_mechanism(
        mechanism,
        validated_records,
        mode=mode,
        expected_examples=expected_examples,
        label=label,
    )
    return validated_records


def _termination_classes(
    records_by_mode: Mapping[str, list[Mapping[str, Any]]],
    *,
    label: str,
) -> tuple[dict[str, list[str]], bool]:
    """Return each mode's observed termination kinds and whether they diverged.

    Divergence is a measurement, not a breach.  INT4 quantization changes the
    logits, so once EOS becomes eligible at ``min_output_tokens`` the two modes
    may legitimately stop at different points; that is part of what the
    experiment measures.  The sampling *contract* — ``min_tokens``,
    ``max_tokens``, ``ignore_eos``, ``stop_token_ids`` — is enforced per result
    by ``_validate_main_generation_result`` and remains fatal.  Aborting here
    used to discard a complete run at the final stage over an expected result.
    """
    classes = {
        mode: sorted({str(record.get("termination_kind")) for record in records})
        for mode, records in records_by_mode.items()
    }
    baseline = classes.get(CACHE_MODE_BF16)
    candidate = classes.get(CACHE_MODE_DIRECT)
    if not baseline or not candidate:
        raise ExperimentWorkerError(
            f"{label} is missing termination evidence for a required mode: {classes}"
        )
    diverged = baseline != candidate
    if diverged:
        print(
            f"[worker] {label} termination kinds differ between KV_BF16 and "
            f"INT4_CANVAS256: {classes}; recorded as a result",
            flush=True,
        )
    return classes, diverged


def _validate_eager_runtime(result: Mapping[str, Any], *, label: str) -> Mapping[str, Any]:
    runtime = _require_mapping(result.get("runtime"), f"{label}.runtime")
    if runtime.get("enforce_eager") is not True or runtime.get("cuda_graph_replay") is not False:
        raise ExperimentWorkerError(f"{label} does not record the required eager graph policy")
    return runtime


def _validate_generation_runtime(result: Mapping[str, Any], *, label: str) -> Mapping[str, Any]:
    _validate_eager_runtime(result, label=label)
    return _require_mapping(result.get("generation"), f"{label}.generation")


def _validate_main_generation_result(
    result: Mapping[str, Any],
    *,
    label: str,
    config: H100INT4Config,
) -> Mapping[str, Any]:
    generation = _validate_generation_runtime(result, label=label)
    runtime = _require_mapping(result.get("runtime"), f"{label}.runtime")
    sampling = _require_mapping(runtime.get("sampling"), f"{label}.runtime.sampling")
    expected_sampling = {
        "min_tokens": config.min_output_tokens,
        "max_tokens": config.max_output_tokens,
        "ignore_eos": False,
        "stop_token_ids": list(config.eos_token_ids),
    }
    if dict(sampling) != expected_sampling:
        raise ExperimentWorkerError(
            f"{label} does not record the main PG-19 sampling contract"
        )
    finalized = generation.get("finalized_output_tokens")
    if isinstance(finalized, bool) or not isinstance(finalized, int):
        raise ExperimentWorkerError(f"{label} has an invalid finalized output count")
    if not config.min_output_tokens <= finalized <= config.max_output_tokens:
        raise ExperimentWorkerError(
            f"{label} finalized {finalized} tokens outside "
            f"[{config.min_output_tokens}, {config.max_output_tokens}]"
        )
    return generation


def _validate_memory_results(
    config: H100INT4Config,
    entries: list[tuple[dict[str, Any], dict[str, Any], Path]],
) -> list[dict[str, Any]]:
    expected_pairs = {
        (capacity, mode)
        for capacity in config.memory_token_capacities
        for mode in config.formal_comparison_modes
    }
    actual_pairs = {(entry[1].get("token_capacity"), entry[1].get("mode")) for entry in entries}
    if len(entries) != len(expected_pairs) or actual_pairs != expected_pairs:
        raise ExperimentWorkerError("memory results do not contain exactly the eight planned capacities")
    rows: list[dict[str, Any]] = []
    for _, result, _ in entries:
        if result.get("measurement_scope") != "cache_capacity_only":
            raise ExperimentWorkerError("memory result has an invalid measurement scope")
        included = _require_mapping(result.get("included"), "memory result.included")
        mode = str(result.get("mode"))
        capacity = int(result.get("token_capacity", -1))
        expected = (
            dense_cache_capacity_bytes(capacity, block_size=config.block_size)
            if mode == CACHE_MODE_BF16
            else cache_capacity_bytes(capacity, block_size=config.block_size)
        )
        if dict(included) != expected:
            raise ExperimentWorkerError("memory result included bytes differ from the logical contract")
        total_bytes = int(included.get("total_bytes", -1))
        if total_bytes <= 0:
            raise ExperimentWorkerError("memory result has an invalid logical total")
        if result.get("mode") == CACHE_MODE_DIRECT:
            metadata = _require_mapping(result.get("metadata_tensor_bytes"), "INT4 metadata tensors")
            if int(metadata.get("dgkv_committed_tokens", -1)) != 4:
                raise ExperimentWorkerError(
                    "INT4 memory result does not include dgkv_committed_tokens in its contract"
                )
            if sum(int(value) for value in metadata.values()) != int(included.get("metadata_bytes", -1)):
                raise ExperimentWorkerError("INT4 metadata tensor accounting does not match metadata_bytes")
        rows.append(
            {
                "token_capacity": int(result["token_capacity"]),
                "mode": mode,
                "total_bytes": total_bytes,
                "tensor_contract_bytes": int(result["tensor_contract_bytes"]),
                "cuda_memory_allocated_delta_bytes": int(result["cuda_memory_allocated_delta_bytes"]),
                "cuda_allocator_overhead_bytes": _memory_allocator_overhead(result),
            }
        )
    mode_order = {mode: index for index, mode in enumerate(config.formal_comparison_modes)}
    rows.sort(key=lambda row: (int(row["token_capacity"]), mode_order[str(row["mode"])]))
    return rows


def _paired_binary_statistics(
    baseline: list[bool],
    candidate: list[bool],
    *,
    seed: int,
    resamples: int = 10_000,
) -> dict[str, Any]:
    """Exact McNemar test and a paired bootstrap CI for an accuracy difference."""
    if len(baseline) != len(candidate) or not baseline:
        raise ExperimentWorkerError("paired quality statistics need two equal, non-empty outcome lists")
    examples = len(baseline)
    baseline_only = sum(1 for left, right in zip(baseline, candidate, strict=True) if left and not right)
    candidate_only = sum(1 for left, right in zip(baseline, candidate, strict=True) if right and not left)
    discordant = baseline_only + candidate_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(discordant, k) for k in range(min(baseline_only, candidate_only) + 1))
        p_value = min(1.0, 2 * tail / 2**discordant)
    deltas = [int(right) - int(left) for left, right in zip(baseline, candidate, strict=True)]
    generator = random.Random(seed)
    samples = sorted(
        sum(deltas[generator.randrange(examples)] for _ in range(examples)) / examples
        for _ in range(resamples)
    )
    return {
        "examples": examples,
        "baseline_correct": sum(baseline),
        "candidate_correct": sum(candidate),
        "baseline_only_correct": baseline_only,
        "candidate_only_correct": candidate_only,
        "accuracy_difference": sum(deltas) / examples,
        "mcnemar_exact_two_sided_p_value": p_value,
        "bootstrap_ci95_accuracy_difference": [
            samples[int(0.025 * resamples)],
            samples[int(0.975 * resamples) - 1],
        ],
        "bootstrap_resamples": resamples,
        "bootstrap_seed": seed,
    }


def _aggregate(
    config: H100INT4Config,
    artifact_root: Path,
    *,
    input_seal: Mapping[str, Any],
) -> dict[str, Any]:
    manifest, completed = _completed_results(artifact_root)
    run_kind = str(manifest.get("run_kind", RUN_KIND_FORMAL))
    data = _stage_results(completed, "data")
    preflight = _stage_results(completed, "preflight")
    baseline = _stage_results(completed, "baseline")
    kernels = _stage_results(completed, "kernels")
    numerical = _stage_results(completed, "numerical")
    memory = _stage_results(completed, "memory")
    warmups = _stage_results(completed, "warmup")
    throughput = _stage_results(completed, "throughput")
    profiles = _stage_results(completed, "profile")
    profile_reports = _stage_results(completed, "profile-report")
    quality_entries = _stage_results(completed, "quality")
    if len(data) != 1 or len(preflight) != 1 or len(kernels) != 1:
        raise ExperimentWorkerError("aggregate requires exactly one data, preflight, and kernel result")
    if len(baseline) != 1 or baseline[0][1].get("mode") != CACHE_MODE_BF16:
        raise ExperimentWorkerError("aggregate requires exactly one KV_BF16 baseline generation")
    baseline_generation = _validate_main_generation_result(
        baseline[0][1],
        label=str(baseline[0][0]["process_id"]),
        config=config,
    )
    if len(warmups) != len(config.formal_comparison_modes) or {
        entry[1].get("mode") for entry in warmups
    } != set(config.formal_comparison_modes):
        raise ExperimentWorkerError("aggregate requires exactly one excluded warmup per formal mode")
    for spec, result, _ in warmups:
        _validate_main_generation_result(
            result,
            label=str(spec["process_id"]),
            config=config,
        )
    kernel_result = kernels[0][1]
    if kernel_result.get("all_cases_passed") is not True:
        raise ExperimentWorkerError("aggregate requires a passing H100 kernel result")
    numerical_error_rows = list(kernel_result.get("cases", []))
    if not numerical_error_rows or not all(isinstance(row, dict) for row in numerical_error_rows):
        raise ExperimentWorkerError("H100 kernel result contains no valid numerical cases")
    mechanism_cases = kernel_result.get("mechanism_cases")
    required_mechanism_cases = {
        "eos_intra_canvas",
        "sequential_slot_reuse",
        "direct_no_f16_shadow_or_fallback",
        "invalid_nibble_fault",
        "committed_group_rewrite_fault",
        "noncausal_persistent_write_fault",
        "prefix_length_prelaunch_fault",
        "rebuilt_prefix_boundaries",
        "rebuilt_workspace_rewritten_every_call",
        "fa4_zero_length_chunk",
        "rebuilt_prefix_placement_fault",
        "rebuilt_prefix_after_eos_step",
        "rebuilt_prefix_invalid_code_reaches_output",
        "rebuilt_prefix_too_few_chunks_fault",
    }
    if not isinstance(mechanism_cases, list) or {
        case.get("case") for case in mechanism_cases if isinstance(case, Mapping)
    } != required_mechanism_cases or not all(
        isinstance(case, Mapping) and case.get("passed") is True for case in mechanism_cases
    ):
        raise ExperimentWorkerError("H100 kernel result is missing required direct-mechanism evidence")
    numerical_error_csv = artifact_root / "results" / "numerical_error.csv"
    _write_csv(numerical_error_csv, numerical_error_rows, list(numerical_error_rows[0]))

    numerical_by_mode = {str(entry[1].get("mode")): entry for entry in numerical}
    if len(numerical) != 2 or set(numerical_by_mode) != {CACHE_MODE_VALIDATE, CACHE_MODE_DIRECT}:
        raise ExperimentWorkerError("numerical stage requires exactly validation and direct results")
    validation_spec, validation_result, validation_path = numerical_by_mode[CACHE_MODE_VALIDATE]
    direct_spec, direct_result, _ = numerical_by_mode[CACHE_MODE_DIRECT]
    validation_generation = _validate_main_generation_result(
        validation_result,
        label=str(validation_spec["process_id"]),
        config=config,
    )
    direct_generation = _validate_main_generation_result(
        direct_result,
        label=str(direct_spec["process_id"]),
        config=config,
    )
    parity = _require_mapping(validation_result.get("reader_parity"), "validation reader parity")
    if parity.get("passed") is not True:
        raise ExperimentWorkerError("validation reader parity did not pass")
    parity_path = _artifact_file(
        artifact_root,
        validation_result.get("reader_parity_path"),
        "validation reader-parity evidence",
    )
    if validation_result.get("reader_parity_sha256") != sha256_file(parity_path):
        raise ExperimentWorkerError("validation reader-parity evidence checksum is invalid")
    if _reader_parity_summary(parity_path, config) != dict(parity):
        raise ExperimentWorkerError("validation reader-parity summary does not match its evidence")
    reader_parity_rows = [dict(row) for row in parity["per_layer"]]
    reader_parity_csv = artifact_root / "results" / "reader_parity.csv"
    _write_csv(reader_parity_csv, reader_parity_rows, list(reader_parity_rows[0]))
    trace = _require_mapping(direct_result.get("trace_comparison"), "direct trace comparison")
    trace_reference = _artifact_file(
        artifact_root,
        trace.get("reference_result_path"),
        "direct trace comparison reference",
    )
    if (
        trace.get("reference_process_id") != str(validation_spec["process_id"])
        or trace_reference != validation_path.resolve()
        or trace.get("reference_result_sha256") != sha256_file(validation_path)
    ):
        raise ExperimentWorkerError("direct trace comparison does not reference the validation result")
    numerical_generated_hashes = {
        CACHE_MODE_VALIDATE: validation_generation["generated_token_ids_sha256"],
        CACHE_MODE_DIRECT: direct_generation["generated_token_ids_sha256"],
    }

    memory_rows = _validate_memory_results(config, memory)
    memory_csv = artifact_root / "results" / "memory.csv"
    _write_csv(memory_csv, memory_rows, list(memory_rows[0]))

    throughput_modes = [str(entry[1].get("mode")) for entry in throughput]
    if len(throughput) != len(config.throughput_process_order) or throughput_modes != list(
        config.throughput_process_order
    ):
        raise ExperimentWorkerError("throughput results do not follow the six-process order")
    throughput_rows: list[dict[str, Any]] = []
    throughput_generations: dict[str, list[Mapping[str, Any]]] = {
        mode: [] for mode in config.formal_comparison_modes
    }
    for index, (spec, result, _) in enumerate(throughput, start=1):
        generation = _validate_main_generation_result(
            result,
            label=str(spec["process_id"]),
            config=config,
        )
        for field in (
            "finalized_output_tokens",
            "generation_wall_seconds",
            "tps_observed",
            "tpf",
            "t_fwd_denoise_seconds",
            "tps_report_style",
            "termination_kind",
        ):
            if field not in generation:
                raise ExperimentWorkerError(f"{spec['process_id']} generation is missing {field}")
        mode = str(result["mode"])
        throughput_generations[mode].append(generation)
        throughput_rows.append(
            {
                "process_order": index,
                "process_id": str(spec["process_id"]),
                "mode": mode,
                "finalized_output_tokens": generation["finalized_output_tokens"],
                "termination_kind": generation["termination_kind"],
                "generation_wall_seconds": generation["generation_wall_seconds"],
                "tps_observed": generation["tps_observed"],
                "tpf": generation["tpf"],
                "t_fwd_denoise_seconds": generation["t_fwd_denoise_seconds"],
                "tps_report_style": generation["tps_report_style"],
            }
        )
    throughput_termination_classes, throughput_termination_diverged = _termination_classes(
        throughput_generations, label="throughput"
    )
    throughput_csv = artifact_root / "results" / "throughput.csv"
    _write_csv(throughput_csv, throughput_rows, list(throughput_rows[0]))
    throughput_summary: dict[str, Any] = {}
    for mode in config.formal_comparison_modes:
        selected = [row for row in throughput_rows if row["mode"] == mode]
        observed = [float(row["tps_observed"]) for row in selected]
        report_style = [float(row["tps_report_style"]) for row in selected]
        throughput_summary[mode] = {
            "runs": len(selected),
            "tps_observed_median": statistics.median(observed),
            "tps_observed_min": min(observed),
            "tps_observed_max": max(observed),
            "tps_report_style_median": statistics.median(report_style),
            "tps_report_style_min": min(report_style),
            "tps_report_style_max": max(report_style),
        }
    throughput_summary["int4_over_bf16_tps_observed_median_ratio"] = (
        throughput_summary[CACHE_MODE_DIRECT]["tps_observed_median"]
        / throughput_summary[CACHE_MODE_BF16]["tps_observed_median"]
    )

    profile_rows, profile_step_rows, profile_component_rows = _assemble_profile_tables(
        config, artifact_root, profiles
    )
    if len(profile_reports) != 1:
        raise ExperimentWorkerError("aggregate requires exactly one completed profile report")
    profile_report_result = profile_reports[0][1]
    profile_paths = _validate_profile_report_result(artifact_root, profile_report_result)
    if (
        profile_report_result.get("profile_rows") != len(profile_rows)
        or profile_report_result.get("profile_step_rows") != len(profile_step_rows)
        or profile_report_result.get("profile_component_rows")
        != len(profile_component_rows)
    ):
        raise ExperimentWorkerError("profile report row counts differ from raw telemetry")
    profile_csv = profile_paths["profile_csv"]
    profile_steps_csv = profile_paths["profile_steps_csv"]
    profile_components_csv = profile_paths["profile_components_csv"]
    profile_summary_csv = profile_paths["profile_summary_csv"]
    expected_profile_csvs = (
        (profile_csv, profile_rows),
        (profile_steps_csv, profile_step_rows),
        (profile_components_csv, profile_component_rows),
        (profile_summary_csv, summarize_profile_components(profile_component_rows)),
    )
    for path, rows in expected_profile_csvs:
        if _read_csv_text(path) != _csv_content(rows, list(rows[0])):
            raise ExperimentWorkerError(
                f"profile report CSV differs from raw schema-2 telemetry: {path.name}"
            )

    gsm8k_entries = [
        entry
        for entry in quality_entries
        if entry[0].get("benchmark", "gsm8k") in ("gsm8k", None)
        and entry[1].get("benchmark", "gsm8k") == "gsm8k"
    ]
    humaneval_entries = [
        entry
        for entry in quality_entries
        if entry[0].get("benchmark") == "humaneval"
        or entry[1].get("benchmark") == "humaneval"
    ]
    gsm8k_quality = {str(entry[1].get("mode")): entry[1] for entry in gsm8k_entries}
    if len(gsm8k_entries) != len(config.formal_comparison_modes) or set(gsm8k_quality) != set(
        config.formal_comparison_modes
    ):
        raise ExperimentWorkerError("quality stage requires exactly both formal comparison modes for GSM8K")

    he_quality = {str(entry[1].get("mode")): entry[1] for entry in humaneval_entries}
    if len(humaneval_entries) != len(config.formal_comparison_modes) or set(he_quality) != set(
        config.formal_comparison_modes
    ):
        raise ExperimentWorkerError("quality stage requires exactly both formal comparison modes for HumanEval")

    gsm8k_examples = _quality_example_count(config, "gsm8k", run_kind)
    humaneval_examples = _quality_example_count(config, "humaneval", run_kind)
    f16_records = _validate_quality_result(
        artifact_root,
        config,
        gsm8k_quality[CACHE_MODE_BF16],
        expected_examples=gsm8k_examples,
    )
    int4_records = _validate_quality_result(
        artifact_root,
        config,
        gsm8k_quality[CACHE_MODE_DIRECT],
        expected_examples=gsm8k_examples,
    )
    he_f16_records = _validate_humaneval_result(
        artifact_root,
        config,
        he_quality[CACHE_MODE_BF16],
        expected_examples=humaneval_examples,
    )
    he_int4_records = _validate_humaneval_result(
        artifact_root,
        config,
        he_quality[CACHE_MODE_DIRECT],
        expected_examples=humaneval_examples,
    )
    quality_termination_classes, quality_termination_diverged = _termination_classes(
        {
            CACHE_MODE_BF16: list(f16_records.values()),
            CACHE_MODE_DIRECT: list(int4_records.values()),
        },
        label="quality",
    )
    he_termination_classes, he_termination_diverged = _termination_classes(
        {
            CACHE_MODE_BF16: list(he_f16_records.values()),
            CACHE_MODE_DIRECT: list(he_int4_records.values()),
        },
        label="humaneval",
    )
    quality_mechanisms = {
        mode: _read_json_object(
            _artifact_file(
                artifact_root,
                gsm8k_quality[mode].get("quality_mechanism_summary_path"),
                f"quality {mode} mechanism summary",
            ),
            f"quality {mode} mechanism summary",
        )
        for mode in config.formal_comparison_modes
    }
    he_mechanisms = {
        mode: _read_json_object(
            _artifact_file(
                artifact_root,
                he_quality[mode].get("quality_mechanism_summary_path"),
                f"quality humaneval {mode} mechanism summary",
            ),
            f"quality humaneval {mode} mechanism summary",
        )
        for mode in config.formal_comparison_modes
    }
    int4_violations = {
        "gsm8k": quality_mechanisms[CACHE_MODE_DIRECT].get("int4_contract_violations", []),
        "humaneval": he_mechanisms[CACHE_MODE_DIRECT].get("int4_contract_violations", []),
    }
    quality_mechanism_summary_path = artifact_root / "results" / "quality_mechanism_summary.json"
    atomic_write_json(
        quality_mechanism_summary_path,
        {
            "schema_version": QUALITY_CHECKPOINT_SCHEMA_VERSION,
            "experiment": "h100_fp8_int4",
            "all_quality_request_contracts_valid": not any(int4_violations.values()),
            "int4_contract_violations": int4_violations,
            "modes": quality_mechanisms,
            "humaneval_modes": he_mechanisms,
        },
    )

    def paired(
        baseline_records: Mapping[int, Mapping[str, Any]],
        candidate_records: Mapping[int, Mapping[str, Any]],
        violations: list[Mapping[str, Any]],
    ) -> dict[str, Any]:
        excluded = {int(item["index"]) for item in violations}
        indices = sorted(baseline_records)
        valid = [index for index in indices if index not in excluded]
        return {
            "all_examples": _paired_binary_statistics(
                [bool(baseline_records[i]["exact_match"]) for i in indices],
                [bool(candidate_records[i]["exact_match"]) for i in indices],
                seed=config.seed,
            ),
            "int4_contract_valid_examples": _paired_binary_statistics(
                [bool(baseline_records[i]["exact_match"]) for i in valid],
                [bool(candidate_records[i]["exact_match"]) for i in valid],
                seed=config.seed,
            )
            if valid
            else None,
            "excluded_int4_violation_indices": sorted(excluded),
        }

    quality_statistics = {
        "gsm8k": paired(f16_records, int4_records, int4_violations["gsm8k"]),
        "humaneval": paired(he_f16_records, he_int4_records, int4_violations["humaneval"]),
    }
    changed = []
    for index in range(gsm8k_examples):
        f16 = f16_records[index]
        int4 = int4_records[index]
        if f16["predicted_answer"] != int4["predicted_answer"]:
            changed.append(
                {
                    "index": index,
                    "expected_answer": f16["expected_answer"],
                    "kv_bf16_answer": f16["predicted_answer"],
                    "int4_canvas256_answer": int4["predicted_answer"],
                    "kv_bf16_correct": f16["exact_match"],
                    "int4_canvas256_correct": int4["exact_match"],
                }
            )
    changed_path = artifact_root / "results" / "quality_changed.jsonl"
    atomic_write_text(changed_path, "".join(json.dumps(row, sort_keys=True) + "\n" for row in changed))

    he_changed = []
    for index in range(humaneval_examples):
        f16 = he_f16_records[index]
        int4 = he_int4_records[index]
        if f16["passed"] != int4["passed"]:
            he_changed.append(
                {
                    "index": index,
                    "task_id": f16["task_id"],
                    "kv_bf16_passed": f16["passed"],
                    "int4_canvas256_passed": int4["passed"],
                    "kv_bf16_error": f16.get("error_message", ""),
                    "int4_canvas256_error": int4.get("error_message", ""),
                }
            )
    he_changed_path = artifact_root / "results" / "quality_humaneval_changed.jsonl"
    atomic_write_text(he_changed_path, "".join(json.dumps(row, sort_keys=True) + "\n" for row in he_changed))

    formal = run_kind == RUN_KIND_FORMAL
    summary = {
        "schema_version": RESULT_ENVELOPE_SCHEMA_VERSION,
        "experiment": "h100_fp8_int4",
        "run_kind": run_kind,
        # A smoke run exercises every stage but truncates both quality sets;
        # none of its numbers may be reported as experiment results.
        "formal_results": formal,
        "release_identity": manifest["release_identity"],
        "config_sha256": manifest["config_sha256"],
        "process_plan_sha256": manifest["process_plan_sha256"],
        "input_seal": {
            "model_content_rehashed": bool(input_seal["model"].get("content_verified")),
            "inputs_manifest_sha256": input_seal.get("inputs_manifest_sha256"),
            "model_stage_manifest_sha256": input_seal["model"].get("stage_manifest_sha256"),
            "unchanged_since_stage_00": True,
        },
        "baseline_generation": {
            "mode": CACHE_MODE_BF16,
            "finalized_output_tokens": baseline_generation["finalized_output_tokens"],
            "termination_kind": baseline_generation["termination_kind"],
            "generated_token_ids_sha256": baseline_generation["generated_token_ids_sha256"],
        },
        "reader_parity": {
            key: parity[key]
            for key in (
                "prefix_comparisons",
                "rope_max_relative_error",
                "output_max_abs_error",
                "output_max_tolerance_ratio",
                "output_violations",
                # The count alone means nothing without the population it came
                # from: 45 is either a catastrophe or 7.9e-09, and only the
                # rate says which.
                "output_elements",
                "output_violation_rate",
                "output_nonfinite",
                "lse_max_abs_error",
                "lse_finiteness_mismatches",
                "layers_compared",
                "records",
                "tolerances",
                "passed",
            )
        },
        "direct_trace_comparison": {
            key: trace.get(key)
            for key in (
                "identical",
                "common_prefix_tokens",
                "validation_tokens",
                "direct_tokens",
                "validation_termination_kind",
                "direct_termination_kind",
            )
        },
        "throughput": throughput_summary,
        "throughput_termination_classes": throughput_termination_classes,
        "throughput_termination_diverged": throughput_termination_diverged,
        "memory_rows": len(memory_rows),
        "profile_rows": len(profile_rows),
        "profile_step_rows": len(profile_step_rows),
        "profile_component_rows": len(profile_component_rows),
        "numerical_error_cases": len(numerical_error_rows),
        "numerical_error_maxima": {
            field: max(float(row[field]) for row in numerical_error_rows)
            for field in (
                "key_reconstruction_max_abs_error",
                "value_reconstruction_max_abs_error",
                "materialized_key_max_abs_error",
                "materialized_value_max_abs_error",
                "max_attention_abs_error",
                "max_lse_abs_error",
                "rebuilt_key_max_abs_error",
                "rebuilt_value_max_abs_error",
                "rebuilt_attention_max_abs_error",
                "rebuilt_lse_max_abs_error",
            )
        },
        "numerical_generated_token_hashes": numerical_generated_hashes,
        "quality": {
            "gsm8k": {
                mode: {
                    "examples": gsm8k_quality[mode]["examples"],
                    "correct": gsm8k_quality[mode]["correct"],
                    "exact_match": gsm8k_quality[mode]["exact_match"],
                }
                for mode in config.formal_comparison_modes
            },
            "humaneval": {
                mode: {
                    "examples": he_quality[mode]["examples"],
                    "passed": he_quality[mode]["correct"],
                    "pass_at_1": he_quality[mode]["exact_match"],
                }
                for mode in config.formal_comparison_modes
            },
            **{
                mode: {
                    "examples": gsm8k_quality[mode]["examples"],
                    "correct": gsm8k_quality[mode]["correct"],
                    "exact_match": gsm8k_quality[mode]["exact_match"],
                }
                for mode in config.formal_comparison_modes
            },
        },
        "quality_statistics": quality_statistics,
        "quality_int4_contract_violations": {
            benchmark: len(items) for benchmark, items in int4_violations.items()
        },
        "quality_termination_classes": quality_termination_classes,
        "quality_termination_diverged": quality_termination_diverged,
        "quality_humaneval_termination_classes": he_termination_classes,
        "quality_humaneval_termination_diverged": he_termination_diverged,
        "quality_mechanism_summary": str(quality_mechanism_summary_path),
        "quality_changed_examples": len(changed),
        "quality_humaneval_changed_examples": len(he_changed),
        "observed_tps_is_separate_from_derived_tps": True,
    }
    summary_path = artifact_root / "results" / "summary.json"
    atomic_write_json(summary_path, summary)
    readme = artifact_root / "README.md"
    atomic_write_text(
        readme,
        "# H100 FP8 and persistent KV-cache experiment\n\n"
        + (
            ""
            if formal
            else "**Smoke run: quality sets are truncated. Nothing here is an "
            "experiment result.**\n\n"
        )
        + "The formal comparison is eager KV_BF16 versus eager INT4_CANVAS256. "
        "Observed request TPS and TPF-derived TPS are reported separately.\n",
    )
    return {
        "schema_version": 1,
        "stage": "aggregate",
        "summary": str(summary_path),
        "summary_sha256": sha256_file(summary_path),
        "throughput_csv": str(throughput_csv),
        "throughput_csv_sha256": sha256_file(throughput_csv),
        "memory_csv": str(memory_csv),
        "memory_csv_sha256": sha256_file(memory_csv),
        "profile_csv": str(profile_csv),
        "profile_csv_sha256": sha256_file(profile_csv),
        "profile_steps_csv": str(profile_steps_csv),
        "profile_steps_csv_sha256": sha256_file(profile_steps_csv),
        "profile_components_csv": str(profile_components_csv),
        "profile_components_csv_sha256": sha256_file(profile_components_csv),
        "profile_summary_csv": str(profile_summary_csv),
        "profile_summary_csv_sha256": sha256_file(profile_summary_csv),
        "profile_denoise_by_prefix_plot": str(
            profile_paths["profile_denoise_by_prefix_plot"]
        ),
        "profile_denoise_by_prefix_plot_sha256": sha256_file(
            profile_paths["profile_denoise_by_prefix_plot"]
        ),
        "profile_causal_append_plot": str(profile_paths["profile_causal_append_plot"]),
        "profile_causal_append_plot_sha256": sha256_file(
            profile_paths["profile_causal_append_plot"]
        ),
        "profile_end_to_end_plot": str(profile_paths["profile_end_to_end_plot"]),
        "profile_end_to_end_plot_sha256": sha256_file(
            profile_paths["profile_end_to_end_plot"]
        ),
        "numerical_error_csv": str(numerical_error_csv),
        "numerical_error_csv_sha256": sha256_file(numerical_error_csv),
        "reader_parity_csv": str(reader_parity_csv),
        "reader_parity_csv_sha256": sha256_file(reader_parity_csv),
        "changed_examples": str(changed_path),
        "changed_examples_sha256": sha256_file(changed_path),
        "humaneval_changed_examples": str(he_changed_path),
        "humaneval_changed_examples_sha256": sha256_file(he_changed_path),
        "quality_mechanism_summary": str(quality_mechanism_summary_path),
        "quality_mechanism_summary_sha256": sha256_file(quality_mechanism_summary_path),
        "checksum_finalization": "orchestrator_parent_required",
    }


def _preflight(config: H100INT4Config, process_root: Path) -> dict[str, Any]:
    release_audit = run_release_audit(config)
    initialized = _initialize_engine(config, CACHE_MODE_BF16, process_root)
    return {
        "schema_version": 1,
        "stage": "preflight",
        "mode": CACHE_MODE_BF16,
        "generated_text": False,
        "profile_cuda": False,
        "release_audit": release_audit,
        "runtime": initialized["runtime"],
    }


def run_worker(args: argparse.Namespace) -> Path:
    # Every isolated worker starts with profiling disabled. The generation
    # helper opts in only for the two canonical ``profile`` processes before
    # importing vLLM or the custom backend.
    os.environ["DGKV_PROFILE_COMPONENTS"] = "0"
    os.environ["DGKV_V1_TELEMETRY_PROFILE"] = "0"
    config = load_h100_int4_config(Path(args.config))
    process_root = Path(args.process_root).resolve()
    artifact_root = Path(args.artifact_root).resolve()
    process_root.mkdir(parents=True, exist_ok=True)
    if args.stage not in {"data", "aggregate"}:
        _validate_data_stage_snapshot(config, artifact_root)
    if args.stage == "data":
        payload = _stage_data(config, process_root)
    elif args.stage == "preflight":
        payload = _preflight(config, process_root)
    elif args.stage == "kernels":
        from dgkv.int4_runtime.gpu_validation import run_gpu_kernel_validation

        payload = run_gpu_kernel_validation(config)
    elif args.stage in ("baseline", "numerical", "warmup", "throughput", "profile"):
        if args.mode is None:
            raise ExperimentWorkerError(f"{args.stage} requires --mode")
        payload = _run_generation_stage(
            config,
            args.mode,
            process_root,
            artifact_root,
            args.stage,
            args.profile_cuda,
        )
    elif args.stage == "memory":
        if args.mode is None or args.capacity is None:
            raise ExperimentWorkerError("memory requires --mode and --capacity")
        payload = _allocate_memory(config, args.mode, args.capacity)
    elif args.stage == "profile-report":
        payload = _run_profile_report(config, artifact_root)
    elif args.stage == "quality":
        if args.mode is None:
            raise ExperimentWorkerError("quality requires --mode")
        run_kind = getattr(args, "run_kind", RUN_KIND_FORMAL)
        if getattr(args, "benchmark", "gsm8k") == "humaneval":
            payload = _run_quality_humaneval(
                config, args.mode, process_root, artifact_root, run_kind
            )
        else:
            payload = _run_quality(config, args.mode, process_root, artifact_root, run_kind)
    elif args.stage == "aggregate":
        # Re-hash every staged input once more to seal the run: nothing the
        # results depend on changed after stage 00 verified it.
        seal = _validate_data_stage_snapshot(config, artifact_root, full_content=True)
        payload = _aggregate(config, artifact_root, input_seal=seal)
    else:
        raise ExperimentWorkerError(f"unsupported stage: {args.stage}")
    result = _write_result(process_root, payload)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "data",
            "preflight",
            "baseline",
            "kernels",
            "numerical",
            "memory",
            "warmup",
            "throughput",
            "profile",
            "profile-report",
            "quality",
            "aggregate",
        ),
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--process-root", required=True)
    parser.add_argument("--mode")
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--profile-cuda", action="store_true")
    parser.add_argument(
        "--benchmark",
        choices=("gsm8k", "humaneval"),
        default="gsm8k",
    )
    parser.add_argument(
        "--run-kind",
        choices=(RUN_KIND_FORMAL, RUN_KIND_SMOKE),
        default=RUN_KIND_FORMAL,
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    try:
        path = run_worker(build_parser().parse_args(argv))
    except Exception:
        # The traceback pins the live ``LLM`` in its frames, so a normal exit
        # tears the engine down during interpreter finalization.  On the H100
        # that hung the stage-03 worker with 72 GB still allocated.  Report the
        # failure, then leave without finalization; the orchestrator reaps the
        # EngineCore through the worker's process group.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    print(path)


if __name__ == "__main__":
    main()
