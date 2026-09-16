"""One-process workers used by the H100 experiment orchestrator."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import re
import statistics
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dgkv.capture_io import atomic_write_json, atomic_write_text, sha256_file, write_sha256sums
from dgkv.int4_runtime.config import H100INT4Config, load_h100_int4_config
from dgkv.int4_runtime.layout import (
    CACHE_MODE_DIRECT,
    CACHE_MODE_F16,
    CACHE_MODE_VALIDATE,
    DGKVLayerScaleBankSpec,
    DGKVPagedPayloadSpec,
    DGKVRequestMetadataSpec,
    cache_capacity_bytes,
    diffusion_gemma_layer_geometry,
    f16_cache_capacity_bytes,
)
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
    validate_offline_model_stage,
    validate_resolved_generation_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
V1_CONFIG_PATH = PROJECT_ROOT / "configs" / "h100_fp8_v1_test.yaml"


class ExperimentWorkerError(RuntimeError):
    """Raised when an isolated experiment process violates its contract."""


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
    """Download and lock the official GSM8K test split before measured stages."""
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    persistent = Path(os.environ["DGKV_PERSISTENT_ROOT"]).resolve()
    destination = persistent / "datasets" / "gsm8k" / config.gsm8k_revision
    lock_path = destination / "test.jsonl"
    manifest_path = destination / "manifest.json"
    if lock_path.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("sha256") != sha256_file(lock_path):
            raise ExperimentWorkerError("existing GSM8K lock checksum is invalid")
        if int(manifest.get("examples", -1)) != config.gsm8k_expected_examples:
            raise ExperimentWorkerError("existing GSM8K lock has the wrong example count")
        return {"stage": "data", "reused": True, **manifest}

    try:
        from datasets import load_dataset
    except ImportError as error:
        raise ExperimentWorkerError("the GPU image must include the pinned datasets package") from error
    dataset = load_dataset(
        config.gsm8k_repository,
        "main",
        revision=config.gsm8k_revision,
        split="test",
        cache_dir=str(persistent / "hf" / "datasets"),
    )
    if len(dataset) != config.gsm8k_expected_examples:
        raise ExperimentWorkerError("downloaded GSM8K split does not contain 1,319 examples")
    rows = [
        json.dumps(
            {"index": index, "question": row["question"], "answer": row["answer"]},
            ensure_ascii=False,
            sort_keys=True,
        )
        for index, row in enumerate(dataset)
    ]
    atomic_write_text(lock_path, "\n".join(rows) + "\n")
    manifest = {
        "schema_version": 1,
        "repository": config.gsm8k_repository,
        "revision": config.gsm8k_revision,
        "config": "main",
        "split": "test",
        "examples": len(rows),
        "path": str(lock_path),
        "sha256": sha256_file(lock_path),
    }
    atomic_write_json(manifest_path, manifest)
    atomic_write_json(process_root / "data_manifest.json", manifest)
    return {"stage": "data", "reused": False, **manifest}


def _load_locked_prompt(config: H100INT4Config) -> tuple[list[int], Any]:
    v1_config = load_v1_test_config(V1_CONFIG_PATH)
    prompt_path = Path(config.prompt_lock)
    if not prompt_path.is_absolute():
        prompt_path = PROJECT_ROOT / prompt_path
    lock = load_prompt_lock(prompt_path, v1_config)
    return [int(value) for value in lock["token_ids"]], v1_config


def _initialize_engine(
    config: H100INT4Config,
    mode: str,
    process_root: Path,
    *,
    require_isolated_gpu: bool = True,
) -> dict[str, Any]:
    image, commit = _release_identity()
    prompt_ids, v1_config = _load_locked_prompt(config)
    storage = validate_offline_model_stage(process_root, v1_config)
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
    llm = LLM(**config.engine_kwargs(mode))
    resolved = llm.llm_engine.vllm_config
    resolved_backend = resolved.attention_config.backend
    backend_name, backend_path = _resolved_attention_backend(resolved_backend)
    if backend_name == "CUSTOM":
        backend_path = str(resolved_backend.get_path())
    expected_backend = "FLASH_ATTN" if mode == CACHE_MODE_F16 else "CUSTOM"
    if backend_name != expected_backend:
        raise ExperimentWorkerError(
            f"resolved backend {backend_name} ({backend_path}); expected {expected_backend}"
        )
    expected_cache = "float16" if mode == CACHE_MODE_F16 else config.int4_cache_dtype
    if str(resolved.cache_config.cache_dtype) != expected_cache:
        raise ExperimentWorkerError(
            f"resolved cache dtype {resolved.cache_config.cache_dtype}; expected {expected_cache}"
        )
    if mode != CACHE_MODE_F16 and backend_path != config.int4_backend_class:
        raise ExperimentWorkerError(
            f"CUSTOM resolved to {backend_path}; expected {config.int4_backend_class}"
        )
    sampling = SamplingParams(
        max_tokens=config.max_output_tokens,
        ignore_eos=False,
        seed=config.seed,
    )
    return {
        "llm": llm,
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
            "sampler_source": sampler_source,
            "gpu": gpu,
            "offline_model_stage": storage,
        },
    }


def _one_generation(
    initialized: Mapping[str, Any],
    config: H100INT4Config,
    telemetry_path: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    outputs = initialized["llm"].generate(
        {"prompt_token_ids": initialized["prompt_ids"]},
        initialized["sampling"],
        use_tqdm=False,
    )
    wall_seconds = time.perf_counter() - started
    if len(outputs) != 1 or len(outputs[0].outputs) != 1:
        raise ExperimentWorkerError("batch size one returned an unexpected output count")
    request = outputs[0]
    completion = request.outputs[0]
    token_ids = [int(value) for value in completion.token_ids]
    telemetry = _load_telemetry_record(telemetry_path, str(request.request_id))
    metrics = derive_metrics(
        output_tokens=len(token_ids),
        generation_seconds=wall_seconds,
        telemetry=telemetry,
        config=initialized["v1_config"],
    )
    return {
        **metrics,
        "request_id": str(request.request_id),
        "finish_reason": str(getattr(completion, "finish_reason", "")),
        "stop_reason": str(getattr(completion, "stop_reason", "")),
        "generated_token_ids": token_ids,
        "generated_token_ids_sha256": token_ids_sha256(token_ids),
        "telemetry": telemetry,
    }


def _assert_int4_runtime_contract(mode: str, telemetry: Mapping[str, Any]) -> None:
    if mode == CACHE_MODE_F16:
        if "int4_runtime" in telemetry:
            raise ExperimentWorkerError("KV_F16 unexpectedly reported INT4 runtime behavior")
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
            raise ExperimentWorkerError("validation did not record materialized F16 bytes")
        if int(runtime.get("f16_shadow_allocated_bytes", 0)) <= 0:
            raise ExperimentWorkerError("validation did not allocate its F16 shadow")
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


def _run_generation_stage(
    config: H100INT4Config,
    mode: str,
    process_root: Path,
    stage: str,
    profile_cuda: bool,
) -> dict[str, Any]:
    attempt = 1
    while (process_root / f"vllm_telemetry_attempt_{attempt:02d}.jsonl").exists():
        attempt += 1
    telemetry_path = process_root / f"vllm_telemetry_attempt_{attempt:02d}.jsonl"
    os.environ["DGKV_V1_TELEMETRY_PATH"] = str(telemetry_path)
    os.environ["DGKV_V1_TELEMETRY_PROFILE"] = "1" if profile_cuda else "0"
    initialized = _initialize_engine(config, mode, process_root)
    generation = _one_generation(initialized, config, telemetry_path)
    _assert_int4_runtime_contract(mode, generation["telemetry"])
    return {
        "schema_version": 1,
        "stage": stage,
        "mode": mode,
        "measurement_eligible": stage == "throughput" and mode in config.formal_comparison_modes,
        "profile_cuda": profile_cuda,
        "attempt": attempt,
        "telemetry_path": str(telemetry_path),
        "runtime": initialized["runtime"],
        "generation": generation,
    }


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
    if mode == CACHE_MODE_F16:
        expected = f16_cache_capacity_bytes(capacity, block_size=config.block_size)
        for layer_index in range(30):
            geometry = diffusion_gemma_layer_geometry(layer_index)
            tensors.append(
                torch.empty(
                    2,
                    num_blocks,
                    config.block_size,
                    geometry.num_kv_heads,
                    geometry.head_dim,
                    dtype=torch.float16,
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
        tensors.extend(
            (
                torch.empty((1, max_groups), dtype=torch.int32, device="cuda"),
                torch.empty((1, max_groups), dtype=torch.int32, device="cuda"),
                torch.empty((1, max_groups), dtype=torch.uint8, device="cuda"),
                torch.empty((1,), dtype=torch.int32, device="cuda"),
                torch.empty((1, capacity), dtype=torch.int32, device="cuda"),
                torch.empty((1, capacity), dtype=torch.int32, device="cuda"),
                torch.empty((1,), dtype=torch.bool, device="cuda"),
                torch.empty((1,), dtype=torch.int32, device="cuda"),
                torch.empty((1, max_groups), dtype=torch.int32, device="cuda"),
                torch.empty((1, 3), dtype=torch.int32, device="cuda"),
            )
        )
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
        "cuda_memory_allocated_delta_bytes": measured_delta,
        "cuda_allocator_overhead_bytes": allocator_overhead_bytes,
        "cuda_memory_reserved_delta_bytes": after_reserved - before_reserved,
        "gpu": gpu,
    }


_NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def _normalize_answer(value: str) -> str:
    values = _NUMBER.findall(value.replace("$", ""))
    return values[-1].replace(",", "") if values else ""


def _gsm8k_rows(config: H100INT4Config) -> list[dict[str, Any]]:
    root = Path(os.environ["DGKV_PERSISTENT_ROOT"]).resolve()
    path = root / "datasets" / "gsm8k" / config.gsm8k_revision / "test.jsonl"
    if not path.is_file():
        raise ExperimentWorkerError("GSM8K lock is missing; run the data stage")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != config.gsm8k_expected_examples:
        raise ExperimentWorkerError("GSM8K lock does not contain exactly 1,319 examples")
    return rows


def _run_quality(
    config: H100INT4Config,
    mode: str,
    process_root: Path,
) -> dict[str, Any]:
    os.environ.pop("DGKV_V1_TELEMETRY_PATH", None)
    initialized = _initialize_engine(config, mode, process_root)
    rows = _gsm8k_rows(config)
    checkpoint = process_root / "per_example.jsonl"
    completed: dict[int, dict[str, Any]] = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            completed[int(record["index"])] = record
    for row in rows:
        index = int(row["index"])
        if index in completed:
            continue
        prompt = f"Question: {row['question']}\nAnswer:"
        outputs = initialized["llm"].generate(
            [prompt], initialized["sampling"], use_tqdm=False
        )
        completion = outputs[0].outputs[0]
        predicted = _normalize_answer(str(completion.text))
        expected = _normalize_answer(str(row["answer"]).split("####")[-1])
        record = {
            "index": index,
            "question_sha256": token_ids_sha256(list(prompt.encode("utf-8"))),
            "expected_answer": expected,
            "predicted_answer": predicted,
            "exact_match": predicted == expected,
            "generated_text": str(completion.text),
            "generated_token_ids": [int(value) for value in completion.token_ids],
            "finish_reason": str(getattr(completion, "finish_reason", "")),
        }
        with checkpoint.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        completed[index] = record
    ordered = [completed[index] for index in range(config.gsm8k_expected_examples)]
    correct = sum(bool(row["exact_match"]) for row in ordered)
    return {
        "schema_version": 1,
        "stage": "quality",
        "mode": mode,
        "dataset_repository": config.gsm8k_repository,
        "dataset_revision": config.gsm8k_revision,
        "examples": len(ordered),
        "correct": correct,
        "exact_match": correct / len(ordered),
        "per_example_path": str(checkpoint),
        "per_example_sha256": sha256_file(checkpoint),
        "runtime": initialized["runtime"],
    }


def _read_results(artifact_root: Path) -> list[dict[str, Any]]:
    results = []
    for path in sorted((artifact_root / "processes").glob("*/result.json")):
        results.append(json.loads(path.read_text(encoding="utf-8")))
    return results


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(config: H100INT4Config, artifact_root: Path) -> dict[str, Any]:
    results = _read_results(artifact_root)
    kernel_results = [row for row in results if row.get("stage") == "kernels"]
    if len(kernel_results) != 1 or kernel_results[0].get("all_cases_passed") is not True:
        raise ExperimentWorkerError("aggregate requires one passing H100 kernel result")
    numerical_error_rows = list(kernel_results[0].get("cases", []))
    if not numerical_error_rows:
        raise ExperimentWorkerError("H100 kernel result contains no numerical cases")
    numerical_error_csv = artifact_root / "results" / "numerical_error.csv"
    _write_csv(
        numerical_error_csv,
        numerical_error_rows,
        list(numerical_error_rows[0]),
    )
    throughput = [row for row in results if row.get("stage") == "throughput"]
    if [row.get("mode") for row in throughput] != list(config.throughput_process_order):
        raise ExperimentWorkerError("throughput results do not follow the six-process order")
    throughput_rows = [
        {
            "process_order": index,
            "mode": row["mode"],
            "finalized_output_tokens": row["generation"]["finalized_output_tokens"],
            "generation_wall_seconds": row["generation"]["generation_wall_seconds"],
            "tps_observed": row["generation"]["tps_observed"],
            "tpf": row["generation"]["tpf"],
            "t_fwd_denoise_seconds": row["generation"]["t_fwd_denoise_seconds"],
            "tps_report_style": row["generation"]["tps_report_style"],
        }
        for index, row in enumerate(throughput, start=1)
    ]
    throughput_csv = artifact_root / "results" / "throughput.csv"
    _write_csv(throughput_csv, throughput_rows, list(throughput_rows[0]))
    throughput_summary = {}
    for mode in config.formal_comparison_modes:
        selected = [row for row in throughput_rows if row["mode"] == mode]
        throughput_summary[mode] = {
            "runs": len(selected),
            "tps_observed_median": statistics.median(
                float(row["tps_observed"]) for row in selected
            ),
            "tps_report_style_median": statistics.median(
                float(row["tps_report_style"]) for row in selected
            ),
        }

    memory = [row for row in results if row.get("stage") == "memory"]
    memory_rows = [
        {
            "token_capacity": row["token_capacity"],
            "mode": row["mode"],
            "total_bytes": row["included"]["total_bytes"],
            "cuda_memory_allocated_delta_bytes": row[
                "cuda_memory_allocated_delta_bytes"
            ],
            "cuda_allocator_overhead_bytes": _memory_allocator_overhead(row),
        }
        for row in memory
    ]
    memory_rows.sort(key=lambda row: (int(row["token_capacity"]), str(row["mode"])))
    memory_csv = artifact_root / "results" / "memory.csv"
    _write_csv(memory_csv, memory_rows, list(memory_rows[0]))

    numerical = [row for row in results if row.get("stage") == "numerical"]
    if {row.get("mode") for row in numerical} != {CACHE_MODE_VALIDATE, CACHE_MODE_DIRECT}:
        raise ExperimentWorkerError("numerical stage requires validation and direct results")
    generated_hashes = {
        str(row["mode"]): row["generation"]["generated_token_ids_sha256"]
        for row in numerical
    }

    quality = {str(row["mode"]): row for row in results if row.get("stage") == "quality"}
    if set(quality) != set(config.formal_comparison_modes):
        raise ExperimentWorkerError("quality stage requires both formal comparison modes")
    f16_records = {
        int(row["index"]): row
        for row in map(
            json.loads,
            Path(quality[CACHE_MODE_F16]["per_example_path"])
            .read_text(encoding="utf-8")
            .splitlines(),
        )
    }
    int4_records = {
        int(row["index"]): row
        for row in map(
            json.loads,
            Path(quality[CACHE_MODE_DIRECT]["per_example_path"])
            .read_text(encoding="utf-8")
            .splitlines(),
        )
    }
    changed = []
    for index in range(config.gsm8k_expected_examples):
        f16 = f16_records[index]
        int4 = int4_records[index]
        if f16["predicted_answer"] != int4["predicted_answer"]:
            changed.append(
                {
                    "index": index,
                    "expected_answer": f16["expected_answer"],
                    "kv_f16_answer": f16["predicted_answer"],
                    "int4_canvas256_answer": int4["predicted_answer"],
                    "kv_f16_correct": f16["exact_match"],
                    "int4_canvas256_correct": int4["exact_match"],
                }
            )
    changed_path = artifact_root / "results" / "quality_changed.jsonl"
    atomic_write_text(
        changed_path,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in changed),
    )
    summary = {
        "schema_version": 1,
        "experiment": "h100_fp8_int4",
        "throughput": throughput_summary,
        "memory_rows": len(memory_rows),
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
            )
        },
        "numerical_generated_token_hashes": generated_hashes,
        "quality": {
            mode: {
                "examples": quality[mode]["examples"],
                "correct": quality[mode]["correct"],
                "exact_match": quality[mode]["exact_match"],
            }
            for mode in config.formal_comparison_modes
        },
        "quality_changed_examples": len(changed),
        "observed_tps_is_separate_from_derived_tps": True,
    }
    summary_path = artifact_root / "results" / "summary.json"
    atomic_write_json(summary_path, summary)
    readme = artifact_root / "README.md"
    atomic_write_text(
        readme,
        "# H100 FP8 and persistent KV-cache experiment\n\n"
        "The formal comparison is KV_F16 versus INT4_CANVAS256. "
        "Observed request TPS and TPF-derived TPS are reported separately.\n",
    )
    return {
        "schema_version": 1,
        "stage": "aggregate",
        "summary": str(summary_path),
        "throughput_csv": str(throughput_csv),
        "memory_csv": str(memory_csv),
        "numerical_error_csv": str(numerical_error_csv),
        "changed_examples": str(changed_path),
        "sha256sums": str(artifact_root / "SHA256SUMS"),
    }


def _preflight(config: H100INT4Config, process_root: Path) -> dict[str, Any]:
    initialized = _initialize_engine(config, CACHE_MODE_F16, process_root)
    return {
        "schema_version": 1,
        "stage": "preflight",
        "generated_text": False,
        "runtime": initialized["runtime"],
    }


def run_worker(args: argparse.Namespace) -> Path:
    config = load_h100_int4_config(Path(args.config))
    process_root = Path(args.process_root).resolve()
    artifact_root = Path(args.artifact_root).resolve()
    process_root.mkdir(parents=True, exist_ok=True)
    if args.stage == "data":
        payload = _stage_data(config, process_root)
    elif args.stage == "preflight":
        payload = _preflight(config, process_root)
    elif args.stage == "kernels":
        from dgkv.int4_runtime.gpu_validation import run_gpu_kernel_validation

        payload = run_gpu_kernel_validation(config)
    elif args.stage in ("numerical", "warmup", "throughput", "profile"):
        if args.mode is None:
            raise ExperimentWorkerError(f"{args.stage} requires --mode")
        payload = _run_generation_stage(
            config,
            args.mode,
            process_root,
            args.stage,
            args.profile_cuda,
        )
    elif args.stage == "memory":
        if args.mode is None or args.capacity is None:
            raise ExperimentWorkerError("memory requires --mode and --capacity")
        payload = _allocate_memory(config, args.mode, args.capacity)
    elif args.stage == "quality":
        if args.mode is None:
            raise ExperimentWorkerError("quality requires --mode")
        payload = _run_quality(config, args.mode, process_root)
    elif args.stage == "aggregate":
        payload = _aggregate(config, artifact_root)
    else:
        raise ExperimentWorkerError(f"unsupported stage: {args.stage}")
    result = _write_result(process_root, payload)
    if args.stage == "aggregate":
        artifacts = [
            path
            for path in artifact_root.rglob("*")
            if path.is_file() and path.name != "SHA256SUMS"
        ]
        write_sha256sums(artifact_root, artifacts)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "data",
            "preflight",
            "kernels",
            "numerical",
            "memory",
            "warmup",
            "throughput",
            "profile",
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
    return parser


def main(argv: list[str] | None = None) -> None:
    path = run_worker(build_parser().parse_args(argv))
    print(path)


if __name__ == "__main__":
    main()
