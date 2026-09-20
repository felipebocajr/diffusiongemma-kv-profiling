"""Strict loader for the single H100/FP8/INT4 experiment configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from dgkv.int4_runtime.layout import (
    CACHE_MODE_BF16,
    CACHE_MODE_DIRECT,
    CACHE_MODE_VALIDATE,
)
from dgkv.v1_test_benchmark import (
    FP8_MODEL_REPOSITORY,
    FP8_MODEL_REVISION,
    FP8_SOURCE_REPOSITORY,
    PG19_REPOSITORY,
    PG19_REVISION,
    VLLM_REVISION,
    VLLM_VERSION,
)

INT4_EXPERIMENT_ID = "h100_fp8_int4"
TORCH_VERSION = "2.11.0+cu130"
TORCH_CUDA_VERSION = "13.0"
INT4_CACHE_DTYPE = "dgkv_int4_canvas256"
INT4_BACKEND_CLASS = "dgkv.int4_runtime.vllm_backend.DGKVInt4Backend"
GSM8K_REPOSITORY = "openai/gsm8k"
GSM8K_REVISION = "a8402b897b382048aed4a75738da3c83e908a7f9"
HUMANEVAL_REPOSITORY = "openai/openai_humaneval"
HUMANEVAL_REVISION = "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"
THROUGHPUT_PROCESS_ORDER = (
    CACHE_MODE_BF16,
    CACHE_MODE_DIRECT,
    CACHE_MODE_DIRECT,
    CACHE_MODE_BF16,
    CACHE_MODE_BF16,
    CACHE_MODE_DIRECT,
)


class INT4ConfigError(ValueError):
    """Raised when configuration drift changes the experiment contract."""


@dataclass(frozen=True)
class H100INT4Config:
    source_repository: str
    execution_repository: str
    execution_revision: str
    vllm_version: str
    vllm_revision: str
    torch_version: str
    torch_cuda_version: str
    max_num_seqs: int
    max_num_batched_tokens: int
    max_model_len: int
    block_size: int
    gpu_memory_utilization: float
    model_dtype: str
    int4_backend: str
    int4_backend_class: str
    int4_cache_dtype: str
    formal_comparison_modes: tuple[str, ...]
    validation_mode: str
    max_groups: int
    seed: int
    input_tokens: int
    min_output_tokens: int
    max_output_tokens: int
    canvas_length: int
    max_canvases: int
    max_denoising_steps: int
    diffusion_entropy_bound: float
    confidence_threshold: float
    stability_threshold: int
    t_min: float
    t_max: float
    eos_token_ids: tuple[int, ...]
    prompt_lock: str
    prompt_dataset_revision: str
    gsm8k_repository: str
    gsm8k_revision: str
    gsm8k_expected_examples: int
    humaneval_repository: str
    humaneval_revision: str
    humaneval_expected_examples: int
    humaneval_execution_timeout: float
    memory_token_capacities: tuple[int, ...]
    dequant_rtol: float
    dequant_atol: float
    direct_attention_rtol: float
    direct_attention_atol: float
    lse_max_abs_error: float
    throughput_process_order: tuple[str, ...]

    def engine_kwargs(self, mode: str) -> dict[str, Any]:
        if mode not in (*self.formal_comparison_modes, self.validation_mode):
            raise INT4ConfigError(f"unsupported cache mode: {mode}")
        direct_or_validation = mode in (CACHE_MODE_DIRECT, CACHE_MODE_VALIDATE)
        kwargs = {
            "model": self.execution_repository,
            "revision": self.execution_revision,
            "tokenizer_revision": self.execution_revision,
            "trust_remote_code": False,
            "tensor_parallel_size": 1,
            "dtype": self.model_dtype,
            "seed": self.seed,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "cpu_offload_gb": 0,
            "max_num_seqs": self.max_num_seqs,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "max_model_len": self.max_model_len,
            "block_size": self.block_size,
            "enable_prefix_caching": False,
            "enable_chunked_prefill": False,
            "attention_config": {
                "backend": self.int4_backend if direct_or_validation else "FLASH_ATTN",
                "flash_attn_version": 4,
            },
            "kv_cache_dtype": self.int4_cache_dtype if direct_or_validation else "bfloat16",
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
        # The formal BF16/INT4 comparison must use one graph policy.  The
        # packed runtime cannot be CUDA-graph captured, so force all three
        # modes eagerly instead of attributing graph replay to the cache type.
        kwargs["enforce_eager"] = True
        return kwargs


def _mapping(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise INT4ConfigError(f"{field} must be a mapping")
    return value


def _exact(value: object, expected: object, field: str) -> None:
    if value != expected:
        raise INT4ConfigError(f"{field} must be {expected!r}; found {value!r}")


def load_h100_int4_config(path: Path) -> H100INT4Config:
    raw = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}, "config")
    _exact(raw.get("schema_version"), 1, "schema_version")
    _exact(raw.get("experiment"), INT4_EXPERIMENT_ID, "experiment")
    model = _mapping(raw.get("model"), "model")
    runtime = _mapping(raw.get("runtime"), "runtime")
    attention = _mapping(raw.get("attention"), "attention")
    cache = _mapping(raw.get("cache"), "cache")
    generation = _mapping(raw.get("generation"), "generation")
    prompt = _mapping(raw.get("prompt"), "prompt")
    quality = _mapping(raw.get("quality"), "quality")
    humaneval = _mapping(raw.get("humaneval"), "humaneval")
    validation = _mapping(raw.get("validation"), "validation")
    measurement = _mapping(raw.get("measurement"), "measurement")
    storage = _mapping(raw.get("storage"), "storage")
    checks = (
        (model.get("source_repository"), FP8_SOURCE_REPOSITORY, "model.source_repository"),
        (
            model.get("execution_repository"),
            FP8_MODEL_REPOSITORY,
            "model.execution_repository",
        ),
        (model.get("execution_revision"), FP8_MODEL_REVISION, "model.execution_revision"),
        (model.get("report_artifact_equivalence_demonstrated"), False, "model.report_artifact_equivalence_demonstrated"),
        (runtime.get("engine"), "vllm", "runtime.engine"),
        (str(runtime.get("version")), VLLM_VERSION, "runtime.version"),
        (runtime.get("revision"), VLLM_REVISION, "runtime.revision"),
        (runtime.get("torch_version"), TORCH_VERSION, "runtime.torch_version"),
        (str(runtime.get("torch_cuda")), TORCH_CUDA_VERSION, "runtime.torch_cuda"),
        (runtime.get("cuda_architecture"), 90, "runtime.cuda_architecture"),
        (runtime.get("gpu_name_contains"), "H100", "runtime.gpu_name_contains"),
        (runtime.get("max_num_seqs"), 1, "runtime.max_num_seqs"),
        (runtime.get("max_num_batched_tokens"), 5120, "runtime.max_num_batched_tokens"),
        (runtime.get("max_model_len"), 5120, "runtime.max_model_len"),
        (runtime.get("block_size"), 16, "runtime.block_size"),
        (runtime.get("model_dtype"), "bfloat16", "runtime.model_dtype"),
        (runtime.get("cpu_offload_gb"), 0, "runtime.cpu_offload_gb"),
        (runtime.get("enable_prefix_caching"), False, "runtime.enable_prefix_caching"),
        (runtime.get("enable_chunked_prefill"), False, "runtime.enable_chunked_prefill"),
        (runtime.get("allow_preemption"), False, "runtime.allow_preemption"),
        (runtime.get("enforce_eager"), True, "runtime.enforce_eager"),
        (runtime.get("denoise_cuda_graph_replay"), False, "runtime.denoise_cuda_graph_replay"),
        (attention.get("baseline_backend"), "FLASH_ATTN", "attention.baseline_backend"),
        (attention.get("flash_attn_version"), 4, "attention.flash_attn_version"),
        (attention.get("int4_backend"), "CUSTOM", "attention.int4_backend"),
        (attention.get("int4_backend_class"), INT4_BACKEND_CLASS, "attention.int4_backend_class"),
        (attention.get("int4_cache_dtype"), INT4_CACHE_DTYPE, "attention.int4_cache_dtype"),
        (cache.get("group_size"), 256, "cache.group_size"),
        (cache.get("quantized_min"), -7, "cache.quantized_min"),
        (cache.get("quantized_max"), 7, "cache.quantized_max"),
        (cache.get("zero_point"), False, "cache.zero_point"),
        (cache.get("values_per_byte"), 2, "cache.values_per_byte"),
        (cache.get("scale_dtype"), "float16", "cache.scale_dtype"),
        (cache.get("max_groups"), 20, "cache.max_groups"),
        (generation.get("seed"), 42, "generation.seed"),
        (generation.get("batch_size"), 1, "generation.batch_size"),
        (generation.get("input_tokens"), 4096, "generation.input_tokens"),
        (generation.get("min_output_tokens"), 512, "generation.min_output_tokens"),
        (generation.get("max_output_tokens"), 1024, "generation.max_output_tokens"),
        (generation.get("canvas_length"), 256, "generation.canvas_length"),
        (generation.get("max_canvases"), 4, "generation.max_canvases"),
        (generation.get("max_denoising_steps"), 48, "generation.max_denoising_steps"),
        (generation.get("diffusion_sampler"), "entropy_bound", "generation.diffusion_sampler"),
        (generation.get("diffusion_entropy_bound"), 0.1, "generation.diffusion_entropy_bound"),
        (generation.get("confidence_threshold"), 0.005, "generation.confidence_threshold"),
        (generation.get("stability_threshold"), 1, "generation.stability_threshold"),
        (generation.get("t_min"), 0.4, "generation.t_min"),
        (generation.get("t_max"), 0.8, "generation.t_max"),
        (generation.get("honor_eos"), True, "generation.honor_eos"),
        (generation.get("eos_token_ids"), [1, 106, 50], "generation.eos_token_ids"),
        (prompt.get("dataset_repository"), PG19_REPOSITORY, "prompt.dataset_repository"),
        (prompt.get("dataset_revision"), PG19_REVISION, "prompt.dataset_revision"),
        (quality.get("dataset_repository"), GSM8K_REPOSITORY, "quality.dataset_repository"),
        (quality.get("dataset_revision"), GSM8K_REVISION, "quality.dataset_revision"),
        (quality.get("config"), "main", "quality.config"),
        (quality.get("split"), "test", "quality.split"),
        (quality.get("expected_examples"), 1319, "quality.expected_examples"),
        (quality.get("per_example_output"), True, "quality.per_example_output"),
        (humaneval.get("dataset_repository"), HUMANEVAL_REPOSITORY, "humaneval.dataset_repository"),
        (humaneval.get("dataset_revision"), HUMANEVAL_REVISION, "humaneval.dataset_revision"),
        (humaneval.get("split"), "test", "humaneval.split"),
        (humaneval.get("expected_examples"), 164, "humaneval.expected_examples"),
        (humaneval.get("per_example_output"), True, "humaneval.per_example_output"),
        (float(humaneval.get("execution_timeout_seconds", 0)), 5.0, "humaneval.execution_timeout_seconds"),
        (
            validation.get("payload_and_scales_match_python_reference"),
            "bit_identical",
            "validation.payload_and_scales_match_python_reference",
        ),
        (validation.get("reject_nan_or_inf"), True, "validation.reject_nan_or_inf"),
        (validation.get("required_layer_indices"), [14, 29], "validation.required_layer_indices"),
        (validation.get("required_kv_head"), 0, "validation.required_kv_head"),
        (storage.get("persistent_root"), "/workspace/dgkv-data", "storage.persistent_root"),
        (storage.get("hf_home"), "/workspace/dgkv-data/hf", "storage.hf_home"),
        (storage.get("artifact_root"), "/workspace/dgkv-data/artifacts", "storage.artifact_root"),
        (
            storage.get("model_dataset_and_result_location"),
            "network_volume",
            "storage.model_dataset_and_result_location",
        ),
    )
    for actual, expected, field in checks:
        _exact(actual, expected, field)
    utilization = float(runtime.get("gpu_memory_utilization", 0))
    if utilization != 0.85:
        raise INT4ConfigError("runtime.gpu_memory_utilization must be 0.85")
    formal_modes = tuple(str(mode) for mode in cache.get("formal_comparison_modes", ()))
    _exact(formal_modes, (CACHE_MODE_BF16, CACHE_MODE_DIRECT), "cache.formal_comparison_modes")
    _exact(cache.get("validation_mode"), CACHE_MODE_VALIDATE, "cache.validation_mode")
    order = tuple(str(mode) for mode in measurement.get("throughput_process_order", ()))
    _exact(order, THROUGHPUT_PROCESS_ORDER, "measurement.throughput_process_order")
    _exact(
        measurement.get("memory_token_capacities"),
        [1024, 16384, 65536, 131072],
        "measurement.memory_token_capacities",
    )
    prompt_lock = str(prompt.get("lock_file", "")).strip()
    if not prompt_lock:
        raise INT4ConfigError("prompt.lock_file must not be empty")
    return H100INT4Config(
        source_repository=str(model["source_repository"]),
        execution_repository=str(model["execution_repository"]),
        execution_revision=str(model["execution_revision"]),
        vllm_version=str(runtime["version"]),
        vllm_revision=str(runtime["revision"]),
        torch_version=str(runtime["torch_version"]),
        torch_cuda_version=str(runtime["torch_cuda"]),
        max_num_seqs=int(runtime["max_num_seqs"]),
        max_num_batched_tokens=int(runtime["max_num_batched_tokens"]),
        max_model_len=int(runtime["max_model_len"]),
        block_size=int(runtime["block_size"]),
        gpu_memory_utilization=utilization,
        model_dtype=str(runtime["model_dtype"]),
        int4_backend=str(attention["int4_backend"]),
        int4_backend_class=str(attention["int4_backend_class"]),
        int4_cache_dtype=str(attention["int4_cache_dtype"]),
        formal_comparison_modes=formal_modes,
        validation_mode=str(cache["validation_mode"]),
        max_groups=int(cache["max_groups"]),
        seed=int(generation["seed"]),
        input_tokens=int(generation["input_tokens"]),
        min_output_tokens=int(generation["min_output_tokens"]),
        max_output_tokens=int(generation["max_output_tokens"]),
        canvas_length=int(generation["canvas_length"]),
        max_canvases=int(generation["max_canvases"]),
        max_denoising_steps=int(generation["max_denoising_steps"]),
        diffusion_entropy_bound=float(generation["diffusion_entropy_bound"]),
        confidence_threshold=float(generation["confidence_threshold"]),
        stability_threshold=int(generation["stability_threshold"]),
        t_min=float(generation["t_min"]),
        t_max=float(generation["t_max"]),
        eos_token_ids=tuple(int(value) for value in generation["eos_token_ids"]),
        prompt_lock=prompt_lock,
        prompt_dataset_revision=str(prompt["dataset_revision"]),
        gsm8k_repository=str(quality["dataset_repository"]),
        gsm8k_revision=str(quality["dataset_revision"]),
        gsm8k_expected_examples=int(quality["expected_examples"]),
        humaneval_repository=str(humaneval["dataset_repository"]),
        humaneval_revision=str(humaneval["dataset_revision"]),
        humaneval_expected_examples=int(humaneval["expected_examples"]),
        humaneval_execution_timeout=float(humaneval["execution_timeout_seconds"]),
        memory_token_capacities=tuple(
            int(value) for value in measurement["memory_token_capacities"]
        ),
        dequant_rtol=float(validation["dequant_rtol"]),
        dequant_atol=float(validation["dequant_atol"]),
        direct_attention_rtol=float(validation["direct_attention_rtol"]),
        direct_attention_atol=float(validation["direct_attention_atol"]),
        lse_max_abs_error=float(validation["lse_max_abs_error"]),
        throughput_process_order=order,
    )
