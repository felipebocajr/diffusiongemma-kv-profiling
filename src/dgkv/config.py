"""Configuration loader for the native profiler command."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .constants import (
    CACHE_MODES,
    CANVAS_COUNT,
    CANVAS_LENGTH,
    FIXED_PROMPT,
    GGUF_FILENAME,
    HF_REPOSITORY,
    HF_REVISION,
    LLAMA_CPP_REPOSITORY,
    LLAMA_CPP_REVISION,
    QUANT_GROUP_SIZE,
    SEED,
)


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ProfileConfig:
    prompt: str
    seed: int
    canvas_count: int
    canvas_length: int
    flash_attention: bool
    kv_cache: str
    max_denoising_steps: int
    quant_group_size: int
    cache_modes: tuple[str, ...]


def _as_bool(value: object, field: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ConfigError(f"{field} must be a YAML boolean")


def load_profile_config(path: Path) -> ProfileConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    profile = raw.get("profile", raw)
    quantization = raw.get("quantization", {})
    model = raw.get("model", {})
    runtime = raw.get("runtime", {})
    config = ProfileConfig(
        prompt=str(profile.get("prompt", FIXED_PROMPT)),
        seed=int(profile.get("seed", SEED)),
        canvas_count=int(profile.get("canvas_count", CANVAS_COUNT)),
        canvas_length=int(profile.get("canvas_length", CANVAS_LENGTH)),
        flash_attention=_as_bool(profile.get("flash_attention", True), "flash_attention"),
        kv_cache=str(profile.get("kv_cache", "on")),
        max_denoising_steps=int(profile.get("max_denoising_steps", 48)),
        quant_group_size=int(quantization.get("group_size", QUANT_GROUP_SIZE)),
        cache_modes=tuple(str(mode) for mode in quantization.get("cache_modes", CACHE_MODES)),
    )
    if config.canvas_count != CANVAS_COUNT or config.canvas_length != CANVAS_LENGTH:
        raise ConfigError("this experiment is fixed to four 256-token canvases")
    if config.prompt != FIXED_PROMPT or config.seed != SEED:
        raise ConfigError("the experiment requires the versioned prompt and seed 42")
    if not config.flash_attention or config.kv_cache != "on":
        raise ConfigError("persistent unquantized F16 KV requires Flash Attention and cache=on")
    if config.max_denoising_steps != 48:
        raise ConfigError("the experiment uses the official 48 Entropy-Bound maximum steps")
    if config.quant_group_size != QUANT_GROUP_SIZE:
        raise ConfigError("INT4_CANVAS256 requires group_size=256")
    if config.cache_modes != CACHE_MODES:
        raise ConfigError("cache modes must be STANDARD_F16 followed by INT4_CANVAS256")
    expected_model = (HF_REPOSITORY, HF_REVISION, GGUF_FILENAME)
    observed_model = (
        str(model.get("repository", "")),
        str(model.get("revision", "")),
        str(model.get("filename", "")),
    )
    if observed_model != expected_model:
        raise ConfigError("model repository, revision, and Q8_0 filename must remain pinned")
    expected_runtime = (LLAMA_CPP_REPOSITORY, LLAMA_CPP_REVISION, 80, True)
    observed_runtime = (
        str(runtime.get("llama_cpp_repository", "")),
        str(runtime.get("llama_cpp_revision", "")),
        int(runtime.get("cuda_architecture", -1)),
        runtime.get("single_gpu"),
    )
    if observed_runtime != expected_runtime:
        raise ConfigError("llama.cpp revision, sm_80 target, and single-GPU mode must remain pinned")
    return config
