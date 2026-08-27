"""Configuration loader for the native profiler command."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .constants import CANVAS_COUNT, CANVAS_LENGTH, FIXED_PROMPT, SEED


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


def _as_bool(value: object, field: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ConfigError(f"{field} must be a YAML boolean")


def load_profile_config(path: Path) -> ProfileConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    profile = raw.get("profile", raw)
    config = ProfileConfig(
        prompt=str(profile.get("prompt", FIXED_PROMPT)),
        seed=int(profile.get("seed", SEED)),
        canvas_count=int(profile.get("canvas_count", CANVAS_COUNT)),
        canvas_length=int(profile.get("canvas_length", CANVAS_LENGTH)),
        flash_attention=_as_bool(profile.get("flash_attention", True), "flash_attention"),
        kv_cache=str(profile.get("kv_cache", "on")),
        max_denoising_steps=int(profile.get("max_denoising_steps", 48)),
    )
    if config.canvas_count != CANVAS_COUNT or config.canvas_length != CANVAS_LENGTH:
        raise ConfigError("this experiment is fixed to four 256-token canvases")
    if not config.flash_attention or config.kv_cache != "on":
        raise ConfigError("persistent unquantized F16 KV requires Flash Attention and cache=on")
    if config.max_denoising_steps != 48:
        raise ConfigError("the experiment uses the official 48 Entropy-Bound maximum steps")
    return config
