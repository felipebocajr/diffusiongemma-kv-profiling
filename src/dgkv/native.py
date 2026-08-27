"""Safe command construction for native executables built from the pinned llama.cpp fork."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .capture_io import atomic_write_text
from .config import ProfileConfig
from .constants import MEMORY_CONTEXTS


class NativeExecutionError(RuntimeError):
    pass


def run_profile(
    native_binary: Path,
    model: Path,
    output_root: Path,
    config: ProfileConfig,
) -> None:
    """Run the native profiler only when an explicit CLI command requests it."""
    native_binary = Path(native_binary)
    model = Path(model)
    output_root = Path(output_root)
    if not native_binary.is_file():
        raise NativeExecutionError(f"native profiler does not exist: {native_binary}")
    if not model.is_file():
        raise NativeExecutionError(f"GGUF model does not exist: {model}")
    prompt_path = output_root / "raw" / "fixed_prompt.txt"
    atomic_write_text(prompt_path, config.prompt + "\n")
    command = [
        str(native_binary),
        "--model",
        str(model),
        "--prompt-file",
        str(prompt_path),
        "--output-dir",
        str(output_root / "raw"),
        "--seed",
        str(config.seed),
        "--canvas-count",
        str(config.canvas_count),
        "--canvas-length",
        str(config.canvas_length),
        "--flash-attn",
        "on",
        "--kv-cache",
        "on",
        "--max-denoising-steps",
        str(config.max_denoising_steps),
        "--n-gpu-layers",
        "99",
    ]
    completed = subprocess.run(command, check=False)
    if completed.returncode:
        raise NativeExecutionError(f"native profiler failed with exit code {completed.returncode}")


def run_memory(
    native_binary: Path,
    model: Path,
    output_root: Path,
) -> Path:
    native_binary = Path(native_binary)
    model = Path(model)
    output_root = Path(output_root)
    if not native_binary.is_file():
        raise NativeExecutionError(f"native memory inspector does not exist: {native_binary}")
    if not model.is_file():
        raise NativeExecutionError(f"GGUF model does not exist: {model}")
    report_path = output_root / "results" / "memory_runtime.json"
    command = [
        str(native_binary),
        "--model",
        str(model),
        "--output",
        str(report_path),
        "--contexts",
        ",".join(str(value) for value in MEMORY_CONTEXTS.values()),
        "--flash-attn",
        "on",
        "--n-gpu-layers",
        "99",
    ]
    completed = subprocess.run(command, check=False)
    if completed.returncode:
        raise NativeExecutionError(
            f"native memory inspector failed with exit code {completed.returncode}"
        )
    return report_path
