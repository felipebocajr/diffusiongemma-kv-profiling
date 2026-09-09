"""Safe command construction for native executables built from the pinned llama.cpp fork."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .capture_io import atomic_write_text
from .config import ProfileConfig
from .constants import GGUF_FILENAME, MEMORY_CONTEXTS, THROUGHPUT_MEASUREMENT_ORDER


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
    if model.name != GGUF_FILENAME:
        raise NativeExecutionError(f"native experiment requires {GGUF_FILENAME}")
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
    cache_mode: str = "standard_f16",
) -> Path:
    native_binary = Path(native_binary)
    model = Path(model)
    output_root = Path(output_root)
    if not native_binary.is_file():
        raise NativeExecutionError(f"native memory inspector does not exist: {native_binary}")
    if not model.is_file():
        raise NativeExecutionError(f"GGUF model does not exist: {model}")
    if model.name != GGUF_FILENAME:
        raise NativeExecutionError(f"native experiment requires {GGUF_FILENAME}")
    report_name = (
        "memory_runtime_int4.json" if cache_mode == "int4_canvas256" else "memory_runtime.json"
    )
    report_path = output_root / "results" / report_name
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
        "--cache-mode",
        cache_mode,
        "--n-gpu-layers",
        "99",
    ]
    completed = subprocess.run(command, check=False)
    if completed.returncode:
        raise NativeExecutionError(
            f"native memory inspector failed with exit code {completed.returncode}"
        )
    return report_path


def run_quantize(
    native_binary: Path,
    model: Path,
    output_root: Path,
    config: ProfileConfig,
) -> Path:
    """Run two warmups and six independent measured processes in the fixed order."""
    native_binary = Path(native_binary)
    model = Path(model)
    output_root = Path(output_root)
    if not native_binary.is_file():
        raise NativeExecutionError(f"native quantization runner does not exist: {native_binary}")
    if not model.is_file():
        raise NativeExecutionError(f"GGUF model does not exist: {model}")
    if model.name != GGUF_FILENAME:
        raise NativeExecutionError(f"native experiment requires {GGUF_FILENAME}")
    protocol = (
        ("warmup", "standard_f16"),
        ("warmup", "int4_canvas256"),
        *(("measurement", mode) for mode in THROUGHPUT_MEASUREMENT_ORDER),
    )
    runs_root = output_root / "runs"
    if runs_root.exists() and any(runs_root.iterdir()):
        raise NativeExecutionError(f"refusing to overwrite existing quantization runs: {runs_root}")
    if (output_root.joinpath("failed").exists()):
        raise NativeExecutionError(
            f"refusing to mix a new protocol with prior failed attempts: {output_root / 'failed'}"
        )
    indexed = tuple(enumerate(protocol))
    pairs = (indexed[0:2], indexed[2:4], indexed[4:6], indexed[6:8])
    for pair_index, pair in enumerate(pairs):
        for attempt in range(1, 3):
            failed: tuple[str, int] | None = None
            for index, (kind, mode) in pair:
                run_id = f"{index:02d}_{kind}_{mode}"
                run_root = runs_root / run_id
                prompt_path = run_root / "raw" / "fixed_prompt.txt"
                atomic_write_text(prompt_path, config.prompt + "\n")
                command = [
                    str(native_binary),
                    "--model",
                    str(model),
                    "--prompt-file",
                    str(prompt_path),
                    "--output-dir",
                    str(run_root / "raw"),
                    "--result-file",
                    str(run_root / "run_summary.json"),
                    "--run-id",
                    run_id,
                    "--run-kind",
                    kind,
                    "--cache-mode",
                    mode,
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
                if kind == "warmup":
                    command.extend(["--attention-probe", "on"])
                completed = subprocess.run(command, check=False)
                if completed.returncode:
                    failed = (run_id, completed.returncode)
                    break
            if failed is None:
                break
            failed_root = output_root / "failed" / f"pair_{pair_index:02d}_attempt_{attempt:02d}"
            failed_root.mkdir(parents=True, exist_ok=True)
            for index, (kind, mode) in pair:
                run_id = f"{index:02d}_{kind}_{mode}"
                run_root = runs_root / run_id
                if run_root.exists():
                    run_root.rename(failed_root / run_id)
            if attempt == 2:
                raise NativeExecutionError(
                    f"native pair {pair_index} failed twice; last failure "
                    f"{failed[0]} exited with {failed[1]}"
                )
    return output_root
