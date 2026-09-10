"""Record and validate the immutable GPU experiment environment."""

from __future__ import annotations

import csv
import os
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import Any

from .capture_io import atomic_write_json, sha256_file
from .constants import GGUF_SHA256

EXPECTED_GPU = "NVIDIA A100 80GB PCIe"
IMAGE_PATTERN = re.compile(
    r"^ghcr\.io/felipebocajr/diffusiongemma-kv-profiling@sha256:[0-9a-f]{64}$"
)
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")


class EnvironmentError(RuntimeError):
    """Raised when the future Pod does not match the fixed experiment environment."""


def _command_text(command: list[str]) -> str:
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise EnvironmentError(f"environment command failed: {command[0]}") from error
    return result.stdout.strip()


def _ram_bytes() -> int:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) * 1024
    raise EnvironmentError("unable to read MemTotal from /proc/meminfo")


def write_environment_manifest(
    model_path: Path,
    output_root: Path,
    image_reference: str | None = None,
    source_commit: str | None = None,
) -> Path:
    """Validate the A100/model/image checkpoint and write a non-secret JSON manifest."""
    model_path = Path(model_path).resolve()
    if not model_path.is_file():
        raise EnvironmentError(f"model does not exist: {model_path}")
    image_reference = image_reference or os.environ.get("DGKV_IMAGE_REFERENCE", "")
    if not IMAGE_PATTERN.fullmatch(image_reference):
        raise EnvironmentError("DGKV_IMAGE_REFERENCE must be the verified immutable GHCR digest")
    source_commit = source_commit or os.environ.get("DGKV_SOURCE_COMMIT", "")
    if not COMMIT_PATTERN.fullmatch(source_commit):
        raise EnvironmentError("DGKV_SOURCE_COMMIT must be the full 40-character image commit")

    model_sha256 = sha256_file(model_path)
    if model_sha256 != GGUF_SHA256:
        raise EnvironmentError(
            f"model SHA-256 mismatch: expected {GGUF_SHA256}, got {model_sha256}"
        )

    gpu_text = _command_text(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    gpu_rows = list(csv.reader(StringIO(gpu_text)))
    if len(gpu_rows) != 1 or len(gpu_rows[0]) != 3:
        raise EnvironmentError("exactly one NVIDIA GPU must be visible")
    gpu_name, memory_mib, driver = (value.strip() for value in gpu_rows[0])
    if gpu_name != EXPECTED_GPU:
        raise EnvironmentError(f"expected {EXPECTED_GPU}; found {gpu_name}")

    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise EnvironmentError("PyTorch must expose exactly one CUDA GPU")
    torch_gpu_name = torch.cuda.get_device_name(0)
    if torch_gpu_name != EXPECTED_GPU:
        raise EnvironmentError(f"PyTorch expected {EXPECTED_GPU}; found {torch_gpu_name}")

    payload: dict[str, Any] = {
        "schema_version": 1,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "image_reference": image_reference,
        "source_commit": source_commit,
        "gpu": {
            "count": 1,
            "name": gpu_name,
            "memory_total_mib": int(memory_mib),
            "driver_version": driver,
        },
        "host": {
            "logical_vcpus": int(_command_text(["nproc"])),
            "ram_bytes": _ram_bytes(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
        },
        "runtime": {
            "torch": str(torch.__version__),
            "torch_cuda": str(torch.version.cuda),
        },
        "model": {
            "path": str(model_path),
            "bytes": model_path.stat().st_size,
            "sha256": model_sha256,
        },
    }
    destination = Path(output_root).resolve() / "results" / "environment_manifest.json"
    atomic_write_json(destination, payload)
    return destination
