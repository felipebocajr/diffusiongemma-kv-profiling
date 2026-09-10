#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

command -v python >/dev/null || { echo "python is unavailable" >&2; exit 2; }
command -v cmake >/dev/null || { echo "cmake is unavailable" >&2; exit 2; }
command -v git >/dev/null || { echo "git is unavailable" >&2; exit 2; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi is unavailable" >&2; exit 2; }

python - "${PROJECT_ROOT}" <<'PY'
from __future__ import annotations

import sys
from pathlib import Path

import torch

if sys.version_info[:2] not in {(3, 11), (3, 12)}:
    raise SystemExit(
        f"Python 3.11 or 3.12 is required; found {sys.version.split()[0]}"
    )
if not torch.cuda.is_available():
    raise SystemExit("PyTorch CUDA is unavailable")
if torch.cuda.device_count() != 1:
    raise SystemExit(f"exactly one GPU is required; found {torch.cuda.device_count()}")
gpu_name = torch.cuda.get_device_name(0)
if gpu_name != "NVIDIA A100 80GB PCIe":
    raise SystemExit(f"exactly NVIDIA A100 80GB PCIe is required; found {gpu_name}")

root = Path(sys.argv[1])
if not any((root / "patches").glob("*.patch")):
    raise SystemExit("no native patch is present")
print(f"python={sys.version.split()[0]}")
print(f"torch={torch.__version__}")
print(f"cuda={torch.version.cuda}")
print(f"gpu={gpu_name}")
PY

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
printf 'vcpus=%s\n' "$(nproc)"
awk '/MemTotal/ { printf "ram_kib=%s\n", $2 }' /proc/meminfo
cmake --version | head -n 1
git -C "${PROJECT_ROOT}" rev-parse --short HEAD 2>/dev/null || true
printf 'DGKV doctor passed\n'
