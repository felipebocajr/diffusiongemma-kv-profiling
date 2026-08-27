#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="${DGKV_WORKSPACE:-/workspace/diffusiongemma-kv-profiling}"
VENV_DIR="${DGKV_VENV:-${WORKSPACE_ROOT}/venv}"
PYTHON_BIN="${DGKV_PYTHON:-python3.12}"

mkdir -p "${WORKSPACE_ROOT}" "${WORKSPACE_ROOT}/outputs" "${WORKSPACE_ROOT}/cache/huggingface"
export HF_HOME="${HF_HOME:-${WORKSPACE_ROOT}/cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${WORKSPACE_ROOT}/cache/uv}"

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --disable-pip-version-check --no-cache-dir 'uv==0.11.7'
fi

# Reuse the CUDA-enabled PyTorch bundled by the RunPod base image.  A plain
# venv would hide it and cause the GPU validation to fail (or force a second,
# multi-gigabyte PyTorch download).
uv venv --clear --system-site-packages --python "${PYTHON_BIN}" "${VENV_DIR}"
export VIRTUAL_ENV="${VENV_DIR}"
export PATH="${VENV_DIR}/bin:${PATH}"
uv sync --project "${PROJECT_ROOT}" --active --python "${PYTHON_BIN}" --extra dev --extra notebook

cat <<EOF
Environment prepared. The next explicit commands are:
  ${PROJECT_ROOT}/scripts/doctor.sh
  ${PROJECT_ROOT}/scripts/build_native.sh
  ${PROJECT_ROOT}/scripts/download_model.sh
  ${PROJECT_ROOT}/scripts/run_experiments.sh
EOF
