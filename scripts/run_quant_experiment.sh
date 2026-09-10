#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="${DGKV_WORKSPACE:-/workspace/diffusiongemma-kv-profiling}"
MODEL_PATH="${DGKV_MODEL_PATH:-${WORKSPACE_ROOT}/models/diffusiongemma-26B-A4B-it-Q8_0.gguf}"
NATIVE_BUILD="${DGKV_NATIVE_BUILD:-/opt/dgkv/native/build-dgkv}"
OUTPUT_ROOT="${DGKV_OUTPUT_ROOT:-${WORKSPACE_ROOT}/outputs/quantization}"

PROFILE_BIN="${NATIVE_BUILD}/bin/llama-dgkv-profiler"
MEMORY_BIN="${NATIVE_BUILD}/bin/llama-dgkv-memory"

[[ -x "${PROFILE_BIN}" ]] || { echo "Missing profiler: ${PROFILE_BIN}" >&2; exit 2; }
[[ -x "${MEMORY_BIN}" ]] || { echo "Missing memory inspector: ${MEMORY_BIN}" >&2; exit 2; }
[[ -f "${MODEL_PATH}" ]] || { echo "Missing model: ${MODEL_PATH}" >&2; exit 2; }

"${SCRIPT_DIR}/doctor.sh"
dgkv environment --model "${MODEL_PATH}" --output-root "${OUTPUT_ROOT}"
dgkv quantize --config "${PROJECT_ROOT}/configs/profile.yaml" \
  --native-bin "${PROFILE_BIN}" --model "${MODEL_PATH}" --output-root "${OUTPUT_ROOT}"
dgkv memory --cache-mode int4_canvas256 --native-bin "${MEMORY_BIN}" \
  --model "${MODEL_PATH}" --output-root "${OUTPUT_ROOT}" \
  --f16-baseline "${PROJECT_ROOT}/references/memory_runtime_f16_20260827.json"
dgkv verify --output-root "${OUTPUT_ROOT}"

"${SCRIPT_DIR}/package_results.sh" "${OUTPUT_ROOT}"
