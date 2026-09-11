#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
OUTPUT_ROOT="${DGKV_OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/h100_fp8_baseline}"

[[ -n "${DGKV_IMAGE_REFERENCE:-}" ]] || {
  echo "DGKV_IMAGE_REFERENCE must contain the verified immutable GHCR digest" >&2
  exit 2
}
[[ -n "${DGKV_SOURCE_COMMIT:-}" ]] || {
  echo "DGKV_SOURCE_COMMIT must contain the full image source commit" >&2
  exit 2
}

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
python3 -m dgkv.baseline \
  --config "${PROJECT_ROOT}/configs/h100_fp8_baseline.yaml" \
  --output-root "${OUTPUT_ROOT}"
