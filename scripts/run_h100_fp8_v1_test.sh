#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"

[[ -n "${DGKV_PERSISTENT_ROOT:-}" ]] || {
  echo "DGKV_PERSISTENT_ROOT must identify the mounted persistent volume" >&2
  exit 2
}
PERSISTENT_ROOT="$(realpath -e -- "${DGKV_PERSISTENT_ROOT}")"
[[ -d "${PERSISTENT_ROOT}" ]] || {
  echo "DGKV_PERSISTENT_ROOT must be an existing directory" >&2
  exit 2
}
export DGKV_PERSISTENT_ROOT="${PERSISTENT_ROOT}"
export HF_HOME="${HF_HOME:-${PERSISTENT_ROOT}/hf}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
OUTPUT_ROOT="${DGKV_OUTPUT_ROOT:-${PERSISTENT_ROOT}/artifacts/h100-fp8-v1-test-${RUN_ID}}"

[[ -n "${DGKV_IMAGE_REFERENCE:-}" ]] || {
  echo "DGKV_IMAGE_REFERENCE must be the immutable image digest" >&2
  exit 2
}
[[ -n "${DGKV_SOURCE_COMMIT:-}" ]] || {
  echo "DGKV_SOURCE_COMMIT must be the 40-character source commit" >&2
  exit 2
}
[[ ! -e "${OUTPUT_ROOT}" ]] || {
  echo "refusing to overwrite existing v1-test artifact: ${OUTPUT_ROOT}" >&2
  exit 2
}

case "$(realpath -m -- "${OUTPUT_ROOT}")" in
  "${PERSISTENT_ROOT}"/artifacts/*) ;;
  *)
    echo "DGKV_OUTPUT_ROOT must be below ${PERSISTENT_ROOT}/artifacts" >&2
    exit 2
    ;;
esac

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
python3 -m dgkv.v1_test_benchmark \
  --config "${PROJECT_ROOT}/configs/h100_fp8_v1_test.yaml" \
  --output-root "${OUTPUT_ROOT}" \
  "$@"
