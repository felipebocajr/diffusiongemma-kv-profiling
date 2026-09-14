#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

[[ -n "${DGKV_PERSISTENT_ROOT:-}" ]] || {
  echo "DGKV_PERSISTENT_ROOT must identify the mounted network volume" >&2
  exit 2
}
PERSISTENT_ROOT="$(realpath -e -- "${DGKV_PERSISTENT_ROOT}")"
[[ -d "${PERSISTENT_ROOT}" ]] || {
  echo "DGKV_PERSISTENT_ROOT must be an existing directory" >&2
  exit 2
}
[[ -n "${DGKV_IMAGE_REFERENCE:-}" ]] || {
  echo "DGKV_IMAGE_REFERENCE must contain the immutable image digest" >&2
  exit 2
}
[[ -n "${DGKV_SOURCE_COMMIT:-}" ]] || {
  echo "DGKV_SOURCE_COMMIT must contain the image source commit" >&2
  exit 2
}

export DGKV_PERSISTENT_ROOT="${PERSISTENT_ROOT}"
export HF_HOME="${HF_HOME:-${PERSISTENT_ROOT}/hf}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ "${1:-}" == "--resume" ]]; then
  [[ $# -ge 2 ]] || {
    echo "usage: $0 --resume ARTIFACT_ROOT [--stage STAGE ...]" >&2
    exit 2
  }
  ARTIFACT_ROOT="$2"
  shift 2
  if [[ $# -eq 0 ]]; then
    set -- --all
  fi
  exec python3 -m dgkv.int4_runtime.experiment \
    --resume \
    --artifact-root "${ARTIFACT_ROOT}" \
    "$@"
fi

exec python3 -m dgkv.int4_runtime.experiment "$@"
