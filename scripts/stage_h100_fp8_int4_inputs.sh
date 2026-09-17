#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

CONFIG_PATH="${PROJECT_ROOT}/configs/h100_fp8_int4.yaml"
PERSISTENT_ROOT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "--config requires a path" >&2; exit 2; }
      CONFIG_PATH="$2"
      shift 2
      ;;
    --persistent-root)
      [[ $# -ge 2 ]] || { echo "--persistent-root requires a path" >&2; exit 2; }
      PERSISTENT_ROOT="$2"
      shift 2
      ;;
    --help|-h)
      echo "usage: DGKV_INPUT_STAGING_AUTHORIZED=1 $0 --config CONFIG --persistent-root PERSISTENT_ROOT" >&2
      exit 0
      ;;
    *)
      echo "usage: DGKV_INPUT_STAGING_AUTHORIZED=1 $0 --config CONFIG --persistent-root PERSISTENT_ROOT" >&2
      exit 2
      ;;
  esac
done
[[ -n "${PERSISTENT_ROOT}" ]] || {
  echo "--persistent-root is required" >&2
  exit 2
}
CONFIG_PATH="$(realpath -e -- "${CONFIG_PATH}")"
PERSISTENT_ROOT="$(realpath -e -- "${PERSISTENT_ROOT}")"
[[ -d "${PERSISTENT_ROOT}" ]] || {
  echo "PERSISTENT_ROOT must be an existing directory" >&2
  exit 2
}

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec python3 -m dgkv.int4_runtime.input_stage \
  --config "${CONFIG_PATH}" \
  --persistent-root "${PERSISTENT_ROOT}"
