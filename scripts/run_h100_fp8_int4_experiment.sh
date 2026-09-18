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
[[ "$PERSISTENT_ROOT" == "/workspace/dgkv-data" ]] || {
  echo "DGKV_PERSISTENT_ROOT must resolve to /workspace/dgkv-data for this H100 release" >&2
  exit 2
}
command -v findmnt >/dev/null 2>&1 || {
  echo "findmnt is required to verify DGKV_PERSISTENT_ROOT" >&2
  exit 2
}
MOUNT_TARGET="$(findmnt -n -T "${PERSISTENT_ROOT}" -o TARGET | head -n 1)"
MOUNT_FSTYPE="$(findmnt -n -T "${PERSISTENT_ROOT}" -o FSTYPE | head -n 1)"
[[ -n "${MOUNT_TARGET}" && "${MOUNT_TARGET}" != "/" ]] || {
  echo "DGKV_PERSISTENT_ROOT is not below a dedicated persistent mount" >&2
  exit 2
}
case "${MOUNT_FSTYPE}" in
  ""|overlay|rootfs|tmpfs)
    echo "DGKV_PERSISTENT_ROOT resolves to non-persistent filesystem ${MOUNT_FSTYPE:-unknown}" >&2
    exit 2
    ;;
esac
[[ -n "${DGKV_IMAGE_REFERENCE:-}" ]] || {
  echo "DGKV_IMAGE_REFERENCE must contain the immutable image digest" >&2
  exit 2
}
[[ -n "${DGKV_SOURCE_COMMIT:-}" ]] || {
  echo "DGKV_SOURCE_COMMIT must contain the image source commit" >&2
  exit 2
}

[[ "$DGKV_IMAGE_REFERENCE" =~ ^ghcr\.io/felipebocajr/diffusiongemma-kv-profiling@sha256:[0-9a-f]{64}$ ]] || {
  echo "DGKV_IMAGE_REFERENCE must be an immutable GHCR digest" >&2
  exit 2
}
[[ "$DGKV_SOURCE_COMMIT" =~ ^[0-9a-f]{40}$ ]] || {
  echo "DGKV_SOURCE_COMMIT must be a full 40-character commit" >&2
  exit 2
}
export DGKV_PERSISTENT_ROOT="${PERSISTENT_ROOT}"
HF_HOME="$(realpath -m -- "${HF_HOME:-${PERSISTENT_ROOT}/hf}")"
[[ "${HF_HOME}" == "${PERSISTENT_ROOT}/hf" ]] || {
  echo "HF_HOME must equal DGKV_PERSISTENT_ROOT/hf for staged H100 inputs" >&2
  exit 2
}
export HF_HOME
HF_CACHE="$(realpath -m -- "$HF_HOME/hub")"
[[ "$HF_CACHE" == "$HF_HOME/hub" ]] || {
  echo "HF cache must equal HF_HOME/hub for staged H100 inputs" >&2
  exit 2
}
HF_MOUNT_TARGET="$(findmnt -n -T "${HF_HOME}" -o TARGET | head -n 1)"
HF_MOUNT_FSTYPE="$(findmnt -n -T "${HF_HOME}" -o FSTYPE | head -n 1)"
[[ -n "${HF_MOUNT_TARGET}" && "${HF_MOUNT_TARGET}" != "/" ]] || {
  echo "HF_HOME is not below a dedicated persistent mount" >&2
  exit 2
}
case "${HF_MOUNT_FSTYPE}" in
  ""|overlay|rootfs|tmpfs)
    echo "HF_HOME resolves to non-persistent filesystem ${HF_MOUNT_FSTYPE:-unknown}" >&2
    exit 2
    ;;
esac
HF_CACHE_MOUNT_TARGET="$(findmnt -n -T "$HF_CACHE" -o TARGET | head -n 1)"
HF_CACHE_MOUNT_FSTYPE="$(findmnt -n -T "$HF_CACHE" -o FSTYPE | head -n 1)"
[[ -n "$HF_CACHE_MOUNT_TARGET" && "$HF_CACHE_MOUNT_TARGET" != "/" ]] || {
  echo "HF cache is not below a dedicated persistent mount" >&2
  exit 2
}
case "$HF_CACHE_MOUNT_FSTYPE" in
  ""|overlay|rootfs|tmpfs)
    echo "HF cache resolves to a non-persistent filesystem" >&2
    exit 2
    ;;
esac
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_CACHE="${HF_HOME}/hub"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

# Fail before model/input loading if the installed image no longer satisfies
# the exact pinned vLLM/DGKV profiler contract. Keep the latest audit on the
# network volume so a disconnected SSH session does not erase the evidence.
RELEASE_AUDIT_ROOT="${PERSISTENT_ROOT}/artifacts/release-audits"
install -d -m 0755 "${RELEASE_AUDIT_ROOT}"
python3 -m dgkv.int4_runtime.release_audit \
  --config "${PROJECT_ROOT}/configs/h100_fp8_int4.yaml" \
  --output "${RELEASE_AUDIT_ROOT}/${DGKV_SOURCE_COMMIT}.json"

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
