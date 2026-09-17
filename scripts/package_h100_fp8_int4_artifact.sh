#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

validate_persistent_mount() {
  local target="$1"
  local label="$2"
  command -v findmnt >/dev/null 2>&1 || {
    echo "findmnt is required to verify $label" >&2
    exit 2
  }
  local mount_target
  local mount_fstype
  mount_target="$(findmnt -n -T "$target" -o TARGET | head -n 1)"
  mount_fstype="$(findmnt -n -T "$target" -o FSTYPE | head -n 1)"
  [[ -n "$mount_target" && "$mount_target" != "/" ]] || {
    echo "$label is not below a dedicated persistent mount" >&2
    exit 2
  }
  case "$mount_fstype" in
    ""|overlay|rootfs|tmpfs)
      echo "$label resolves to a non-persistent filesystem" >&2
      exit 2
      ;;
  esac
}

if [[ $# -ne 1 ]]; then
  echo "usage: $0 ARTIFACT_ROOT" >&2
  exit 2
fi

ARTIFACT_ROOT="$(realpath -e -- "$1")"
[[ -d "${ARTIFACT_ROOT}" ]] || {
  echo "ARTIFACT_ROOT must be an existing directory" >&2
  exit 2
}
[[ -n "${DGKV_PERSISTENT_ROOT:-}" ]] || {
  echo "DGKV_PERSISTENT_ROOT must identify the mounted network volume" >&2
  exit 2
}
PERSISTENT_ROOT="$(realpath -e -- "${DGKV_PERSISTENT_ROOT}")"
[[ "${PERSISTENT_ROOT}" == "/workspace/dgkv-data" ]] || {
  echo "DGKV_PERSISTENT_ROOT must resolve to /workspace/dgkv-data for this H100 release" >&2
  exit 2
}
validate_persistent_mount "$PERSISTENT_ROOT" "DGKV_PERSISTENT_ROOT"
case "${ARTIFACT_ROOT}" in
  "${PERSISTENT_ROOT}"/artifacts/*) ;;
  *)
    echo "ARTIFACT_ROOT must be below DGKV_PERSISTENT_ROOT/artifacts" >&2
    exit 2
    ;;
esac

validate_persistent_mount "$ARTIFACT_ROOT" "ARTIFACT_ROOT"

PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" \
  python3 - "${ARTIFACT_ROOT}" <<'PY'
from pathlib import Path
import sys

from dgkv.integrity import verify_finalized_h100_int4_artifact

root = Path(sys.argv[1])
verify_finalized_h100_int4_artifact(root)
PY

ARCHIVE_DIR="$(realpath -m -- "${DGKV_ARCHIVE_DIR:-$(dirname -- "${ARTIFACT_ROOT}")/archives}")"
case "${ARCHIVE_DIR}" in
  "${PERSISTENT_ROOT}"|"${PERSISTENT_ROOT}"/*) ;;
  *)
    echo "DGKV_ARCHIVE_DIR must stay below DGKV_PERSISTENT_ROOT" >&2
    exit 2
    ;;
esac
case "${ARCHIVE_DIR}" in
  "${ARTIFACT_ROOT}"|"${ARTIFACT_ROOT}"/*)
    echo "DGKV_ARCHIVE_DIR must not be inside the immutable artifact root" >&2
    exit 2
    ;;
esac
ARCHIVE_MOUNT_PROBE="$ARCHIVE_DIR"
while [[ ! -e "$ARCHIVE_MOUNT_PROBE" ]]; do
  ARCHIVE_MOUNT_PROBE="$(dirname -- "$ARCHIVE_MOUNT_PROBE")"
done
validate_persistent_mount "$ARCHIVE_MOUNT_PROBE" "DGKV_ARCHIVE_DIR"
mkdir -p "${ARCHIVE_DIR}"
validate_persistent_mount "$ARCHIVE_DIR" "DGKV_ARCHIVE_DIR"
NAME="$(basename -- "${ARTIFACT_ROOT}")"
if tar --help 2>/dev/null | grep -q -- '--zstd' && command -v zstd >/dev/null 2>&1; then
  ARCHIVE="${ARCHIVE_DIR}/${NAME}.tar.zst"
  tar --zstd -C "$(dirname -- "${ARTIFACT_ROOT}")" -cf "${ARCHIVE}" "${NAME}"
else
  ARCHIVE="${ARCHIVE_DIR}/${NAME}.tar.gz"
  tar -C "$(dirname -- "${ARTIFACT_ROOT}")" -czf "${ARCHIVE}" "${NAME}"
fi
(cd "${ARCHIVE_DIR}" && sha256sum "$(basename -- "${ARCHIVE}")") > "${ARCHIVE}.sha256"
printf 'Created %s\n' "${ARCHIVE}"
