#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "usage: $0 HOST PORT SSH_KEY REMOTE_ARCHIVE [DESTINATION_DIR]" >&2
  exit 2
fi

HOST="$1"
PORT="$2"
SSH_KEY="$3"
REMOTE_ARCHIVE="$4"
DESTINATION_DIR="${5:-${PROJECT_ROOT}/artifacts}"

"${SCRIPT_DIR}/fetch_from_pod.sh" \
  "${HOST}" "${PORT}" "${SSH_KEY}" "${REMOTE_ARCHIVE}" "${DESTINATION_DIR}"

ARCHIVE_PATH="${DESTINATION_DIR}/$(basename -- "${REMOTE_ARCHIVE}")"
if [[ "${ARCHIVE_PATH}" == *.tar.zst ]] && {
  ! command -v zstd >/dev/null 2>&1 || ! tar --help 2>/dev/null | grep -q -- '--zstd'
}; then
  echo "extracting .tar.zst requires both zstd and tar --zstd support" >&2
  exit 2
fi
VERIFY_ROOT="$(mktemp -d "${DESTINATION_DIR}/.h100-artifact-verify.XXXXXX")"
trap 'rm -rf -- "${VERIFY_ROOT}"' EXIT

case "${ARCHIVE_PATH}" in
  *.tar.zst) tar --zstd -C "${VERIFY_ROOT}" -xf "${ARCHIVE_PATH}" ;;
  *.tar.gz|*.tgz) tar -C "${VERIFY_ROOT}" -xzf "${ARCHIVE_PATH}" ;;
  *)
    echo "REMOTE_ARCHIVE must end in .tar.zst, .tar.gz, or .tgz" >&2
    exit 2
    ;;
esac

mapfile -t EXTRACTED_ROOTS < <(find "${VERIFY_ROOT}" -mindepth 1 -maxdepth 1 -type d -print)
[[ "${#EXTRACTED_ROOTS[@]}" -eq 1 ]] || {
  echo "archive must contain exactly one artifact-root directory" >&2
  exit 2
}

PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" \
  python3 - "${EXTRACTED_ROOTS[0]}" <<'PY'
from pathlib import Path
import sys

from dgkv.integrity import verify_finalized_h100_int4_artifact

verify_finalized_h100_int4_artifact(Path(sys.argv[1]))
PY

printf 'Verified archive and extracted artifact: %s\n' "${ARCHIVE_PATH}"
