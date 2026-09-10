#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "Usage: $0 HOST PORT SSH_KEY REMOTE_ARCHIVE [DESTINATION_DIR]" >&2
  exit 2
fi

HOST="$1"
PORT="$2"
SSH_KEY="$3"
REMOTE_ARCHIVE="$4"
DESTINATION_DIR="${5:-$PWD/artifacts}"

[[ "${PORT}" =~ ^[0-9]+$ ]] || { echo "PORT must be numeric" >&2; exit 2; }
[[ -f "${SSH_KEY}" ]] || { echo "SSH key does not exist: ${SSH_KEY}" >&2; exit 2; }
[[ "${REMOTE_ARCHIVE}" = /* ]] || { echo "REMOTE_ARCHIVE must be an absolute path" >&2; exit 2; }
mkdir -p "${DESTINATION_DIR}"

SSH_OPTIONS=(-i "${SSH_KEY}" -p "${PORT}" -o StrictHostKeyChecking=accept-new)
SCP_OPTIONS=(-i "${SSH_KEY}" -P "${PORT}" -o StrictHostKeyChecking=accept-new)
if command -v rsync >/dev/null 2>&1; then
  rsync --archive --partial --append-verify -e "ssh ${SSH_OPTIONS[*]}" \
    "root@${HOST}:${REMOTE_ARCHIVE}" "${DESTINATION_DIR}/"
else
  scp "${SCP_OPTIONS[@]}" "root@${HOST}:${REMOTE_ARCHIVE}" "${DESTINATION_DIR}/"
fi

ARCHIVE_PATH="${DESTINATION_DIR}/$(basename -- "${REMOTE_ARCHIVE}")"
scp "${SCP_OPTIONS[@]}" "root@${HOST}:${REMOTE_ARCHIVE}.sha256" "${DESTINATION_DIR}/"
(cd "${DESTINATION_DIR}" && sha256sum -c "$(basename -- "${REMOTE_ARCHIVE}").sha256")
printf 'Verified %s\n' "${ARCHIVE_PATH}"
