#!/usr/bin/env bash
set -Eeuo pipefail

OUTPUT_ROOT="${1:-${DGKV_OUTPUT_ROOT:-/workspace/diffusiongemma-kv-profiling/outputs}}"
ARCHIVE_DIR="${DGKV_ARTIFACT_DIR:-$(dirname -- "${OUTPUT_ROOT}")/artifacts}"
RUN_ID="${DGKV_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "${ARCHIVE_DIR}"

dgkv verify --output-root "${OUTPUT_ROOT}"
if tar --help 2>/dev/null | grep -q -- '--zstd' && command -v zstd >/dev/null 2>&1; then
  ARCHIVE="${ARCHIVE_DIR}/diffusiongemma-kv-profiling-${RUN_ID}.tar.zst"
  tar --zstd -C "$(dirname -- "${OUTPUT_ROOT}")" -cf "${ARCHIVE}" "$(basename -- "${OUTPUT_ROOT}")"
else
  ARCHIVE="${ARCHIVE_DIR}/diffusiongemma-kv-profiling-${RUN_ID}.tar.gz"
  tar -C "$(dirname -- "${OUTPUT_ROOT}")" -czf "${ARCHIVE}" "$(basename -- "${OUTPUT_ROOT}")"
fi
(cd "${ARCHIVE_DIR}" && sha256sum "$(basename -- "${ARCHIVE}")") | tee "${ARCHIVE}.sha256"
printf 'Created %s\n' "${ARCHIVE}"
