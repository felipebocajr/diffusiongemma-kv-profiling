#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="${DGKV_WORKSPACE:-/workspace/diffusiongemma-kv-profiling}"
MODEL_ROOT="${DGKV_MODEL_ROOT:-${WORKSPACE_ROOT}/models}"
CONFIG_PATH="${PROJECT_ROOT}/configs/profile.yaml"

if command -v hf >/dev/null 2>&1; then
  HF_CLI=(hf)
elif command -v huggingface-cli >/dev/null 2>&1; then
  # huggingface-hub releases before the `hf` rename expose this compatible
  # command instead.
  HF_CLI=(huggingface-cli)
else
  echo "A Hugging Face download CLI is required. Install huggingface-hub first." >&2
  exit 2
fi

readarray -t MODEL_INFO < <(python - "${CONFIG_PATH}" <<'PY'
import sys
import yaml
with open(sys.argv[1], encoding="utf-8") as handle:
    model = yaml.safe_load(handle)["model"]
print(model["repository"])
print(model["revision"])
print(model["filename"])
print(model["sha256"])
PY
)

REPOSITORY="${MODEL_INFO[0]}"
REVISION="${MODEL_INFO[1]}"
FILENAME="${MODEL_INFO[2]}"
EXPECTED_SHA256="${MODEL_INFO[3]}"
mkdir -p "${MODEL_ROOT}"

"${HF_CLI[@]}" download "${REPOSITORY}" "${FILENAME}" \
  --revision "${REVISION}" \
  --local-dir "${MODEL_ROOT}"

MODEL_PATH="${MODEL_ROOT}/${FILENAME}"
if [[ ! -s "${MODEL_PATH}" ]]; then
  echo "Expected model was not downloaded: ${MODEL_PATH}" >&2
  exit 1
fi
printf '%s  %s\n' "${EXPECTED_SHA256}" "${MODEL_PATH}" | sha256sum --check
sha256sum "${MODEL_PATH}" | tee "${MODEL_PATH}.sha256"
