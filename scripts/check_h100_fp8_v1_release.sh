#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

[[ -z "$(git status --porcelain)" ]] || {
  echo "refusing release check: the source tree is not clean" >&2
  exit 2
}
SOURCE_COMMIT="$(git rev-parse --verify HEAD)"
[[ "${#SOURCE_COMMIT}" -eq 40 ]] || {
  echo "unable to resolve a full source commit" >&2
  exit 2
}

uv sync --locked --extra dev --extra notebook
uv run ruff check .
uv run pytest
printf 'release preflight passed for %s\n' "${SOURCE_COMMIT}"
