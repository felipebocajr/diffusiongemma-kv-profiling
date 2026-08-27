#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="${DGKV_WORKSPACE:-/workspace/diffusiongemma-kv-profiling}"
LLAMA_ROOT="${DGKV_LLAMA_ROOT:-${WORKSPACE_ROOT}/runtime/llama.cpp}"
LLAMA_REPOSITORY="https://github.com/danielhanchen/llama.cpp.git"
LLAMA_REVISION="ec5fbb4172905febe87edf2e5119eee4e2e80f85"
BUILD_DIR="${LLAMA_ROOT}/build-dgkv"

if [[ "${WORKSPACE_ROOT}" != /* ]]; then
  echo "DGKV_WORKSPACE must be absolute" >&2
  exit 2
fi

mkdir -p "$(dirname -- "${LLAMA_ROOT}")"
if [[ ! -e "${LLAMA_ROOT}" ]]; then
  git clone --filter=blob:none "${LLAMA_REPOSITORY}" "${LLAMA_ROOT}"
fi
if [[ ! -d "${LLAMA_ROOT}/.git" ]]; then
  echo "DGKV_LLAMA_ROOT is not a Git checkout: ${LLAMA_ROOT}" >&2
  exit 2
fi
if [[ -n "$(git -C "${LLAMA_ROOT}" status --porcelain --untracked-files=normal)" ]]; then
  echo "Refusing to alter a modified llama.cpp checkout: ${LLAMA_ROOT}" >&2
  exit 2
fi

git -C "${LLAMA_ROOT}" fetch --depth=1 origin "${LLAMA_REVISION}"
git -C "${LLAMA_ROOT}" checkout --detach "${LLAMA_REVISION}"
shopt -s nullglob
PATCHES=("${PROJECT_ROOT}"/patches/*.patch)
if (( ${#PATCHES[@]} == 0 )); then
  echo "No native patches found under ${PROJECT_ROOT}/patches" >&2
  exit 2
fi
for patch in "${PATCHES[@]}"; do
  git -C "${LLAMA_ROOT}" apply --check "${patch}"
done
for patch in "${PATCHES[@]}"; do
  git -C "${LLAMA_ROOT}" apply "${patch}"
done
install -m 0644 "${PROJECT_ROOT}/native/dgkv-profiler.cpp" "${LLAMA_ROOT}/examples/diffusion/dgkv-profiler.cpp"
install -m 0644 "${PROJECT_ROOT}/native/dgkv-memory.cpp" "${LLAMA_ROOT}/examples/diffusion/dgkv-memory.cpp"

cmake -S "${LLAMA_ROOT}" -B "${BUILD_DIR}" \
  -DGGML_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build "${BUILD_DIR}" --parallel --target llama-dgkv-profiler llama-dgkv-memory

printf 'Native binaries:\n  %s\n  %s\n' \
  "${BUILD_DIR}/bin/llama-dgkv-profiler" \
  "${BUILD_DIR}/bin/llama-dgkv-memory"
