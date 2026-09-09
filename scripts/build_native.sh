#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="${DGKV_WORKSPACE:-/workspace/diffusiongemma-kv-profiling}"
LLAMA_ROOT="${DGKV_LLAMA_ROOT:-${WORKSPACE_ROOT}/runtime/llama.cpp}"
LLAMA_REPOSITORY="https://github.com/danielhanchen/llama.cpp.git"
LLAMA_REVISION="ec5fbb4172905febe87edf2e5119eee4e2e80f85"
BUILD_DIR="${DGKV_NATIVE_BUILD:-${LLAMA_ROOT}/build-dgkv}"
BUILD_JOBS="${DGKV_BUILD_JOBS:-$(nproc)}"
CMAKE_LINKER_ARGS=()

if [[ -n "${DGKV_CUDA_ARCHITECTURES:-}" ]]; then
  CUDA_ARCHITECTURES="${DGKV_CUDA_ARCHITECTURES}"
elif command -v nvidia-smi >/dev/null 2>&1; then
  CUDA_CAPABILITY="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:].')"
  CUDA_ARCHITECTURES="${CUDA_CAPABILITY}"
else
  echo "DGKV_CUDA_ARCHITECTURES is required when nvidia-smi is unavailable" >&2
  exit 2
fi
CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES//,/;}"
if [[ ! "${CUDA_ARCHITECTURES}" =~ ^[0-9]+([;][0-9]+)*$ ]]; then
  echo "Unable to determine CUDA architectures: ${CUDA_ARCHITECTURES}" >&2
  exit 2
fi
if [[ ! "${BUILD_JOBS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "DGKV_BUILD_JOBS must be a positive integer: ${BUILD_JOBS}" >&2
  exit 2
fi
if [[ -n "${DGKV_CUDA_STUBS:-}" ]]; then
  if [[ ! -d "${DGKV_CUDA_STUBS}" ]]; then
    echo "DGKV_CUDA_STUBS is not a directory: ${DGKV_CUDA_STUBS}" >&2
    exit 2
  fi
  # Hosted Docker builders have nvcc but no NVIDIA driver.  The stub satisfies
  # the linker's libcuda.so.1 lookup; the real driver is resolved in the Pod.
  CMAKE_LINKER_ARGS+=("-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,${DGKV_CUDA_STUBS}")
fi

if [[ -n "${CUDACXX:-}" ]]; then
  CUDA_COMPILER="${CUDACXX}"
elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
  CUDA_COMPILER=/usr/local/cuda/bin/nvcc
else
  CUDA_COMPILER="$(find /usr/local -maxdepth 3 -path '*/bin/nvcc' -type f -print -quit)"
fi
if [[ -z "${CUDA_COMPILER}" || ! -x "${CUDA_COMPILER}" ]]; then
  echo "CUDA compiler (nvcc) is unavailable; install a CUDA development image." >&2
  exit 2
fi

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
  # The series is incremental: validate each patch against the tree produced
  # by its predecessors, then apply it before checking the next patch.
  git -C "${LLAMA_ROOT}" apply --check "${patch}"
  git -C "${LLAMA_ROOT}" apply "${patch}"
done
install -m 0644 "${PROJECT_ROOT}/native/dgkv-profiler.cpp" "${LLAMA_ROOT}/examples/diffusion/dgkv-profiler.cpp"
install -m 0644 "${PROJECT_ROOT}/native/dgkv-memory.cpp" "${LLAMA_ROOT}/examples/diffusion/dgkv-memory.cpp"

cmake -S "${LLAMA_ROOT}" -B "${BUILD_DIR}" \
  -DGGML_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="${CUDA_COMPILER}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
  "${CMAKE_LINKER_ARGS[@]}"
cmake --build "${BUILD_DIR}" --parallel "${BUILD_JOBS}" --target llama-dgkv-profiler llama-dgkv-memory

printf 'Native binaries:\n  %s\n  %s\n' \
  "${BUILD_DIR}/bin/llama-dgkv-profiler" \
  "${BUILD_DIR}/bin/llama-dgkv-memory"
