# syntax=docker/dockerfile:1.7
# The RunPod PyTorch 2.8 image supplies CUDA 12.8, PyTorch, and nvcc.  Native
# binaries are compiled below while the image is built, so a fresh A100 Pod
# does not need to clone/build llama.cpp after it starts.
FROM runpod/pytorch@sha256:4d1721e62b56d345c83b4fd6090664be6daf9312caab5b2e76f23d8231941851

ARG DEBIAN_FRONTEND=noninteractive
ARG DGKV_CUDA_ARCHITECTURES=80
ARG DGKV_NATIVE_BUILD_JOBS=2
ARG DGKV_SOURCE_COMMIT=unknown

LABEL org.opencontainers.image.revision="${DGKV_SOURCE_COMMIT}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        cmake \
        git \
        git-lfs \
        openssh-client \
        openssh-server \
        rsync \
        zstd \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --disable-pip-version-check --no-cache-dir 'uv==0.11.7'

WORKDIR /opt/dgkv
COPY pyproject.toml uv.lock README.md LICENSE .python-version ./
COPY src ./src
ENV VIRTUAL_ENV=/opt/dgkv/venv \
    PATH=/opt/dgkv/venv/bin:${PATH}
RUN uv venv --system-site-packages --python python3 /opt/dgkv/venv \
    && uv sync --project /opt/dgkv --active --locked --extra dev --extra notebook

COPY . .
ENV DGKV_SOURCE=/opt/dgkv \
    DGKV_SOURCE_COMMIT=${DGKV_SOURCE_COMMIT} \
    DGKV_WORKSPACE=/workspace/diffusiongemma-kv-profiling \
    DGKV_NATIVE_BUILD=/opt/dgkv/native/build-dgkv \
    JUPYTER_PATH=/opt/dgkv/venv/share/jupyter \
    PYTHONUNBUFFERED=1

# Build the two CUDA-native experiment binaries into the image.  The source
# checkout is temporary; the build tree retains the executables and their
# ggml/llama shared libraries.  Limit parallelism because hosted image-build
# runners have less RAM than the A100 Pod.
RUN test -f /usr/local/cuda/lib64/stubs/libcuda.so \
    && mkdir -p /tmp/dgkv-cuda-stubs \
    && ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /tmp/dgkv-cuda-stubs/libcuda.so.1 \
    && DGKV_WORKSPACE=/opt/dgkv \
    DGKV_LLAMA_ROOT=/tmp/dgkv-llama.cpp \
    DGKV_NATIVE_BUILD=/opt/dgkv/native/build-dgkv \
    DGKV_CUDA_ARCHITECTURES="${DGKV_CUDA_ARCHITECTURES}" \
    DGKV_BUILD_JOBS="${DGKV_NATIVE_BUILD_JOBS}" \
    DGKV_CUDA_STUBS=/tmp/dgkv-cuda-stubs \
    /opt/dgkv/scripts/build_native.sh \
    && rm -rf /tmp/dgkv-llama.cpp /tmp/dgkv-cuda-stubs \
    && /opt/dgkv/venv/bin/python -m ipykernel install \
        --prefix=/opt/dgkv/venv \
        --name=diffusiongemma-kv \
        --display-name='DiffusionGemma KV (GPU)'

EXPOSE 22 8888
WORKDIR /workspace
ENTRYPOINT ["/opt/dgkv/docker/start-jupyter.sh"]
