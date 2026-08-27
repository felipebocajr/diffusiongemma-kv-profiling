# syntax=docker/dockerfile:1.7
# The live RunPod PyTorch 2.8 template supplies CUDA 12.8, which supports the
# RTX PRO 6000 Blackwell target selected for this experiment.
FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

ARG DEBIAN_FRONTEND=noninteractive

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
COPY pyproject.toml README.md LICENSE .python-version ./
COPY src ./src
ENV VIRTUAL_ENV=/opt/dgkv/venv \
    PATH=/opt/dgkv/venv/bin:${PATH}
RUN uv venv --system-site-packages --python python3 /opt/dgkv/venv \
    && uv sync --project /opt/dgkv --active --extra dev --extra notebook

COPY . .
ENV DGKV_SOURCE=/opt/dgkv \
    DGKV_WORKSPACE=/workspace/diffusiongemma-kv-profiling \
    PYTHONUNBUFFERED=1

EXPOSE 22 8888
WORKDIR /workspace
ENTRYPOINT ["/opt/dgkv/docker/start-jupyter.sh"]
