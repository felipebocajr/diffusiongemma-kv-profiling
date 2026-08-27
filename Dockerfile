# syntax=docker/dockerfile:1.7
FROM runpod/pytorch@sha256:4d1721e62b56d345c83b4fd6090664be6daf9312caab5b2e76f23d8231941851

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
RUN uv venv --python 3.11 /opt/dgkv/venv \
    && uv sync --project /opt/dgkv --active --extra dev --extra notebook

COPY . .
ENV DGKV_SOURCE=/opt/dgkv \
    DGKV_WORKSPACE=/workspace/diffusiongemma-kv-profiling \
    PYTHONUNBUFFERED=1

EXPOSE 22 8888
WORKDIR /workspace
ENTRYPOINT ["/opt/dgkv/docker/start-jupyter.sh"]
