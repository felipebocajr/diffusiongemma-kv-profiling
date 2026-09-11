# syntax=docker/dockerfile:1.7
# The linux/amd64 vLLM 0.24.0 release manifest is pinned so a future mutable
# tag cannot change the runtime. This build contains native DiffusionGemma and
# FlashAttention-4 support and identifies revision ee0da84 in its OCI labels.
FROM vllm/vllm-openai:v0.24.0@sha256:f9de5cd9fa907fbf6dbba691eb7db095d48ad58ea283e3eba7142f9a91e186e8

ARG DGKV_SOURCE_COMMIT=unknown
LABEL org.opencontainers.image.revision="${DGKV_SOURCE_COMMIT}"

WORKDIR /opt/dgkv
COPY src ./src
COPY configs/h100_fp8_baseline.yaml ./configs/h100_fp8_baseline.yaml
COPY scripts/run_h100_fp8_baseline.sh ./scripts/run_h100_fp8_baseline.sh
COPY docker/start-h100-fp8-baseline.sh ./docker/start-h100-fp8-baseline.sh

ENV DGKV_SOURCE_COMMIT="${DGKV_SOURCE_COMMIT}" \
    PYTHONPATH=/opt/dgkv/src \
    PYTHONUNBUFFERED=1 \
    VLLM_USE_V2_MODEL_RUNNER=1

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openssh-server \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd \
    && python3 -c "from importlib.metadata import version; assert version('vllm') == '0.24.0'; import pynvml, yaml" \
    && chmod 0755 \
        /opt/dgkv/scripts/run_h100_fp8_baseline.sh \
        /opt/dgkv/docker/start-h100-fp8-baseline.sh

WORKDIR /workspace/diffusiongemma-kv-profiling
EXPOSE 22
# The entrypoint enables SSH and then keeps the Pod reachable. It never starts
# inference; the baseline still requires an explicit command after login.
ENTRYPOINT ["/opt/dgkv/docker/start-h100-fp8-baseline.sh"]
CMD ["sleep", "infinity"]
