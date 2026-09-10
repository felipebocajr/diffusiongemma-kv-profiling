# syntax=docker/dockerfile:1.7
# The special vLLM Gemma image contains DiffusionGemma support and FA4. The
# linux/amd64 manifest is pinned so a future mutable tag cannot change a run.
FROM vllm/vllm-openai:gemma@sha256:ebc76cd4deee4d872adf2b081858144a39fba3df6eddd862e02902d7b580b821

ARG DGKV_SOURCE_COMMIT=unknown
LABEL org.opencontainers.image.revision="${DGKV_SOURCE_COMMIT}"

WORKDIR /opt/dgkv
COPY src ./src
COPY configs/h100_fp8_baseline.yaml ./configs/h100_fp8_baseline.yaml
COPY scripts/run_h100_fp8_baseline.sh ./scripts/run_h100_fp8_baseline.sh
COPY docker/start-h100-fp8-baseline.sh ./docker/start-h100-fp8-baseline.sh

ENV DGKV_SOURCE_COMMIT="${DGKV_SOURCE_COMMIT}" \
    PYTHONPATH=/opt/dgkv/src \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openssh-server \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd \
    && python -c "from importlib.metadata import version; assert version('vllm') == '0.24.0'; import pynvml, yaml" \
    && chmod 0755 \
        /opt/dgkv/scripts/run_h100_fp8_baseline.sh \
        /opt/dgkv/docker/start-h100-fp8-baseline.sh

WORKDIR /workspace/diffusiongemma-kv-profiling
EXPOSE 22
# The entrypoint enables SSH and then keeps the Pod reachable. It never starts
# inference; the baseline still requires an explicit command after login.
ENTRYPOINT ["/opt/dgkv/docker/start-h100-fp8-baseline.sh"]
CMD ["sleep", "infinity"]
