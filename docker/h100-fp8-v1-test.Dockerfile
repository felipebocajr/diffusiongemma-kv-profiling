# syntax=docker/dockerfile:1.7
# The release image and the source revision receiving the telemetry overlay are
# both immutable. The overlay touches Python only; it does not replace vLLM's
# CUDA extension or change its ABI.
FROM vllm/vllm-openai:v0.24.0@sha256:f9de5cd9fa907fbf6dbba691eb7db095d48ad58ea283e3eba7142f9a91e186e8

ARG DGKV_SOURCE_COMMIT=unknown
ARG VLLM_REVISION=ee0da84ab9e04ac7610e28580af62c365e898389
LABEL org.opencontainers.image.revision="${DGKV_SOURCE_COMMIT}"
LABEL org.opencontainers.image.vllm-revision="${VLLM_REVISION}"

WORKDIR /opt/dgkv
COPY src ./src
COPY configs/h100_fp8_v1_test.yaml ./configs/h100_fp8_v1_test.yaml
COPY prompts ./prompts
COPY patches/vllm/0001-dgkv-v1-test-telemetry.patch ./patches/vllm/0001-dgkv-v1-test-telemetry.patch
COPY scripts/run_h100_fp8_v1_test.sh ./scripts/run_h100_fp8_v1_test.sh
COPY docker/start-h100-fp8-v1-test.sh ./docker/start-h100-fp8-v1-test.sh

ENV DGKV_SOURCE_COMMIT="${DGKV_SOURCE_COMMIT}" \
    DGKV_FA4_DECLARED=1 \
    PYTHONPATH=/opt/dgkv/src \
    PYTHONUNBUFFERED=1 \
    VLLM_USE_V2_MODEL_RUNNER=1

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git openssh-server \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd \
    && git clone --filter=blob:none --no-checkout https://github.com/vllm-project/vllm.git /tmp/vllm \
    && git -C /tmp/vllm fetch --depth=1 origin "${VLLM_REVISION}" \
    && git -C /tmp/vllm checkout --detach "${VLLM_REVISION}" \
    && grep -F "is_fa_version_supported(4)" /tmp/vllm/vllm/v1/attention/backends/fa_utils.py \
    && git -C /tmp/vllm apply --check /opt/dgkv/patches/vllm/0001-dgkv-v1-test-telemetry.patch \
    && git -C /tmp/vllm apply /opt/dgkv/patches/vllm/0001-dgkv-v1-test-telemetry.patch \
    && VLLM_PACKAGE="$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent)')" \
    && install -m 0644 /tmp/vllm/vllm/model_executor/models/diffusion_gemma.py "$VLLM_PACKAGE/model_executor/models/diffusion_gemma.py" \
    && install -m 0644 /tmp/vllm/vllm/v1/worker/gpu/model_runner.py "$VLLM_PACKAGE/v1/worker/gpu/model_runner.py" \
    && rm -rf /tmp/vllm \
    && python3 -c "from importlib.metadata import version; assert version('vllm') == '0.24.0'; import pynvml, transformers, yaml; from vllm.model_executor.models import diffusion_gemma; assert diffusion_gemma.DGKV_V1_TEST_TELEMETRY_SCHEMA == 1" \
    && chmod 0755 \
        /opt/dgkv/scripts/run_h100_fp8_v1_test.sh \
        /opt/dgkv/docker/start-h100-fp8-v1-test.sh

WORKDIR /workspace/diffusiongemma-kv-profiling
EXPOSE 22
# The entrypoint enables SSH only. It never starts inference; a v1-test run
# requires an explicit command after the H100 environment is authorized.
ENTRYPOINT ["/opt/dgkv/docker/start-h100-fp8-v1-test.sh"]
CMD ["sleep", "infinity"]
