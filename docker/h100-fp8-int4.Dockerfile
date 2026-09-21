# syntax=docker/dockerfile:1.7
FROM ghcr.io/astral-sh/uv:0.11.7 AS uv

FROM vllm/vllm-openai:v0.24.0@sha256:f9de5cd9fa907fbf6dbba691eb7db095d48ad58ea283e3eba7142f9a91e186e8

ARG DGKV_SOURCE_COMMIT=unknown
LABEL org.opencontainers.image.revision="${DGKV_SOURCE_COMMIT}"
LABEL org.opencontainers.image.vllm-revision="ee0da84ab9e04ac7610e28580af62c365e898389"

WORKDIR /opt/dgkv
COPY --from=uv /uv /uvx /bin/
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY configs/h100_fp8_int4.yaml configs/h100_fp8_v1_test.yaml ./configs/
COPY prompts ./prompts
COPY patches/vllm ./patches/vllm
COPY scripts/run_h100_fp8_int4_experiment.sh \
  scripts/package_h100_fp8_int4_artifact.sh \
  scripts/bench_packed_reader.py ./scripts/
COPY docker/start-h100-fp8-int4.sh ./docker/

RUN printf '%s\n' "${DGKV_SOURCE_COMMIT}" | grep -Eq '^[0-9a-f]{40}$' \
    && printf '%s\n' "${DGKV_SOURCE_COMMIT}" > /opt/dgkv/SOURCE_COMMIT

ENV DGKV_SOURCE_COMMIT="${DGKV_SOURCE_COMMIT}" \
    DGKV_H100_EXPERIMENT_IMAGE=1 \
    DGKV_FA4_DECLARED=1 \
    HF_HUB_OFFLINE=1 \
    PYTHONPATH=/opt/dgkv/src \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST=9.0 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_USE_V2_MODEL_RUNNER=1

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git openssh-server tar util-linux zstd \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd \
    && uv export --locked --extra h100 --no-dev --no-emit-project \
      --no-emit-package numpy --no-emit-package huggingface-hub \
      --format requirements-txt --output-file /tmp/dgkv-h100-requirements.txt \
    && python3 -m pip install --no-cache-dir --no-build-isolation -r /tmp/dgkv-h100-requirements.txt \
    && python3 -m pip install --no-cache-dir --no-build-isolation --no-deps /opt/dgkv \
    && git clone --filter=blob:none --no-checkout https://github.com/vllm-project/vllm.git /tmp/vllm \
    && git -C /tmp/vllm fetch --depth=1 origin ee0da84ab9e04ac7610e28580af62c365e898389 \
    && git -C /tmp/vllm checkout --detach ee0da84ab9e04ac7610e28580af62c365e898389 \
    && printf '%s\n' ee0da84ab9e04ac7610e28580af62c365e898389 > /opt/dgkv/VLLM_COMMIT \
    && VLLM_PACKAGE="$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent)')" \
    && cmp -s /tmp/vllm/vllm/config/cache.py "$VLLM_PACKAGE/config/cache.py" \
    && cmp -s /tmp/vllm/vllm/model_executor/models/diffusion_gemma.py "$VLLM_PACKAGE/model_executor/models/diffusion_gemma.py" \
    && cmp -s /tmp/vllm/vllm/model_executor/models/gemma4.py "$VLLM_PACKAGE/model_executor/models/gemma4.py" \
    && cmp -s /tmp/vllm/vllm/utils/torch_utils.py "$VLLM_PACKAGE/utils/torch_utils.py" \
    && cmp -s /tmp/vllm/vllm/v1/kv_cache_interface.py "$VLLM_PACKAGE/v1/kv_cache_interface.py" \
    && cmp -s /tmp/vllm/vllm/v1/worker/gpu/model_runner.py "$VLLM_PACKAGE/v1/worker/gpu/model_runner.py" \
    && git -C /tmp/vllm apply --check /opt/dgkv/patches/vllm/0001-dgkv-v1-test-telemetry.patch \
    && git -C /tmp/vllm apply /opt/dgkv/patches/vllm/0001-dgkv-v1-test-telemetry.patch \
    && git -C /tmp/vllm apply --check /opt/dgkv/patches/vllm/0002-dgkv-int4-cache-contract.patch \
    && git -C /tmp/vllm apply /opt/dgkv/patches/vllm/0002-dgkv-int4-cache-contract.patch \
    && git -C /tmp/vllm apply --check /opt/dgkv/patches/vllm/0003-dgkv-int4-eos-and-scheduler-metadata.patch \
    && git -C /tmp/vllm apply /opt/dgkv/patches/vllm/0003-dgkv-int4-eos-and-scheduler-metadata.patch \
    && git -C /tmp/vllm apply --check /opt/dgkv/patches/vllm/0004-dgkv-min-output-contract.patch \
    && git -C /tmp/vllm apply /opt/dgkv/patches/vllm/0004-dgkv-min-output-contract.patch \
    && git -C /tmp/vllm apply --check /opt/dgkv/patches/vllm/0005-dgkv-profile-breakdown.patch \
    && git -C /tmp/vllm apply /opt/dgkv/patches/vllm/0005-dgkv-profile-breakdown.patch \
    && install -m 0644 /tmp/vllm/vllm/config/cache.py "$VLLM_PACKAGE/config/cache.py" \
    && install -m 0644 /tmp/vllm/vllm/model_executor/models/diffusion_gemma.py "$VLLM_PACKAGE/model_executor/models/diffusion_gemma.py" \
    && install -m 0644 /tmp/vllm/vllm/model_executor/models/gemma4.py "$VLLM_PACKAGE/model_executor/models/gemma4.py" \
    && install -m 0644 /tmp/vllm/vllm/utils/torch_utils.py "$VLLM_PACKAGE/utils/torch_utils.py" \
    && install -m 0644 /tmp/vllm/vllm/v1/kv_cache_interface.py "$VLLM_PACKAGE/v1/kv_cache_interface.py" \
    && install -m 0644 /tmp/vllm/vllm/v1/worker/gpu/model_runner.py "$VLLM_PACKAGE/v1/worker/gpu/model_runner.py" \
    && rm -rf /tmp/vllm \
    && (python3 -m pip check 2>&1 | grep -vE 'pygobject|nixl' | grep . && exit 1 || true) \
    && python3 -c "from importlib.metadata import version; assert version('vllm') == '0.24.0'; assert version('diffusiongemma-kv-profiling') == '0.1.0'" \
    && chmod 0755 /opt/dgkv/scripts/run_h100_fp8_int4_experiment.sh \
      /opt/dgkv/scripts/package_h100_fp8_int4_artifact.sh \
      /opt/dgkv/docker/start-h100-fp8-int4.sh

WORKDIR /opt/dgkv
EXPOSE 22
# The entrypoint starts SSH and then idles. No model or experiment starts at boot.
ENTRYPOINT ["/opt/dgkv/docker/start-h100-fp8-int4.sh"]
CMD ["sleep", "infinity"]
