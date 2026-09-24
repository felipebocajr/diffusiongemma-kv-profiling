"""Static guardrails for the non-billable H100 operational handoff."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]


def test_h100_template_is_explicitly_h100_ssh_and_persistent() -> None:
    template = json.loads(
        (ROOT / "configs" / "h100-fp8-int4-pod.example.json").read_text(encoding="utf-8")
    )

    assert template["gpuTypeId"] == "NVIDIA H100 80GB HBM3"
    assert template["volumeMountPath"] == "/workspace/dgkv-data"
    assert template["ports"] == ["22/tcp"]
    assert template["env"]["DGKV_PERSISTENT_ROOT"] == "/workspace/dgkv-data"
    assert template["env"]["HF_HOME"] == "/workspace/dgkv-data/hf"
    assert template["env"]["HF_HUB_OFFLINE"] == "1"
    assert template["env"]["TRANSFORMERS_OFFLINE"] == "1"
    assert template["env"]["PUBLIC_KEY"] == "REPLACE_WITH_SSH_PUBLIC_KEY"
    assert "JUPYTER_TOKEN" not in template["env"]
    assert template["automatic_inference"] is False

    environment = (ROOT / "configs" / "h100-fp8-int4.env.example").read_text(encoding="utf-8")
    assert "PUBLIC_KEY=REPLACE_WITH_SSH_PUBLIC_KEY" in environment
    assert "HF_HUB_OFFLINE=1" in environment
    assert "TRANSFORMERS_OFFLINE=1" in environment


def test_legacy_a100_templates_are_not_ambiguous() -> None:
    phase2 = yaml.safe_load((ROOT / "configs" / "runpod-phase2.yaml").read_text(encoding="utf-8"))
    pod = json.loads((ROOT / "configs" / "runpod-pod.example.json").read_text(encoding="utf-8"))
    environment = (ROOT / "configs" / "pod.env.example").read_text(encoding="utf-8")

    assert phase2["experiment_scope"] == "legacy_a100_q8_preliminary_not_for_h100_fp8_int4"
    assert pod["experiment_scope"] == "legacy_a100_q8_preliminary_not_for_h100_fp8_int4"
    assert "LEGACY A100/Q8_0" in environment


def test_h100_runner_requires_persistent_mount_identity_and_local_hf_caches() -> None:
    source = (ROOT / "scripts" / "run_h100_fp8_int4_experiment.sh").read_text(
        encoding="utf-8"
    )

    assert "findmnt -n -T" in source
    assert '[[ "$PERSISTENT_ROOT" == "/workspace/dgkv-data" ]]' in source
    assert '""|overlay|rootfs|tmpfs)' in source
    assert "HF_HOME must equal DGKV_PERSISTENT_ROOT/hf" in source
    assert '[[ "${HF_HOME}" == "${PERSISTENT_ROOT}/hf" ]]' in source
    assert 'export HF_HUB_CACHE="${HF_HOME}/hub"' in source
    assert 'export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"' in source
    assert 'export TRANSFORMERS_CACHE="${HF_HOME}/hub"' in source
    assert "HF_HUB_OFFLINE=1" in source
    assert "TRANSFORMERS_OFFLINE=1" in source
    assert '[[ "$DGKV_IMAGE_REFERENCE" =~ ^ghcr\\.io/felipebocajr/diffusiongemma-kv-profiling@sha256:[0-9a-f]{64}$ ]]' in source
    assert '[[ "$DGKV_SOURCE_COMMIT" =~ ^[0-9a-f]{40}$ ]]' in source


def test_image_and_workflow_validate_before_publish() -> None:
    dockerfile = (ROOT / "docker" / "h100-fp8-int4.Dockerfile").read_text(encoding="utf-8")
    workflow = (ROOT / ".github" / "workflows" / "publish-h100-int4-image.yml").read_text(
        encoding="utf-8"
    )

    assert "COPY pyproject.toml uv.lock" in dockerfile
    assert "uv export --locked --extra h100" in dockerfile
    assert "--no-build-isolation" in dockerfile
    assert "ARG VLLM_REVISION" not in dockerfile
    vllm_revision = "ee0da84ab9e04ac7610e28580af62c365e898389"
    assert f"fetch --depth=1 origin {vllm_revision}" in dockerfile
    assert f"checkout --detach {vllm_revision}" in dockerfile
    assert "DGKV_H100_EXPERIMENT_IMAGE=1" in dockerfile
    assert "HF_HUB_OFFLINE=1" in dockerfile
    assert "TRANSFORMERS_OFFLINE=1" in dockerfile
    assert "scripts/stage_h100_fp8_int4_inputs.sh" not in dockerfile
    assert "/opt/dgkv/scripts/stage_h100_fp8_int4_inputs.sh" not in dockerfile
    for source_path in (
        "vllm/config/cache.py",
        "vllm/model_executor/models/diffusion_gemma.py",
        "vllm/model_executor/models/gemma4.py",
        "vllm/utils/torch_utils.py",
        "vllm/v1/kv_cache_interface.py",
        "vllm/v1/worker/gpu/model_runner.py",
        "vllm/v1/attention/backends/flash_attn.py",
    ):
        assert f"cmp -s /tmp/vllm/{source_path}" in dockerfile
        assert f"install -m 0644 /tmp/vllm/{source_path}" in dockerfile
    assert "python3 -m pip check" in dockerfile
    assert workflow.index("Build a local candidate without publishing it") < workflow.index(
        "Publish the validated release image"
    )
    assert "uv sync --locked --extra dev --extra notebook --extra h100" in workflow
    assert "docker run --rm dgkv-h100-int4-validate:${{ github.sha }} true" in workflow
    assert "docker buildx imagetools inspect" in workflow
    assert "{{.Manifest.Digest}}" in workflow
    assert '[[ "${DIGEST}" =~ ^sha256:[0-9a-f]{64}$ ]]' in workflow


def test_staging_wrapper_exposes_explicit_config_and_persistent_root_options() -> None:
    staging = (ROOT / "scripts" / "stage_h100_fp8_int4_inputs.sh").read_text(encoding="utf-8")

    assert "--config" in staging
    assert "--persistent-root" in staging
    assert "--config CONFIG --persistent-root PERSISTENT_ROOT" in staging
    assert '--config "${CONFIG_PATH}"' in staging
    assert '--persistent-root "${PERSISTENT_ROOT}"' in staging


def test_staging_documentation_uses_the_authorized_cpu_checkout_not_the_h100_image() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    architecture = (ROOT / "docs" / "h100-fp8-int4-architecture.md").read_text(
        encoding="utf-8"
    )

    for document in (readme, agents, architecture):
        assert "DGKV_INPUT_STAGING_AUTHORIZED=1" in document
        assert "stage_h100_fp8_int4_inputs.sh" in document
        assert "--config" in document
        assert "--persistent-root" in document
    assert "/opt/dgkv/scripts/stage_h100_fp8_int4_inputs.sh" not in readme


def test_h100_documentation_preserves_schema_v2_eager_and_locked_validation_contract() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    architecture = (ROOT / "docs" / "h100-fp8-int4-architecture.md").read_text(
        encoding="utf-8"
    )

    for document in (readme, agents, architecture):
        assert "schema-v2" in document
    for document in (readme, agents):
        assert "uv sync --locked --extra dev --extra notebook --extra h100" in document
    assert "enforce_eager=True" in readme
    assert "all use eager" in architecture
    assert "dgkv_committed_tokens" in architecture
    assert "GPU-resident logical prefix length" in architecture
    assert "dgkv_pending_group_start" in architecture
    assert "## Legacy A100/Q8_0 RunPod notes" in readme
    assert "deployment recipe, template or GPU choice" in readme


def test_h100_staging_and_packaging_wrappers_are_explicit() -> None:
    staging = (ROOT / "scripts" / "stage_h100_fp8_int4_inputs.sh").read_text(encoding="utf-8")
    packaging = (ROOT / "scripts" / "package_h100_fp8_int4_artifact.sh").read_text(
        encoding="utf-8"
    )
    retrieval = (ROOT / "scripts" / "fetch_h100_fp8_int4_artifact.sh").read_text(
        encoding="utf-8"
    )

    assert "dgkv.int4_runtime.input_stage" in staging
    assert "verify_finalized_h100_int4_artifact" in packaging
    assert "validate_persistent_mount" in packaging
    assert "DGKV_PERSISTENT_ROOT" in packaging
    assert '[[ "${PERSISTENT_ROOT}" == "/workspace/dgkv-data" ]]' in packaging
    assert "tar" in packaging
    assert "DGKV_ARCHIVE_DIR must stay below DGKV_PERSISTENT_ROOT" in packaging
    assert 'ARCHIVE_DIR="$(realpath -m --' in packaging
    assert "fetch_from_pod.sh" in retrieval
    assert "verify_finalized_h100_int4_artifact" in retrieval
    assert "mktemp -d" in retrieval
    assert "command -v zstd" in retrieval
    assert "tar --zstd" in retrieval
    assert retrieval.index("command -v zstd") < retrieval.index("tar --zstd")


def test_packed_reader_register_budget_gates_ci_and_the_image() -> None:
    """A reader that spills beyond budget fails before any pod time is spent."""
    dockerfile = (ROOT / "docker" / "h100-fp8-int4.Dockerfile").read_text(encoding="utf-8")
    audit_command = ".venv-triton36/bin/python scripts/audit_triton_kernel_resources.py"
    for workflow_name in ("ci.yml", "publish-h100-int4-image.yml"):
        workflow = (ROOT / ".github" / "workflows" / workflow_name).read_text(encoding="utf-8")
        assert "uv pip install triton==3.6.0 numpy" in workflow, workflow_name
        assert audit_command in workflow, workflow_name
    # The image ships the pod-side timing diagnostic next to the runner.
    assert "scripts/bench_packed_reader.py ./scripts/" in dockerfile


def test_the_image_applies_every_overlay_to_verified_pinned_sources() -> None:
    dockerfile = (ROOT / "docker" / "h100-fp8-int4.Dockerfile").read_text(encoding="utf-8")
    for patch in sorted((ROOT / "patches" / "vllm").glob("*.patch")):
        assert f"apply --check /opt/dgkv/patches/vllm/{patch.name}" in dockerfile
        assert f"git -C /tmp/vllm apply /opt/dgkv/patches/vllm/{patch.name}" in dockerfile
    assert "COPY patches/flash-attention ./patches/flash-attention" in dockerfile
    fa_commit = "803020a8fa15407871341d41eba4919ade2ee1ee"
    assert f"checkout --detach {fa_commit}" in dockerfile
    assert "> /opt/dgkv/FLASH_ATTENTION_COMMIT" in dockerfile
    # The installed FA4 source must be the pinned one, with vLLM's import
    # rewrite, before the overlay replaces it.
    rewrite = "sed 's/flash_attn\\.cute/vllm.vllm_flash_attn.cute/g'"
    verify = dockerfile.index('| cmp -s - "$FA4_MASK"')
    apply = dockerfile.index("apply /opt/dgkv/patches/flash-attention/0001-fa4-dynamic-causal-local-window.patch")
    install = dockerfile.index('install -m 0644 /tmp/fa4-mask.py "$FA4_MASK"')
    assert dockerfile.count(rewrite) == 2 and verify < apply < install
    assert "vllm_flash_attn/cute/__pycache__/mask.*.pyc" in dockerfile
