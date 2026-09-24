from __future__ import annotations

from pathlib import Path

import pytest

from dgkv.int4_runtime.release_audit import (
    ReleaseAuditError,
    validate_flash_causal_source,
    validate_vllm_profile_sources,
)

ROOT = Path(__file__).parents[1]


def test_profile_source_contract_covers_both_vllm_and_dgkv_semantics() -> None:
    evidence = validate_vllm_profile_sources(
        "self._dummy_run(self.max_num_tokens, skip_attn=True, is_profile=True)",
        "if attn_metadata is None:\n    return output.fill_(0)",
    )

    assert set(evidence) == {
        "gpu_model_runner_profile_run_sha256",
        "flash_attention_forward_sha256",
    }
    assert all(len(digest) == 64 for digest in evidence.values())


@pytest.mark.parametrize(
    ("profile_source", "flash_source", "message"),
    (
        ("self._dummy_run(skip_attn=False, is_profile=True)", "", "profile_run"),
        (
            "self._dummy_run(1, skip_attn=True, is_profile=True)",
            "if attn_metadata is None:\n    raise RuntimeError",
            "FlashAttention",
        ),
    ),
)
def test_profile_source_contract_fails_closed_on_drift(
    profile_source: str,
    flash_source: str,
    message: str,
) -> None:
    with pytest.raises(ReleaseAuditError, match=message):
        validate_vllm_profile_sources(profile_source, flash_source)


def test_the_flash_backend_must_pass_the_causal_flag_where_fa4_reads_it() -> None:
    validate_flash_causal_source("has_window = (...)\ncausal = not has_window\n")
    # The pinned backend: the flag handed over, then read in a mode that ignores it.
    with pytest.raises(ReleaseAuditError, match="vllm#46659"):
        validate_flash_causal_source("dynamic_causal = causal\ncausal = False\n")


def test_image_release_audit_runs_before_publish_after_publish_and_in_preflight() -> None:
    workflow = (ROOT / ".github" / "workflows" / "publish-h100-int4-image.yml").read_text(
        encoding="utf-8"
    )
    dockerfile = (ROOT / "docker" / "h100-fp8-int4.Dockerfile").read_text(encoding="utf-8")
    runner = (ROOT / "scripts" / "run_h100_fp8_int4_experiment.sh").read_text(
        encoding="utf-8"
    )
    worker = (ROOT / "src" / "dgkv" / "int4_runtime" / "experiment_worker.py").read_text(
        encoding="utf-8"
    )

    assert workflow.count("-m dgkv.int4_runtime.release_audit") == 2
    assert workflow.index("-m dgkv.int4_runtime.release_audit") < workflow.index(
        "Publish the validated release image"
    )
    assert "VLLM_COMMIT" in dockerfile
    assert "ee0da84ab9e04ac7610e28580af62c365e898389 > /opt/dgkv/VLLM_COMMIT" in dockerfile
    assert runner.index("-m dgkv.int4_runtime.release_audit") < runner.index(
        "if [[ \"${1:-}\" == \"--resume\" ]]"
    )
    assert 'RELEASE_AUDIT_ROOT="${PERSISTENT_ROOT}/artifacts/release-audits"' in runner
    preflight = worker.split("def _preflight(", maxsplit=1)[1].split(
        "def run_worker(", maxsplit=1
    )[0]
    assert preflight.index("run_release_audit(config)") < preflight.index("_initialize_engine(")
    assert '"release_audit": release_audit' in preflight


def test_release_audit_executes_installed_dgkv_metadata_free_forward() -> None:
    source = (ROOT / "src" / "dgkv" / "int4_runtime" / "release_audit.py").read_text(
        encoding="utf-8"
    )

    assert "DGKVInt4Impl.forward(" in source
    assert "_ForbiddenAccess()" in source
    assert "torch.count_nonzero(output)" in source
    assert '"inference_state_touched": False' in source
