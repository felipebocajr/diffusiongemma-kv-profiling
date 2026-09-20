"""Failure-injection coverage for resumable, telemetry-backed GSM8K quality."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dgkv.capture_io import atomic_write_json, sha256_file
from dgkv.int4_runtime.config import load_h100_int4_config
from dgkv.int4_runtime.experiment_worker import (
    QUALITY_CHECKPOINT_SCHEMA_VERSION,
    ExperimentWorkerError,
    _extract_gsm8k_answer,
    _next_quality_telemetry_path,
    _quality_checkpoint_manifest,
    _quality_expected_answer,
    _quality_question_sha256,
    _quality_record_path,
    _quality_records,
    _termination_classes,
    _validate_data_stage_snapshot,
    _validate_quality_record,
)
from dgkv.int4_runtime.layout import CACHE_MODE_BF16, CACHE_MODE_DIRECT
from dgkv.v1_test_benchmark import token_ids_sha256

ROOT = Path(__file__).parents[1]
QUALITY_CONFIG = load_h100_int4_config(ROOT / "configs" / "h100_fp8_int4.yaml")


def _identity() -> dict[str, object]:
    return {
        "schema_version": 2,
        "stage": "quality",
        "mode": CACHE_MODE_DIRECT,
        "release_identity": {"image_reference": "image", "source_commit": "commit"},
        "config_contract_sha256": "a" * 64,
        "dataset": {"revision": "dataset", "lock_sha256": "b" * 64},
        "prompt": {"template_sha256": "c" * 64},
        "sampling": {"seed": 42, "max_tokens": 1024, "ignore_eos": False},
    }


def _record(index: int, mode: str, termination: str = "eos") -> dict[str, object]:
    return {"index": index, "mode": mode, "termination_kind": termination}


def _valid_checkpoint_record(
    row: dict[str, object],
    *,
    identity_sha256: str,
    telemetry_path: Path,
) -> dict[str, object]:
    token_ids = [101, 202]
    generated_text = "One plus one is two.\n#### 2"
    predicted_answer, method = _extract_gsm8k_answer(generated_text)
    return {
        "schema_version": QUALITY_CHECKPOINT_SCHEMA_VERSION,
        "index": row["index"],
        "mode": CACHE_MODE_BF16,
        "checkpoint_identity_sha256": identity_sha256,
        "question_sha256": _quality_question_sha256(row),
        "expected_answer": _quality_expected_answer(row),
        "predicted_answer": predicted_answer,
        "extraction_method": method,
        "exact_match": predicted_answer == _quality_expected_answer(row),
        "generated_text": generated_text,
        "generated_token_ids": token_ids,
        "generated_token_ids_sha256": token_ids_sha256(token_ids),
        "finalized_output_tokens": len(token_ids),
        "finish_reason": "eos",
        "stop_reason": "",
        "termination_kind": "eos",
        "telemetry_request_id": "quality-request-1",
        "telemetry_path": str(telemetry_path),
        "int4_runtime": None,
        "int4_contract_violation": None,
    }


FINGERPRINT = {"stage_manifest_sha256": "e" * 64, "files": [{"path": "model.safetensors", "size_bytes": 1, "mtime_ns": 1}]}


def _live_inputs(digest: str) -> dict[str, object]:
    return {"inputs_manifest_sha256": digest, "model": {"fingerprint": FINGERPRINT}}


def _write_stage_zero_snapshot(artifact_root: Path) -> tuple[Path, str]:
    process_root = artifact_root / "processes" / "00-data-stage"
    snapshot = process_root / "inputs_manifest.json"
    atomic_write_json(snapshot, {"schema_version": 1, "inputs": "sealed"})
    digest = sha256_file(snapshot)
    atomic_write_json(
        process_root / "result.json",
        {
            "stage": "data",
            "inputs_manifest": str(snapshot),
            "inputs_manifest_sha256": digest,
            "inputs_manifest_source_sha256": digest,
            "model": {"content_verified": True, "fingerprint": FINGERPRINT},
        },
    )
    return snapshot, digest


def test_quality_checkpoint_manifest_rejects_a_different_release_identity(tmp_path: Path) -> None:
    _quality_checkpoint_manifest(tmp_path, _identity(), expected_examples=2)
    changed = {**_identity(), "config_contract_sha256": "d" * 64}

    with pytest.raises(ExperimentWorkerError, match="identity does not match"):
        _quality_checkpoint_manifest(tmp_path, changed, expected_examples=2)


def test_quality_checkpoint_manifest_binds_sampling_and_example_count(tmp_path: Path) -> None:
    _quality_checkpoint_manifest(tmp_path, _identity(), expected_examples=2)
    changed_sampling = {
        **_identity(),
        "sampling": {"seed": 43, "max_tokens": 1024, "ignore_eos": False},
    }

    with pytest.raises(ExperimentWorkerError, match="identity does not match"):
        _quality_checkpoint_manifest(tmp_path, changed_sampling, expected_examples=2)
    with pytest.raises(ExperimentWorkerError, match="identity does not match"):
        _quality_checkpoint_manifest(tmp_path, _identity(), expected_examples=3)


def test_quality_checkpoint_manifest_rejects_legacy_partial_jsonl(tmp_path: Path) -> None:
    (tmp_path / "per_example.jsonl").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ExperimentWorkerError, match="legacy quality checkpoint"):
        _quality_checkpoint_manifest(tmp_path, _identity(), expected_examples=1)


def test_quality_jsonl_rejects_partial_and_duplicate_indices(tmp_path: Path) -> None:
    path = tmp_path / "per_example.jsonl"
    path.write_text(json.dumps(_record(0, CACHE_MODE_BF16)) + "\n", encoding="utf-8")
    with pytest.raises(ExperimentWorkerError, match="exactly the canonical"):
        _quality_records(path, mode=CACHE_MODE_BF16, expected_examples=2)

    path.write_text(
        "\n".join(
            json.dumps(record)
            for record in (_record(0, CACHE_MODE_BF16), _record(0, CACHE_MODE_BF16))
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ExperimentWorkerError, match="duplicate"):
        _quality_records(path, mode=CACHE_MODE_BF16, expected_examples=1)


def test_quality_jsonl_rejects_noncanonical_per_example_indices(tmp_path: Path) -> None:
    path = tmp_path / "per_example.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(record)
            for record in (_record(0, CACHE_MODE_BF16), _record(2, CACHE_MODE_BF16))
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ExperimentWorkerError, match="exactly the canonical"):
        _quality_records(path, mode=CACHE_MODE_BF16, expected_examples=2)


def test_quality_checkpoint_binds_each_index_to_a_fresh_telemetry_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact_root = tmp_path / "artifact"
    process_root = artifact_root / "processes" / "25-quality-kv_bf16"
    records_root = process_root / "per_example"
    telemetry_path = process_root / "quality_telemetry_attempt_01.jsonl"
    telemetry_path.parent.mkdir(parents=True)
    telemetry_path.write_text("{}\n", encoding="utf-8")
    row: dict[str, object] = {
        "index": 1,
        "question": "What is one plus one?",
        "answer": "#### 2",
    }
    record = _valid_checkpoint_record(
        row,
        identity_sha256="a" * 64,
        telemetry_path=telemetry_path,
    )
    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment_worker._quality_telemetry",
        lambda mode, path, request_id: ({}, None),
    )

    assert _quality_record_path(records_root, 1).name == "0001.json"
    assert _validate_quality_record(
        record,
        row,
        mode=CACHE_MODE_BF16,
        config=QUALITY_CONFIG,
        identity_sha256="a" * 64,
        artifact_root=artifact_root,
    ) == record

    wrong_index = {**record, "index": 0}
    with pytest.raises(ExperimentWorkerError, match="identity mismatch"):
        _validate_quality_record(
            wrong_index,
            row,
            mode=CACHE_MODE_BF16,
            config=QUALITY_CONFIG,
            identity_sha256="a" * 64,
            artifact_root=artifact_root,
        )

    legacy_telemetry = process_root / "quality_telemetry.jsonl"
    legacy_telemetry.write_text("{}\n", encoding="utf-8")
    legacy_record = {**record, "telemetry_path": str(legacy_telemetry)}
    with pytest.raises(ExperimentWorkerError, match="invalid telemetry attempt path"):
        _validate_quality_record(
            legacy_record,
            row,
            mode=CACHE_MODE_BF16,
            config=QUALITY_CONFIG,
            identity_sha256="a" * 64,
            artifact_root=artifact_root,
        )


def test_quality_retries_use_new_telemetry_files_and_reject_legacy_append(tmp_path: Path) -> None:
    process_root = tmp_path / "quality"

    assert _next_quality_telemetry_path(process_root).name == "quality_telemetry_attempt_01.jsonl"
    (process_root / "quality_telemetry_attempt_01.jsonl").parent.mkdir(parents=True)
    (process_root / "quality_telemetry_attempt_01.jsonl").touch()
    assert _next_quality_telemetry_path(process_root).name == "quality_telemetry_attempt_02.jsonl"

    (process_root / "quality_telemetry.jsonl").touch()
    with pytest.raises(ExperimentWorkerError, match="legacy quality telemetry"):
        _next_quality_telemetry_path(process_root)


def test_later_stage_rejects_stage_zero_snapshot_or_live_input_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact_root = tmp_path / "artifact"
    snapshot, digest = _write_stage_zero_snapshot(artifact_root)
    seen: list[object] = []

    def live(config: object, output_root: Path, *, model_fingerprint: object = None) -> dict[str, object]:
        seen.append(model_fingerprint)
        return _live_inputs(digest)

    monkeypatch.setattr("dgkv.int4_runtime.experiment_worker.validate_offline_h100_inputs", live)

    _validate_data_stage_snapshot(object(), artifact_root)  # type: ignore[arg-type]
    # Later stages compare the stage-00 fingerprint instead of re-hashing the model.
    assert seen == [FINGERPRINT]
    _validate_data_stage_snapshot(object(), artifact_root, full_content=True)  # type: ignore[arg-type]
    assert seen[-1] is None

    atomic_write_json(snapshot, {"schema_version": 1, "inputs": "mutated"})
    with pytest.raises(ExperimentWorkerError, match="snapshot checksum is invalid"):
        _validate_data_stage_snapshot(object(), artifact_root)  # type: ignore[arg-type]


def test_later_stage_rejects_a_restaged_live_input_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact_root = tmp_path / "artifact"
    _, digest = _write_stage_zero_snapshot(artifact_root)
    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment_worker.validate_offline_h100_inputs",
        lambda config, output_root, *, model_fingerprint=None: _live_inputs("f" * 64),
    )

    with pytest.raises(ExperimentWorkerError, match="no longer match"):
        _validate_data_stage_snapshot(object(), artifact_root)  # type: ignore[arg-type]


def test_later_stage_rejects_stage_zero_source_provenance_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact_root = tmp_path / "artifact"
    _, digest = _write_stage_zero_snapshot(artifact_root)
    result_path = artifact_root / "processes" / "00-data-stage" / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["inputs_manifest_source_sha256"] = "f" * 64
    atomic_write_json(result_path, result)
    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment_worker.validate_offline_h100_inputs",
        lambda config, output_root, *, model_fingerprint=None: _live_inputs(digest),
    )

    with pytest.raises(ExperimentWorkerError, match="provenance is inconsistent"):
        _validate_data_stage_snapshot(object(), artifact_root)  # type: ignore[arg-type]


def test_different_termination_classes_are_recorded_rather_than_fatal() -> None:
    """Quantization may legitimately move where generation stops.

    This used to abort at stage 28, discarding a complete run over a result the
    experiment exists to measure.  The sampling contract stays fatal elsewhere,
    per result, in ``_validate_main_generation_result``.
    """
    classes, diverged = _termination_classes(
        {
            CACHE_MODE_BF16: [_record(0, CACHE_MODE_BF16, "eos")],
            CACHE_MODE_DIRECT: [_record(0, CACHE_MODE_DIRECT, "max_output_tokens")],
        },
        label="quality",
    )

    assert diverged is True
    assert classes == {
        CACHE_MODE_BF16: ["eos"],
        CACHE_MODE_DIRECT: ["max_output_tokens"],
    }


def test_matching_termination_classes_are_not_flagged() -> None:
    classes, diverged = _termination_classes(
        {
            CACHE_MODE_BF16: [_record(0, CACHE_MODE_BF16, "eos")],
            CACHE_MODE_DIRECT: [_record(0, CACHE_MODE_DIRECT, "eos")],
        },
        label="quality",
    )

    assert diverged is False
    assert classes == {CACHE_MODE_BF16: ["eos"], CACHE_MODE_DIRECT: ["eos"]}


def test_a_mode_without_termination_evidence_is_still_fatal() -> None:
    with pytest.raises(ExperimentWorkerError, match="missing termination evidence"):
        _termination_classes(
            {
                CACHE_MODE_BF16: [_record(0, CACHE_MODE_BF16, "eos")],
                CACHE_MODE_DIRECT: [],
            },
            label="quality",
        )


def test_seal_rejects_a_model_rewritten_after_stage_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact_root = tmp_path / "artifact"
    _, digest = _write_stage_zero_snapshot(artifact_root)
    rewritten = {**FINGERPRINT, "files": [{"path": "model.safetensors", "size_bytes": 1, "mtime_ns": 2}]}
    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment_worker.validate_offline_h100_inputs",
        lambda config, output_root, *, model_fingerprint=None: {
            "inputs_manifest_sha256": digest,
            "model": {"fingerprint": rewritten},
        },
    )

    with pytest.raises(ExperimentWorkerError, match="changed after stage 00"):
        _validate_data_stage_snapshot(object(), artifact_root, full_content=True)  # type: ignore[arg-type]
