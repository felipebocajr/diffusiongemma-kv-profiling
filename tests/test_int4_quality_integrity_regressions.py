"""Integration-level regression coverage for resumable GSM8K quality artifacts."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dgkv.capture_io import atomic_write_json, atomic_write_text, sha256_file
from dgkv.int4_runtime.config import H100INT4Config, load_h100_int4_config
from dgkv.int4_runtime.experiment_worker import (
    QUALITY_CHECKPOINT_SCHEMA_VERSION,
    ExperimentWorkerError,
    _canonical_sha256,
    _extract_gsm8k_answer,
    _quality_expected_answer,
    _quality_identity,
    _quality_question_sha256,
    _run_quality,
    _validate_quality_record,
    _validate_quality_result,
)
from dgkv.int4_runtime.layout import CACHE_MODE_BF16
from dgkv.v1_test_benchmark import token_ids_sha256

ROOT = Path(__file__).parents[1]
CONFIG_PATH = ROOT / "configs" / "h100_fp8_int4.yaml"
RELEASE = {
    "image_reference": "ghcr.io/felipebocajr/diffusiongemma-kv-profiling@sha256:" + "a" * 64,
    "source_commit": "b" * 40,
}


def _config(*, examples: int = 2) -> H100INT4Config:
    return replace(load_h100_int4_config(CONFIG_PATH), gsm8k_expected_examples=examples)


def _rows() -> list[dict[str, str | int]]:
    return [
        {"index": 0, "question": "What is one plus one?", "answer": "#### 2"},
        {"index": 1, "question": "What is three plus four?", "answer": "#### 7"},
    ]


def _gsm8k_identity() -> dict[str, str]:
    return {"sha256": "c" * 64, "manifest_sha256": "d" * 64}


def _quality_identity_for(
    config: H100INT4Config,
    *,
    mode: str = CACHE_MODE_BF16,
) -> dict[str, Any]:
    return _quality_identity(
        config,
        mode,
        {"runtime": RELEASE},
        _gsm8k_identity(),
        examples=config.gsm8k_expected_examples,
    )


def _write_telemetry(path: Path) -> None:
    atomic_write_text(path, "{}\n")


def _record(
    row: dict[str, str | int],
    *,
    identity_sha256: str,
    telemetry_path: Path,
    request_id: str,
    token_ids: list[int] | None = None,
    finish_reason: str = "eos",
    stop_reason: str = "",
    termination_kind: str = "eos",
) -> dict[str, Any]:
    tokens = [1] if token_ids is None else token_ids
    expected = _quality_expected_answer(row)
    generated_text = f"Reasoning.\n#### {expected}"
    predicted, method = _extract_gsm8k_answer(generated_text)
    return {
        "schema_version": QUALITY_CHECKPOINT_SCHEMA_VERSION,
        "index": row["index"],
        "mode": CACHE_MODE_BF16,
        "checkpoint_identity_sha256": identity_sha256,
        "question_sha256": _quality_question_sha256(row),
        "expected_answer": expected,
        "predicted_answer": predicted,
        "extraction_method": method,
        "exact_match": predicted == expected,
        "generated_text": generated_text,
        "generated_token_ids": tokens,
        "generated_token_ids_sha256": token_ids_sha256(tokens),
        "finalized_output_tokens": len(tokens),
        "finish_reason": finish_reason,
        "stop_reason": stop_reason,
        "termination_kind": termination_kind,
        "telemetry_request_id": request_id,
        "telemetry_path": str(telemetry_path),
        "int4_runtime": None,
        "int4_contract_violation": None,
    }


def _build_quality_artifacts(
    artifact_root: Path,
    config: H100INT4Config,
    *,
    process_id: str = "25-quality-kv_bf16",
    jsonl_records: list[dict[str, Any]] | None = None,
    checkpoint_records: list[dict[str, Any]] | None = None,
    mechanism_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, str | int]]]:
    rows = _rows()
    assert config.gsm8k_expected_examples == len(rows)
    process_root = artifact_root / "processes" / process_id
    telemetry_path = process_root / "quality_telemetry_attempt_01.jsonl"
    _write_telemetry(telemetry_path)
    identity = _quality_identity_for(config)
    identity_sha256 = _canonical_sha256(identity)
    records = [
        _record(
            row,
            identity_sha256=identity_sha256,
            telemetry_path=telemetry_path,
            request_id=f"request-{row['index']}",
        )
        for row in rows
    ]
    atomic_records = records if checkpoint_records is None else checkpoint_records
    for record in atomic_records:
        atomic_write_json(
            process_root / "per_example" / f"{int(record['index']):04d}.json",
            record,
        )
    serialized_records = records if jsonl_records is None else jsonl_records
    jsonl_path = process_root / "per_example.jsonl"
    atomic_write_text(
        jsonl_path,
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in serialized_records),
    )
    checkpoint_path = process_root / "quality_checkpoint_manifest.json"
    checkpoint = {
        "schema_version": QUALITY_CHECKPOINT_SCHEMA_VERSION,
        "identity": identity,
        "identity_sha256": identity_sha256,
        "expected_examples": len(rows),
    }
    atomic_write_json(checkpoint_path, checkpoint)
    mechanism_path = process_root / "quality_mechanism_summary.json"
    mechanism = {
        "schema_version": QUALITY_CHECKPOINT_SCHEMA_VERSION,
        "stage": "quality",
        "mode": CACHE_MODE_BF16,
        "requests": len(rows),
        "all_request_contracts_valid": True,
        "int4_contract_violations": [],
        "int4_contract_violation_limit": 2,
        "termination_kinds": {"eos": len(rows)},
        "checkpoint_manifest_path": str(checkpoint_path),
        "checkpoint_manifest_sha256": sha256_file(checkpoint_path),
        "telemetry_files": [{"path": str(telemetry_path), "sha256": sha256_file(telemetry_path)}],
    }
    if mechanism_overrides:
        mechanism.update(mechanism_overrides)
    atomic_write_json(mechanism_path, mechanism)
    result = {
        "process_id": process_id,
        "mode": CACHE_MODE_BF16,
        "examples": len(rows),
        "correct": len(rows),
        "exact_match": 1.0,
        "per_example_path": str(jsonl_path),
        "per_example_sha256": sha256_file(jsonl_path),
        "quality_checkpoint_manifest_path": str(checkpoint_path),
        "quality_checkpoint_manifest_sha256": sha256_file(checkpoint_path),
        "quality_mechanism_summary_path": str(mechanism_path),
        "quality_mechanism_summary_sha256": sha256_file(mechanism_path),
        "telemetry_files": mechanism["telemetry_files"],
        "termination_kinds": {"eos": len(rows)},
        "release_identity": RELEASE,
        "runtime": {"enforce_eager": True, "cuda_graph_replay": False},
    }
    return result, rows


def test_quality_record_rejects_a_termination_kind_inconsistent_with_its_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = _rows()[0]
    telemetry = tmp_path / "processes" / "quality" / "quality_telemetry_attempt_01.jsonl"
    _write_telemetry(telemetry)
    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment_worker._quality_telemetry", lambda *_: ({}, None)
    )
    record = _record(
        row,
        identity_sha256="a" * 64,
        telemetry_path=telemetry,
        request_id="request-0",
        token_ids=[999],
        finish_reason="",
        stop_reason="",
        termination_kind="eos",
    )

    with pytest.raises(ExperimentWorkerError):
        _validate_quality_record(
            record,
            row,
            mode=CACHE_MODE_BF16,
            config=_config(),
            identity_sha256="a" * 64,
            artifact_root=tmp_path,
        )


def test_quality_rebuilds_jsonl_in_canonical_order_and_keeps_attempt_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    artifact_root = tmp_path / "artifact"
    process_root = artifact_root / "processes" / "25-quality-kv_bf16"
    first_attempt = process_root / "quality_telemetry_attempt_01.jsonl"
    _write_telemetry(first_attempt)
    identity_sha256 = _canonical_sha256(_quality_identity_for(config))
    rows = _rows()
    atomic_write_json(
        process_root / "per_example" / "0001.json",
        _record(
            rows[1],
            identity_sha256=identity_sha256,
            telemetry_path=first_attempt,
            request_id="resumed-request-1",
        ),
    )

    class _FakeTokenizer:
        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: object) -> str:
            assert kwargs == {"tokenize": False, "add_generation_prompt": True}
            return "<bos><|turn>user\n" + messages[0]["content"] + "<turn|>\n<|turn>model\n"

        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            assert add_special_tokens is False
            return [2, len(text)]

    class _FakeLLM:
        def generate(self, prompt: dict[str, list[int]], sampling: object, *, use_tqdm: bool) -> list[Any]:
            del sampling, use_tqdm
            assert prompt["prompt_token_ids"][0] == 2
            current_attempt = Path(os.environ["DGKV_V1_TELEMETRY_PATH"])
            _write_telemetry(current_attempt)
            completion = SimpleNamespace(
                token_ids=[1], text="One plus one.\n#### 2", finish_reason="eos", stop_reason=""
            )
            return [SimpleNamespace(request_id="new-request-0", outputs=[completion])]

    initialized = {
        "llm": _FakeLLM(),
        "tokenizer": _FakeTokenizer(),
        "sampling": object(),
        "runtime": RELEASE,
    }
    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment_worker._initialize_engine", lambda *_: initialized
    )
    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment_worker._gsm8k_rows", lambda _: (rows, _gsm8k_identity())
    )
    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment_worker._quality_telemetry", lambda *_: ({}, None)
    )

    result = _run_quality(config, CACHE_MODE_BF16, process_root, artifact_root, "formal")
    assert result["benchmark"] == "gsm8k"
    assert result["correct"] == 2

    ordered = [
        json.loads(line)
        for line in Path(str(result["per_example_path"])).read_text(encoding="utf-8").splitlines()
    ]
    assert [record["index"] for record in ordered] == [0, 1]
    assert ordered[1]["telemetry_path"] == str(first_attempt)
    mechanism = json.loads(
        Path(str(result["quality_mechanism_summary_path"])).read_text(encoding="utf-8")
    )
    assert [Path(item["path"]).name for item in mechanism["telemetry_files"]] == [
        "quality_telemetry_attempt_01.jsonl",
        "quality_telemetry_attempt_02.jsonl",
    ]


@pytest.mark.parametrize("fault", ("ordered_checkpoint_mismatch", "duplicate_request_id"))
def test_quality_aggregate_rejects_atomic_checkpoint_and_request_id_faults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    config = _config()
    monkeypatch.setattr("dgkv.int4_runtime.experiment_worker._gsm8k_rows", lambda _: (_rows(), _gsm8k_identity()))
    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment_worker._quality_telemetry", lambda *_: ({}, None)
    )
    provisional_result, rows = _build_quality_artifacts(tmp_path, config)
    process_root = tmp_path / "processes" / str(provisional_result["process_id"])
    identity_sha256 = _canonical_sha256(_quality_identity_for(config))
    telemetry = process_root / "quality_telemetry_attempt_01.jsonl"
    records = [
        _record(
            row,
            identity_sha256=identity_sha256,
            telemetry_path=telemetry,
            request_id=f"request-{row['index']}",
        )
        for row in rows
    ]
    if fault == "ordered_checkpoint_mismatch":
        altered = {**records[0], "telemetry_request_id": "different-request-0"}
        atomic_write_text(
            process_root / "per_example.jsonl",
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in [altered, records[1]]),
        )
    else:
        duplicate = {**records[1], "telemetry_request_id": str(records[0]["telemetry_request_id"])}
        atomic_write_json(process_root / "per_example" / "0001.json", duplicate)
        atomic_write_text(
            process_root / "per_example.jsonl",
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in [records[0], duplicate]),
        )
    provisional_result["per_example_sha256"] = sha256_file(process_root / "per_example.jsonl")

    with pytest.raises(ExperimentWorkerError):
        _validate_quality_result(
            tmp_path,
            config,
            provisional_result,
            expected_examples=config.gsm8k_expected_examples,
        )


def test_quality_aggregate_rejects_a_summary_detached_from_its_checkpoint_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    monkeypatch.setattr("dgkv.int4_runtime.experiment_worker._gsm8k_rows", lambda _: (_rows(), _gsm8k_identity()))
    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment_worker._quality_telemetry", lambda *_: ({}, None)
    )
    result, _ = _build_quality_artifacts(
        tmp_path,
        config,
        mechanism_overrides={
            "checkpoint_manifest_path": "processes/wrong/quality_checkpoint_manifest.json",
            "checkpoint_manifest_sha256": "0" * 64,
        },
    )
    mechanism_path = Path(str(result["quality_mechanism_summary_path"]))
    result["quality_mechanism_summary_sha256"] = sha256_file(mechanism_path)

    with pytest.raises(ExperimentWorkerError):
        _validate_quality_result(
            tmp_path,
            config,
            result,
            expected_examples=config.gsm8k_expected_examples,
        )


def test_quality_aggregate_rejects_a_non_eager_runtime_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment_worker._gsm8k_rows", lambda _: (_rows(), _gsm8k_identity())
    )
    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment_worker._quality_telemetry", lambda *_: ({}, None)
    )
    result, _ = _build_quality_artifacts(tmp_path, config)
    result["runtime"] = {"enforce_eager": False, "cuda_graph_replay": True}

    with pytest.raises(ExperimentWorkerError, match="eager graph policy"):
        _validate_quality_result(
            tmp_path,
            config,
            result,
            expected_examples=config.gsm8k_expected_examples,
        )


def test_quality_aggregate_rejects_outer_telemetry_references_that_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stage result repeats the sealed telemetry references for early validation."""
    config = _config()
    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment_worker._gsm8k_rows", lambda _: (_rows(), _gsm8k_identity())
    )
    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment_worker._quality_telemetry", lambda *_: ({}, None)
    )
    result, _ = _build_quality_artifacts(tmp_path, config)
    result["telemetry_files"] = []

    with pytest.raises(ExperimentWorkerError, match="result telemetry files"):
        _validate_quality_result(
            tmp_path,
            config,
            result,
            expected_examples=config.gsm8k_expected_examples,
        )
