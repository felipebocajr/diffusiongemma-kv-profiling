from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from dgkv.capture_io import atomic_write_json, sha256_file
from dgkv.int4_runtime.experiment import (
    ExperimentOrchestrationError,
    ProcessSpec,
    _initial_state,
    _plan_sha256,
    _run_logged_command,
    _run_process,
)
from dgkv.int4_runtime.failure_inspection import (
    FailureInspectionError,
    build_failure_report,
    classify_failure,
    inspect_artifact_failures,
    read_log_tail,
    write_failure_report,
)

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "h100_fp8_int4.yaml"
RELEASE = {
    "image_reference": "ghcr.io/felipebocajr/diffusiongemma-kv-profiling@sha256:" + "a" * 64,
    "source_commit": "b" * 40,
}


@pytest.mark.parametrize(
    ("line", "category"),
    (
        ("torch.OutOfMemoryError: CUDA out of memory", "gpu_out_of_memory"),
        ("OSError: No space left on device", "storage_exhausted"),
        ("DGKVBackendError: metadata missing", "runtime_contract"),
        ("ModuleNotFoundError: no module named vllm", "dependency_or_import"),
        ("RuntimeError: cudaErrorInvalidValue in Triton", "gpu_kernel"),
        ("[orchestrator] result validation failure", "result_contract"),
    ),
)
def test_failure_classifier_names_actionable_categories(line: str, category: str) -> None:
    actual, summary = classify_failure(["Traceback", line], returncode=1)

    assert actual == category
    assert line in summary


def test_failure_classifier_preserves_signal_evidence() -> None:
    category, summary = classify_failure([], returncode=-9)

    assert category == "process_signal"
    assert summary == "worker terminated by SIGKILL"


def test_log_tail_is_bounded_and_redacts_credentials(tmp_path: Path) -> None:
    log = tmp_path / "process.log"
    log.write_text(
        "old\n" * 100
        + "RUNPOD_API_KEY=secret-value\n"
        + "Authorization: Bearer another-secret\n"
        + "DGKVBackendError: metadata missing\n",
        encoding="utf-8",
    )

    tail = read_log_tail(log)

    assert len(tail) <= 80
    assert "secret-value" not in "\n".join(tail)
    assert "another-secret" not in "\n".join(tail)
    assert tail[-1] == "DGKVBackendError: metadata missing"


def test_failure_report_is_hash_bound_and_inspectable(tmp_path: Path) -> None:
    process_id = "03-numerical-validation"
    process_root = tmp_path / "processes" / process_id
    process_root.mkdir(parents=True)
    log = process_root / "process.log"
    log.write_text("DGKVBackendError: INT4 attention metadata is required\n", encoding="utf-8")
    report = build_failure_report(
        process_id=process_id,
        stage="numerical",
        mode="INT4_DEQUANT_BF16_VALIDATE",
        attempt=1,
        phase="worker_exit",
        log_path=log,
        log_path_relative=f"processes/{process_id}/process.log",
        started_at_utc="2026-09-18T10:00:00+00:00",
        finished_at_utc="2026-09-18T10:01:00+00:00",
        returncode=1,
    )
    report_path = process_root / "failures" / "attempt_01.json"
    digest = write_failure_report(report_path, report)
    state = {
        "processes": {
            process_id: {
                "status": "failed",
                "stage": "numerical",
                "mode": "INT4_DEQUANT_BF16_VALIDATE",
                "failures": [
                    {
                        "attempt": 1,
                        "phase": "worker_exit",
                        "category": report["category"],
                        "summary": report["summary"],
                        "path": str(report_path.relative_to(tmp_path)),
                        "sha256": digest,
                    }
                ],
            }
        }
    }
    atomic_write_json(tmp_path / "state.json", state)

    inspected = inspect_artifact_failures(tmp_path)

    assert inspected["failure_count"] == 1
    assert inspected["status_counts"] == {"failed": 1}
    assert inspected["failures"][0]["category"] == "runtime_contract"
    assert inspected["failures"][0]["summary"].startswith("DGKVBackendError:")

    report_path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(FailureInspectionError, match="hash changed"):
        inspect_artifact_failures(tmp_path)


def test_logged_worker_output_is_visible_and_persisted(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log_path = tmp_path / "process.log"
    with log_path.open("w", encoding="utf-8") as log:
        returncode = _run_logged_command(
            [sys.executable, "-c", "print('worker-visible-line')"],
            log,
        )

    assert returncode == 0
    assert "worker-visible-line" in capsys.readouterr().out
    assert "worker-visible-line" in log_path.read_text(encoding="utf-8")


def test_failure_inspection_rejects_a_legacy_log_escaping_through_parent_symlink(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifact"
    outside = tmp_path / "outside"
    artifact_root.mkdir()
    process_id = "03-numerical-validation"
    outside_log = outside / process_id / "process.log"
    outside_log.parent.mkdir(parents=True)
    outside_log.write_text("external secret\n", encoding="utf-8")
    (artifact_root / "processes").symlink_to(outside, target_is_directory=True)
    atomic_write_json(
        artifact_root / "state.json",
        {
            "processes": {
                process_id: {
                    "status": "running",
                    "stage": "numerical",
                    "mode": "INT4_DEQUANT_BF16_VALIDATE",
                }
            }
        },
    )

    with pytest.raises(FailureInspectionError, match="escapes the artifact root"):
        inspect_artifact_failures(artifact_root)


def test_orchestrator_persists_failed_attempt_and_actionable_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = ProcessSpec("03-numerical-validation", "numerical", "INT4_DEQUANT_BF16_VALIDATE")
    plan = (spec,)
    plan_sha = _plan_sha256(plan)
    config_sha = sha256_file(CONFIG)
    state = _initial_state(
        plan,
        release_identity=RELEASE,
        config_sha256=config_sha,
        process_plan_sha256=plan_sha,
    )

    def fail_worker(_command: list[str], log: object) -> int:
        log.write("DGKVBackendError: synthetic compatibility failure\n")
        log.flush()
        return 17

    monkeypatch.setattr("dgkv.int4_runtime.experiment._run_logged_command", fail_worker)

    with pytest.raises(ExperimentOrchestrationError, match="runtime_contract") as captured:
        _run_process(
            spec,
            config_path=CONFIG,
            artifact_root=tmp_path,
            state=state,
            release_identity=RELEASE,
            config_sha256=config_sha,
            process_plan_sha256=plan_sha,
        )

    assert str(tmp_path) in str(captured.value)
    assert "dgkv.int4_runtime.failure_inspection" in str(captured.value)
    persisted = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    record = persisted["processes"][spec.process_id]
    assert record["status"] == "failed"
    assert record["returncode"] == 17
    assert record["attempts"] == 1
    assert record["latest_failure"]["category"] == "runtime_contract"
    report_path = tmp_path / record["latest_failure"]["path"]
    assert sha256_file(report_path) == record["latest_failure"]["sha256"]


def test_failed_attempt_quarantines_its_result_so_resume_is_not_dead_ended(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker that writes a result and then dies must stay resumable.

    ``_write_result`` refuses to overwrite and resume refuses to bind a
    ``result.json`` belonging to a ``failed`` process, so leaving the file in
    place made the artifact root permanently unresumable.  The file is retained
    under ``failures/`` instead: evidence preserved, stage re-runnable.
    """
    spec = ProcessSpec("03-numerical-validation", "numerical", "INT4_DEQUANT_BF16_VALIDATE")
    plan = (spec,)
    plan_sha = _plan_sha256(plan)
    config_sha = sha256_file(CONFIG)
    state = _initial_state(
        plan,
        release_identity=RELEASE,
        config_sha256=config_sha,
        process_plan_sha256=plan_sha,
    )
    result_path = tmp_path / "processes" / spec.process_id / "result.json"

    def worker_dies_after_writing_its_result(_command: list[str], log: object) -> int:
        result_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(result_path, {"process_id": spec.process_id, "status": "complete"})
        log.write("Segmentation fault during CUDA teardown\n")
        log.flush()
        return 139

    monkeypatch.setattr(
        "dgkv.int4_runtime.experiment._run_logged_command",
        worker_dies_after_writing_its_result,
    )

    with pytest.raises(ExperimentOrchestrationError):
        _run_process(
            spec,
            config_path=CONFIG,
            artifact_root=tmp_path,
            state=state,
            release_identity=RELEASE,
            config_sha256=config_sha,
            process_plan_sha256=plan_sha,
        )

    assert not result_path.exists(), "the unbound result must not block a later resume"
    persisted = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    failure = persisted["processes"][spec.process_id]["latest_failure"]
    quarantined = tmp_path / failure["quarantined_result"]
    assert quarantined.is_file(), "the original result must be retained as evidence"
    assert json.loads(quarantined.read_text(encoding="utf-8"))["process_id"] == spec.process_id


def test_launch_failure_without_a_result_records_no_quarantine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = ProcessSpec("03-numerical-validation", "numerical", "INT4_DEQUANT_BF16_VALIDATE")
    plan = (spec,)
    plan_sha = _plan_sha256(plan)
    config_sha = sha256_file(CONFIG)
    state = _initial_state(
        plan,
        release_identity=RELEASE,
        config_sha256=config_sha,
        process_plan_sha256=plan_sha,
    )

    def fail_worker(_command: list[str], log: object) -> int:
        log.write("DGKVBackendError: synthetic compatibility failure\n")
        log.flush()
        return 17

    monkeypatch.setattr("dgkv.int4_runtime.experiment._run_logged_command", fail_worker)

    with pytest.raises(ExperimentOrchestrationError):
        _run_process(
            spec,
            config_path=CONFIG,
            artifact_root=tmp_path,
            state=state,
            release_identity=RELEASE,
            config_sha256=config_sha,
            process_plan_sha256=plan_sha,
        )

    persisted = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert "quarantined_result" not in persisted["processes"][spec.process_id]["latest_failure"]
