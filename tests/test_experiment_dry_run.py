"""CPU dry run of the whole 29-process orchestration.

Nothing in the suite drove ``run_experiment`` itself, so the inter-stage
contract — dependency validation, resume, finalization — was only ever proven
on the H100 at USD 3.49/h, one stage at a time, and only as far as the first
failure.  These tests substitute the single seam where a worker subprocess is
created and run the real orchestrator over the real 29-process plan.

The worker stand-in writes the same schema-v2 envelope a real stage writes; it
deliberately does not simulate the measurements, so this covers orchestration,
not numerics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dgkv.capture_io import atomic_write_json, atomic_write_text, sha256_file
from dgkv.int4_runtime import experiment as experiment_module
from dgkv.int4_runtime.experiment import (
    CHECKSUM_NAME,
    ExperimentOrchestrationError,
    ProcessSpec,
    build_process_plan,
    run_experiment,
)
from dgkv.integrity import verify_finalized_h100_int4_artifact

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "h100_fp8_int4.yaml"
RELEASE = {
    "image_reference": "ghcr.io/felipebocajr/diffusiongemma-kv-profiling@sha256:" + "a" * 64,
    "source_commit": "b" * 40,
}
_REPORT_ARTIFACTS = (
    ("profile_csv", "profile.csv"),
    ("profile_steps_csv", "profile_steps.csv"),
    ("profile_components_csv", "profile_components.csv"),
    ("profile_summary_csv", "profile_summary.csv"),
    ("profile_denoise_by_prefix_plot", "plots/profile_denoise_by_prefix.png"),
    ("profile_causal_append_plot", "plots/profile_causal_append.png"),
    ("profile_end_to_end_plot", "plots/profile_end_to_end.png"),
)
_AGGREGATE_ARTIFACTS = (
    ("summary", "summary.json"),
    ("throughput_csv", "throughput.csv"),
    ("memory_csv", "memory.csv"),
    *_REPORT_ARTIFACTS,
    ("numerical_error_csv", "numerical_error.csv"),
    ("changed_examples", "quality_changed.jsonl"),
    ("humaneval_changed_examples", "quality_humaneval_changed.jsonl"),
    ("quality_mechanism_summary", "quality_mechanism_summary.json"),
)


def _worker_payload(root: Path, spec: ProcessSpec) -> dict[str, Any]:
    """Build the result envelope a real worker writes for this stage."""
    payload: dict[str, Any] = {"stage": spec.stage}
    if spec.mode is not None:
        payload["mode"] = spec.mode
    if spec.capacity is not None:
        payload["token_capacity"] = spec.capacity
    if spec.profile_cuda:
        payload["profile_cuda"] = True
    if spec.benchmark is not None:
        payload["benchmark"] = spec.benchmark
    referenced = {
        "profile-report": _REPORT_ARTIFACTS,
        "aggregate": _AGGREGATE_ARTIFACTS,
    }.get(spec.stage, ())
    for field, name in referenced:
        path = root / "results" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            atomic_write_text(path, "mock\n")
        payload[field] = str(path)
        payload[f"{field}_sha256"] = sha256_file(path)
    return payload


class _WorkerDouble:
    """Stands in for ``_run_logged_command`` and records what the plan ran."""

    def __init__(self, root: Path, plan: tuple[ProcessSpec, ...]) -> None:
        self._root = root
        self._by_id = {spec.process_id: spec for spec in plan}
        self.ran: list[str] = []
        self.fail_at: dict[str, str] = {}

    def __call__(self, command: list[str], log: Any) -> int:
        process_root = Path(command[command.index("--process-root") + 1])
        spec = self._by_id[process_root.name]
        self.ran.append(spec.process_id)
        mode = self.fail_at.get(spec.process_id)
        if mode == "crash":
            log.write("DGKVBackendError: synthetic stage failure\n")
            log.flush()
            return 17
        if mode == "die_after_writing_result":
            atomic_write_json(
                process_root / "result.json", _worker_payload(self._root, spec)
            )
            log.write("Segmentation fault during CUDA teardown\n")
            log.flush()
            return 139
        atomic_write_json(process_root / "result.json", _worker_payload(self._root, spec))
        log.write(f"[worker] {spec.process_id} complete\n")
        log.flush()
        return 0


@pytest.fixture
def dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Neutralise the pod-only gates, then run the real orchestrator."""
    root = tmp_path / "artifacts" / "h100-fp8-int4-dryrun"
    # Result references are checked against this root; the mount-type gate is
    # bypassed separately through _artifact_root below.
    monkeypatch.setenv("DGKV_PERSISTENT_ROOT", str(tmp_path))
    monkeypatch.setattr(experiment_module, "_validated_release_identity", lambda: dict(RELEASE))
    monkeypatch.setattr(experiment_module, "_artifact_root", lambda value: Path(value).resolve())
    plan = build_process_plan(CONFIG)
    worker = _WorkerDouble(root, plan)
    monkeypatch.setattr(experiment_module, "_run_logged_command", worker)

    def launch(*, resume: bool = False) -> Path:
        return run_experiment(CONFIG, artifact_root=root, resume=resume)

    return SimpleDryRun(root=root, plan=plan, worker=worker, launch=launch)


class SimpleDryRun:
    def __init__(self, *, root: Path, plan: tuple[ProcessSpec, ...], worker: _WorkerDouble, launch: Any):
        self.root = root
        self.plan = plan
        self.worker = worker
        self.launch = launch

    def statuses(self) -> dict[str, str]:
        state = json.loads((self.root / "state.json").read_text(encoding="utf-8"))
        return {name: record["status"] for name, record in state["processes"].items()}


def test_the_canonical_plan_is_twenty_nine_processes(dry_run: SimpleDryRun) -> None:
    assert len(dry_run.plan) == 29


def test_full_plan_runs_end_to_end_and_seals_the_artifact(dry_run: SimpleDryRun) -> None:
    dry_run.launch()

    assert dry_run.worker.ran == [spec.process_id for spec in dry_run.plan]
    assert set(dry_run.statuses().values()) == {"complete"}
    assert (dry_run.root / CHECKSUM_NAME).is_file()
    verify_finalized_h100_int4_artifact(dry_run.root)


def test_a_mid_plan_failure_stops_the_run_and_leaves_successors_untouched(
    dry_run: SimpleDryRun,
) -> None:
    dry_run.worker.fail_at["03-numerical-validation"] = "crash"

    with pytest.raises(ExperimentOrchestrationError, match="03-numerical-validation"):
        dry_run.launch()

    assert dry_run.worker.ran == [
        "00-data-stage",
        "01-preflight",
        "02-kernel-validation",
        "03-numerical-validation",
    ]
    statuses = dry_run.statuses()
    assert statuses["03-numerical-validation"] == "failed"
    assert statuses["04-direct-parity"] == "pending"
    assert not (dry_run.root / CHECKSUM_NAME).exists()


def test_resume_reruns_only_the_failed_stage_and_its_successors(
    dry_run: SimpleDryRun,
) -> None:
    dry_run.worker.fail_at["03-numerical-validation"] = "crash"
    with pytest.raises(ExperimentOrchestrationError):
        dry_run.launch()

    dry_run.worker.fail_at.clear()
    dry_run.worker.ran.clear()
    dry_run.launch(resume=True)

    assert "00-data-stage" not in dry_run.worker.ran, "completed stages must not re-run"
    assert dry_run.worker.ran[0] == "03-numerical-validation"
    assert len(dry_run.worker.ran) == 26
    assert set(dry_run.statuses().values()) == {"complete"}
    verify_finalized_h100_int4_artifact(dry_run.root)


def test_resume_recovers_from_a_worker_that_died_after_writing_its_result(
    dry_run: SimpleDryRun,
) -> None:
    """The dead-end this suite exists to prevent.

    ``_write_result`` refuses to overwrite and resume refuses to bind a result
    belonging to a ``failed`` process, so an unbound ``result.json`` used to
    make the artifact root permanently unresumable.
    """
    dry_run.worker.fail_at["15-throughput-1-kv_f16"] = "die_after_writing_result"
    with pytest.raises(ExperimentOrchestrationError):
        dry_run.launch()

    quarantined = sorted(
        (dry_run.root / "processes" / "15-throughput-1-kv_f16" / "failures").glob(
            "*.result.json"
        )
    )
    assert len(quarantined) == 1, "the unbound result must be retained as evidence"

    dry_run.worker.fail_at.clear()
    dry_run.launch(resume=True)

    assert set(dry_run.statuses().values()) == {"complete"}
    verify_finalized_h100_int4_artifact(dry_run.root)
