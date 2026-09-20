"""CPU coverage for schema-v2 orchestration and parent-side finalization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dgkv.capture_io import atomic_write_json, atomic_write_text, sha256_file
from dgkv.int4_runtime.experiment import (
    CHECKSUM_NAME,
    CONFIG_SNAPSHOT_NAME,
    LOCK_NAME,
    ExperimentOrchestrationError,
    ProcessSpec,
    _artifact_lock,
    _artifact_root,
    _ensure_predecessors_complete,
    _finalize,
    _initial_state,
    _new_manifest,
    _plan_sha256,
    _record_complete,
    _validate_complete_record,
    _validate_manifest,
    _validate_result_envelope,
    _validate_result_references,
    _validate_worker_payload,
    _verify_sha256sums,
    build_process_plan,
)
from dgkv.int4_runtime.experiment_worker import (
    ExperimentWorkerError,
    _completed_results,
    _manifest_context,
)
from dgkv.int4_runtime.input_stage import InputStageError
from dgkv.integrity import _h100_process_payload, verify_finalized_h100_int4_artifact

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "h100_fp8_int4.yaml"
RELEASE = {"image_reference": "image@sha256:" + "a" * 64, "source_commit": "b" * 40}
CONFIG_SHA = "c" * 64
H100_RELEASE = {
    "image_reference": "ghcr.io/felipebocajr/diffusiongemma-kv-profiling@sha256:"
    + "a" * 64,
    "source_commit": "b" * 40,
}


@pytest.fixture(autouse=True)
def _persistent_root_for_result_reference_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DGKV_PERSISTENT_ROOT", str(tmp_path))


def _complete_raw_result(
    root: Path,
    spec: ProcessSpec,
    state: dict[str, object],
    plan_sha: str,
    config_sha: str = CONFIG_SHA,
    release_identity: dict[str, str] = RELEASE,
) -> None:
    result = root / "processes" / spec.process_id / "result.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {"stage": spec.stage}
    if spec.mode is not None:
        payload["mode"] = spec.mode
    if spec.capacity is not None:
        payload["token_capacity"] = spec.capacity
    if spec.profile_cuda:
        payload["profile_cuda"] = True
    if spec.benchmark is not None:
        payload["benchmark"] = spec.benchmark
    if spec.stage == "profile-report":
        results_dir = root / "results"
        plots_dir = results_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        for field, name in (
            ("profile_csv", "profile.csv"),
            ("profile_steps_csv", "profile_steps.csv"),
            ("profile_components_csv", "profile_components.csv"),
            ("profile_summary_csv", "profile_summary.csv"),
            ("profile_denoise_by_prefix_plot", "plots/profile_denoise_by_prefix.png"),
            ("profile_causal_append_plot", "plots/profile_causal_append.png"),
            ("profile_end_to_end_plot", "plots/profile_end_to_end.png"),
        ):
            path = results_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                atomic_write_text(path, "mock\n")
            payload[field] = str(path)
            payload[f"{field}_sha256"] = sha256_file(path)
    elif spec.stage == "aggregate":
        results_dir = root / "results"
        plots_dir = results_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        for field, name in (
            ("summary", "summary.json"),
            ("throughput_csv", "throughput.csv"),
            ("memory_csv", "memory.csv"),
            ("profile_csv", "profile.csv"),
            ("profile_steps_csv", "profile_steps.csv"),
            ("profile_components_csv", "profile_components.csv"),
            ("profile_summary_csv", "profile_summary.csv"),
            ("profile_denoise_by_prefix_plot", "plots/profile_denoise_by_prefix.png"),
            ("profile_causal_append_plot", "plots/profile_causal_append.png"),
            ("profile_end_to_end_plot", "plots/profile_end_to_end.png"),
            ("numerical_error_csv", "numerical_error.csv"),
            ("changed_examples", "quality_changed.jsonl"),
            ("humaneval_changed_examples", "quality_humaneval_changed.jsonl"),
            ("quality_mechanism_summary", "quality_mechanism_summary.json"),
        ):
            path = results_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                atomic_write_text(path, "mock\n")
            payload[field] = str(path)
            payload[f"{field}_sha256"] = sha256_file(path)
    atomic_write_json(result, payload)
    _record_complete(
        spec,
        artifact_root=root,
        state=state,  # type: ignore[arg-type]
        release_identity=release_identity,
        config_sha256=config_sha,
        process_plan_sha256=plan_sha,
    )


def _finalizable_root(
    tmp_path: Path,
    *,
    include_aggregate: bool = False,
) -> tuple[ProcessSpec, tuple[ProcessSpec, ...], dict[str, object], str, str]:
    """Build the smallest sealed-root candidate without invoking a worker."""
    spec = ProcessSpec("00-data", "data")
    plan = (
        spec,
        ProcessSpec("01-aggregate", "aggregate", depends_on=(spec.process_id,)),
    ) if include_aggregate else (spec,)
    plan_sha = _plan_sha256(plan)
    config_sha = sha256_file(CONFIG)
    atomic_write_text(
        tmp_path / CONFIG_SNAPSHOT_NAME,
        CONFIG.read_text(encoding="utf-8"),
    )
    state = _initial_state(
        plan,
        release_identity=RELEASE,
        config_sha256=config_sha,
        process_plan_sha256=plan_sha,
    )
    atomic_write_json(
        tmp_path / "run_manifest.json",
        _new_manifest(
            config_path=CONFIG,
            plan=plan,
            release_identity=RELEASE,
            config_sha256=config_sha,
            process_plan_sha256=plan_sha,
        ),
    )
    log = tmp_path / "processes" / spec.process_id / "process.log"
    atomic_write_text(log, "worker exited\n")
    _complete_raw_result(tmp_path, spec, state, plan_sha, config_sha)
    return spec, plan, state, plan_sha, config_sha


def _finalized_h100_root(tmp_path: Path) -> tuple[tuple[ProcessSpec, ...], dict[str, object]]:
    """Create a complete canonical envelope set without invoking GPU workers."""
    plan = build_process_plan(CONFIG)
    plan_sha = _plan_sha256(plan)
    config_sha = sha256_file(CONFIG)
    atomic_write_text(tmp_path / CONFIG_SNAPSHOT_NAME, CONFIG.read_text(encoding="utf-8"))
    state = _initial_state(
        plan,
        release_identity=H100_RELEASE,
        config_sha256=config_sha,
        process_plan_sha256=plan_sha,
    )
    atomic_write_json(
        tmp_path / "run_manifest.json",
        _new_manifest(
            config_path=CONFIG,
            plan=plan,
            release_identity=H100_RELEASE,
            config_sha256=config_sha,
            process_plan_sha256=plan_sha,
        ),
    )
    for spec in plan:
        _complete_raw_result(
            tmp_path,
            spec,
            state,
            plan_sha,
            config_sha,
            release_identity=H100_RELEASE,
        )
        state["processes"][spec.process_id]["returncode"] = 0  # type: ignore[index]
    _finalize(
        artifact_root=tmp_path,
        state=state,
        plan=plan,
        release_identity=H100_RELEASE,
        config_sha256=config_sha,
        process_plan_sha256=plan_sha,
    )
    return plan, state


def test_plan_models_the_full_validated_predecessor_chain() -> None:
    plan = build_process_plan(CONFIG)
    by_id = {spec.process_id: spec for spec in plan}

    assert by_id["01-preflight"].depends_on == ("00-data-stage",)
    assert by_id["02-baseline-kv_bf16"].depends_on == ("01-preflight",)
    assert by_id["03-kernel-validation"].depends_on == ("01-preflight",)
    assert by_id["04-numerical-validation"].depends_on == ("03-kernel-validation",)
    assert by_id["05-direct-generation"].depends_on == ("04-numerical-validation",)
    for spec in plan:
        if spec.stage == "memory":
            expected = "01-preflight" if spec.mode == "KV_BF16" else "03-kernel-validation"
            assert spec.depends_on == (expected,)
    assert plan[-1].stage == "aggregate"
    assert set(plan[-1].depends_on) == {spec.process_id for spec in plan[:-1]}


def test_manifest_rejects_release_or_plan_identity_drift() -> None:
    plan = (ProcessSpec("00-data-stage", "data"),)
    plan_sha = _plan_sha256(plan)
    manifest = _new_manifest(
        config_path=CONFIG,
        plan=plan,
        release_identity=RELEASE,
        config_sha256=CONFIG_SHA,
        process_plan_sha256=plan_sha,
    )
    _validate_manifest(
        manifest,
        plan=plan,
        release_identity=RELEASE,
        config_sha256=CONFIG_SHA,
        process_plan_sha256=plan_sha,
    )
    manifest["release_identity"] = {**RELEASE, "source_commit": "d" * 40}

    with pytest.raises(ExperimentOrchestrationError, match="release_identity"):
        _validate_manifest(
            manifest,
            plan=plan,
            release_identity=RELEASE,
            config_sha256=CONFIG_SHA,
            process_plan_sha256=plan_sha,
        )


def test_result_envelope_binds_the_full_process_spec() -> None:
    spec = ProcessSpec("05-profile", "profile", "KV_BF16", profile_cuda=True)
    state = _initial_state(
        (spec,),
        release_identity=RELEASE,
        config_sha256=CONFIG_SHA,
        process_plan_sha256=_plan_sha256((spec,)),
    )
    root = Path.cwd() / ".pytest-result-envelope-unused"
    # Construct the deterministic envelope through a temporary root instead
    # of invoking a worker or GPU process.
    del root
    payload = {
        "schema_version": 2,
        "process_id": spec.process_id,
        "stage": spec.stage,
        "mode": spec.mode,
        "capacity": spec.capacity,
        "profile_cuda": True,
        "process_spec": {
            "process_id": spec.process_id,
            "stage": spec.stage,
            "mode": spec.mode,
            "capacity": spec.capacity,
            "profile_cuda": True,
            "depends_on": [],
            "run_kind": "formal",
        },
        "release_identity": RELEASE,
        "config_sha256": CONFIG_SHA,
        "process_plan_sha256": _plan_sha256((spec,)),
    }
    del state
    _validate_result_envelope(
        payload,
        spec=spec,
        release_identity=RELEASE,
        config_sha256=CONFIG_SHA,
        process_plan_sha256=_plan_sha256((spec,)),
    )
    payload["process_spec"] = {**payload["process_spec"], "profile_cuda": False}  # type: ignore[arg-type]

    with pytest.raises(ExperimentOrchestrationError, match="process_spec"):
        _validate_result_envelope(
            payload,
            spec=spec,
            release_identity=RELEASE,
            config_sha256=CONFIG_SHA,
            process_plan_sha256=_plan_sha256((spec,)),
        )


def test_stage_dependency_validation_walks_the_full_chain(tmp_path: Path) -> None:
    first = ProcessSpec("00-data", "data")
    second = ProcessSpec("01-preflight", "preflight", "KV_BF16", depends_on=(first.process_id,))
    third = ProcessSpec("02-kernels", "kernels", depends_on=(second.process_id,))
    plan = (first, second, third)
    plan_sha = _plan_sha256(plan)
    state = _initial_state(
        plan,
        release_identity=RELEASE,
        config_sha256=CONFIG_SHA,
        process_plan_sha256=plan_sha,
    )
    _complete_raw_result(tmp_path, second, state, plan_sha)

    with pytest.raises(ExperimentOrchestrationError, match="00-data is not complete"):
        _ensure_predecessors_complete(
            third,
            artifact_root=tmp_path,
            state=state,
            plan_by_id={spec.process_id: spec for spec in plan},
            release_identity=RELEASE,
            config_sha256=CONFIG_SHA,
            process_plan_sha256=plan_sha,
        )


def test_recovered_result_is_eligible_for_aggregate_loading(tmp_path: Path) -> None:
    """A validated orphan result carries the success state aggregate requires."""
    spec, _plan, state, plan_sha, config_sha = _finalizable_root(
        tmp_path,
        include_aggregate=True,
    )
    record = state["processes"][spec.process_id]  # type: ignore[index]
    record["status"] = "running"  # type: ignore[index]
    record["attempts"] = 2  # type: ignore[index]
    record["current_attempt"] = 2  # type: ignore[index]
    record.pop("result", None)  # type: ignore[union-attr]
    record.pop("result_sha256", None)  # type: ignore[union-attr]
    record.pop("returncode", None)  # type: ignore[union-attr]

    _record_complete(
        spec,
        artifact_root=tmp_path,
        state=state,  # type: ignore[arg-type]
        release_identity=RELEASE,
        config_sha256=config_sha,
        process_plan_sha256=plan_sha,
        recovered=True,
    )
    recovered = state["processes"][spec.process_id]  # type: ignore[index]
    assert recovered["returncode"] == 0  # type: ignore[index]
    assert recovered["recovered_on_resume"] is True  # type: ignore[index]
    assert isinstance(recovered["recovered_at_utc"], str)  # type: ignore[index]
    assert recovered["successful_attempt"] == 2  # type: ignore[index]
    assert "current_attempt" not in recovered
    atomic_write_json(tmp_path / "state.json", state)

    manifest, completed = _completed_results(tmp_path)

    assert manifest["schema_version"] == 2
    assert [entry[1]["process_id"] for entry in completed] == [spec.process_id]


def test_parent_finalizer_seals_after_result_and_log_then_can_recover_missing_sums(
    tmp_path: Path,
) -> None:
    spec = ProcessSpec("00-data", "data")
    plan = (spec,)
    plan_sha = _plan_sha256(plan)
    config_sha = sha256_file(CONFIG)
    atomic_write_text(
        tmp_path / CONFIG_SNAPSHOT_NAME,
        CONFIG.read_text(encoding="utf-8"),
    )
    state = _initial_state(
        plan,
        release_identity=RELEASE,
        config_sha256=config_sha,
        process_plan_sha256=plan_sha,
    )
    atomic_write_json(
        tmp_path / "run_manifest.json",
        _new_manifest(
            config_path=CONFIG,
            plan=plan,
            release_identity=RELEASE,
            config_sha256=config_sha,
            process_plan_sha256=plan_sha,
        ),
    )
    log = tmp_path / "processes" / spec.process_id / "process.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("worker exited\n", encoding="utf-8")
    _complete_raw_result(tmp_path, spec, state, plan_sha, config_sha)

    _finalize(
        artifact_root=tmp_path,
        state=state,
        plan=plan,
        release_identity=RELEASE,
        config_sha256=config_sha,
        process_plan_sha256=plan_sha,
    )
    assert (tmp_path / CHECKSUM_NAME).is_file()
    _verify_sha256sums(tmp_path)

    # A crash between the final state write and checksum write is recoverable;
    # the parent only regenerates the missing manifest after revalidating all
    # immutable results.
    (tmp_path / CHECKSUM_NAME).unlink()
    _finalize(
        artifact_root=tmp_path,
        state=state,
        plan=plan,
        release_identity=RELEASE,
        config_sha256=config_sha,
        process_plan_sha256=plan_sha,
    )
    _verify_sha256sums(tmp_path)


def test_artifact_root_lock_rejects_a_concurrent_resume(tmp_path: Path) -> None:
    with _artifact_lock(tmp_path), pytest.raises(
        ExperimentOrchestrationError, match="already being orchestrated"
    ), _artifact_lock(tmp_path):
        pass


def test_artifact_root_lock_rejects_a_symlinked_lock(tmp_path: Path) -> None:
    target = tmp_path / "lock-target"
    atomic_write_text(target, "unrelated\n")
    (tmp_path / LOCK_NAME).symlink_to(target)

    with pytest.raises(ExperimentOrchestrationError, match="lock must not be a symlink"), _artifact_lock(
        tmp_path
    ):
        pass


def test_artifact_root_rejects_a_root_mount_before_creating_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DGKV_PERSISTENT_ROOT", "/")

    def reject_root_mount(_: Path) -> Path:
        raise InputStageError("persistent_root must be below a dedicated mounted volume")

    monkeypatch.setattr("dgkv.int4_runtime.experiment.validate_persistent_root", reject_root_mount)

    with pytest.raises(ExperimentOrchestrationError, match="dedicated persistent mount"):
        _artifact_root(str(tmp_path / "would-not-be-created"))


@pytest.mark.parametrize(
    ("tamper", "message"),
    (
        ("manifest", "manifest automatic_runpod_actions"),
        ("snapshot", "config snapshot hash changed"),
    ),
)
def test_finalizer_refuses_tampered_immutable_provenance(
    tmp_path: Path,
    tamper: str,
    message: str,
) -> None:
    _, plan, state, plan_sha, config_sha = _finalizable_root(tmp_path)
    if tamper == "manifest":
        manifest = _new_manifest(
            config_path=CONFIG,
            plan=plan,
            release_identity=RELEASE,
            config_sha256=config_sha,
            process_plan_sha256=plan_sha,
        )
        manifest["automatic_runpod_actions"] = True
        atomic_write_json(tmp_path / "run_manifest.json", manifest)
    else:
        atomic_write_text(tmp_path / CONFIG_SNAPSHOT_NAME, "tampered: true\n")

    with pytest.raises(ExperimentOrchestrationError, match=message):
        _finalize(
            artifact_root=tmp_path,
            state=state,  # type: ignore[arg-type]
            plan=plan,
            release_identity=RELEASE,
            config_sha256=config_sha,
            process_plan_sha256=plan_sha,
        )

    assert not (tmp_path / CHECKSUM_NAME).exists()


def test_result_references_validate_basename_and_reject_symlink(tmp_path: Path) -> None:
    atomic_write_text(tmp_path / "summary.json", "{}\n")
    _validate_result_references(tmp_path, {"summary_path": "summary.json"})

    with pytest.raises(ExperimentOrchestrationError, match="is missing"):
        _validate_result_references(tmp_path, {"summary_path": "missing.json"})
    with pytest.raises(ExperimentOrchestrationError, match="is missing"):
        _validate_result_references(tmp_path, {"profile_csv": "missing-profile.csv"})

    atomic_write_text(tmp_path / "target.json", "{}\n")
    (tmp_path / "linked.json").symlink_to("target.json")
    with pytest.raises(ExperimentOrchestrationError, match="must not be a symlink"):
        _validate_result_references(tmp_path, {"summary_path": "linked.json"})


def test_result_references_validate_nested_generic_path_for_quality_telemetry(
    tmp_path: Path,
) -> None:
    """Quality telemetry `path` fields are checked before a result is complete."""
    payload = {"telemetry_files": [{"path": "missing-telemetry.jsonl"}]}
    with pytest.raises(ExperimentOrchestrationError, match="is missing"):
        _validate_result_references(tmp_path, payload)

    atomic_write_text(tmp_path / "telemetry-target.jsonl", "{}\n")
    (tmp_path / "linked-telemetry.jsonl").symlink_to("telemetry-target.jsonl")
    payload = {"telemetry_files": [{"path": "linked-telemetry.jsonl"}]}
    with pytest.raises(ExperimentOrchestrationError, match="must not be a symlink"):
        _validate_result_references(tmp_path, payload)


def test_result_references_ignore_runtime_class_and_relative_provenance_paths(
    tmp_path: Path,
) -> None:
    """Only artifact files are validated; labels must not block a real preflight."""
    atomic_write_text(tmp_path / "telemetry.jsonl", "{}\n")

    _validate_result_references(
        tmp_path,
        {
            "runtime": {
                "attention_backend_path": "dgkv.int4_runtime.vllm_backend.DGKVPersistentINT4Backend",
                "sampler_source": {
                    "path": "/opt/vllm/vllm/model_executor/models/diffusion_gemma.py",
                    "sha256": "0" * 64,
                },
            },
            "model": {"snapshot_relative_path": "hf/snapshot"},
            "gsm8k": {"lock_relative_path": "datasets/gsm8k/test.jsonl"},
            "telemetry_path": "telemetry.jsonl",
        },
    )


def test_aggregate_result_references_require_matching_output_hashes(tmp_path: Path) -> None:
    payload: dict[str, object] = {"stage": "aggregate"}
    for field, name in (
        ("summary", "summary.json"),
        ("throughput_csv", "throughput.csv"),
        ("memory_csv", "memory.csv"),
        ("profile_csv", "profile.csv"),
        ("profile_steps_csv", "profile_steps.csv"),
        ("profile_components_csv", "profile_components.csv"),
        ("profile_summary_csv", "profile_summary.csv"),
        ("profile_denoise_by_prefix_plot", "profile_denoise_by_prefix.png"),
        ("profile_causal_append_plot", "profile_causal_append.png"),
        ("profile_end_to_end_plot", "profile_end_to_end.png"),
        ("numerical_error_csv", "numerical_error.csv"),
        ("changed_examples", "quality_changed.jsonl"),
        ("humaneval_changed_examples", "quality_humaneval_changed.jsonl"),
        ("quality_mechanism_summary", "quality_mechanism_summary.json"),
    ):
        path = tmp_path / name
        atomic_write_text(path, "{}\n")
        payload[field] = name
        payload[f"{field}_sha256"] = sha256_file(path)
    _validate_result_references(tmp_path, payload)

    payload["profile_csv_sha256"] = "0" * 64
    with pytest.raises(ExperimentOrchestrationError, match="profile_csv"):
        _validate_result_references(tmp_path, payload)


def test_profile_report_requires_checksums_before_quality(tmp_path: Path) -> None:
    payload: dict[str, object] = {"stage": "profile-report"}
    for field, name in (
        ("profile_csv", "profile.csv"),
        ("profile_steps_csv", "profile_steps.csv"),
        ("profile_components_csv", "profile_components.csv"),
        ("profile_summary_csv", "profile_summary.csv"),
        ("profile_denoise_by_prefix_plot", "profile_denoise_by_prefix.png"),
        ("profile_causal_append_plot", "profile_causal_append.png"),
        ("profile_end_to_end_plot", "profile_end_to_end.png"),
    ):
        path = tmp_path / name
        atomic_write_text(path, "profile\n")
        payload[field] = name
        payload[f"{field}_sha256"] = sha256_file(path)

    _validate_result_references(tmp_path, payload)
    payload["profile_summary_csv_sha256"] = "0" * 64
    with pytest.raises(ExperimentOrchestrationError, match="profile_summary_csv"):
        _validate_result_references(tmp_path, payload)


def test_result_references_reject_a_symlinked_parent_component(tmp_path: Path) -> None:
    """A regular leaf below a symlinked directory is not a safe reference."""
    real_parent = tmp_path / "real-results"
    atomic_write_text(real_parent / "summary.json", "{}\n")
    (tmp_path / "linked-results").symlink_to(real_parent, target_is_directory=True)

    with pytest.raises(ExperimentOrchestrationError, match="symlink"):
        _validate_result_references(
            tmp_path,
            {"summary_path": "linked-results/summary.json"},
        )


def test_finalizer_rejects_a_symlinked_config_snapshot_before_sealing(
    tmp_path: Path,
) -> None:
    """The immutable config identity must not be redirected before any sealing work."""
    _, plan, state, plan_sha, config_sha = _finalizable_root(tmp_path)
    snapshot = tmp_path / CONFIG_SNAPSHOT_NAME
    alternate = tmp_path / "alternate-config.yaml"
    atomic_write_text(alternate, snapshot.read_text(encoding="utf-8"))
    snapshot.unlink()
    snapshot.symlink_to(alternate)

    with pytest.raises(ExperimentOrchestrationError, match="config snapshot.*unsafe"):
        _finalize(
            artifact_root=tmp_path,
            state=state,  # type: ignore[arg-type]
            plan=plan,
            release_identity=RELEASE,
            config_sha256=config_sha,
            process_plan_sha256=plan_sha,
        )

    assert not (tmp_path / CHECKSUM_NAME).exists()


def test_complete_record_rejects_a_symlinked_result_before_resume(tmp_path: Path) -> None:
    """A resume must not consume a result redirected outside its process directory."""
    spec, _plan, state, plan_sha, config_sha = _finalizable_root(tmp_path)
    result = tmp_path / "processes" / spec.process_id / "result.json"
    replacement = tmp_path / "redirected-result.json"
    atomic_write_text(replacement, result.read_text(encoding="utf-8"))
    result.unlink()
    result.symlink_to(replacement)

    with pytest.raises(ExperimentOrchestrationError, match="result"):
        _validate_complete_record(
            spec,
            artifact_root=tmp_path,
            state=state,
            release_identity=RELEASE,
            config_sha256=config_sha,
            process_plan_sha256=plan_sha,
        )


def test_finalizer_does_not_regenerate_present_invalid_checksums(tmp_path: Path) -> None:
    _, plan, state, plan_sha, config_sha = _finalizable_root(tmp_path)
    _finalize(
        artifact_root=tmp_path,
        state=state,  # type: ignore[arg-type]
        plan=plan,
        release_identity=RELEASE,
        config_sha256=config_sha,
        process_plan_sha256=plan_sha,
    )
    checksum_path = tmp_path / CHECKSUM_NAME
    assert CONFIG_SNAPSHOT_NAME in checksum_path.read_text(encoding="utf-8")
    atomic_write_text(checksum_path, f"{'0' * 64}  state.json\n")

    with pytest.raises(ExperimentOrchestrationError, match="SHA256SUMS"):
        _finalize(
            artifact_root=tmp_path,
            state=state,  # type: ignore[arg-type]
            plan=plan,
            release_identity=RELEASE,
            config_sha256=config_sha,
            process_plan_sha256=plan_sha,
        )


def test_finalizer_rejects_a_symlinked_checksum_manifest(tmp_path: Path) -> None:
    """A complete root must own its checksum manifest rather than follow a link."""
    _, plan, state, plan_sha, config_sha = _finalizable_root(tmp_path)
    _finalize(
        artifact_root=tmp_path,
        state=state,  # type: ignore[arg-type]
        plan=plan,
        release_identity=RELEASE,
        config_sha256=config_sha,
        process_plan_sha256=plan_sha,
    )
    checksum_path = tmp_path / CHECKSUM_NAME
    detached_copy = tmp_path.parent / f"{tmp_path.name}-detached-sha256sums"
    atomic_write_text(detached_copy, checksum_path.read_text(encoding="utf-8"))
    checksum_path.unlink()
    checksum_path.symlink_to(detached_copy)

    with pytest.raises(ExperimentOrchestrationError, match="symlink"):
        _finalize(
            artifact_root=tmp_path,
            state=state,  # type: ignore[arg-type]
            plan=plan,
            release_identity=RELEASE,
            config_sha256=config_sha,
            process_plan_sha256=plan_sha,
        )


def test_finalizer_rejects_a_symlinked_directory_before_checksum_coverage(tmp_path: Path) -> None:
    """No artifact-root symlink may escape parent-side checksum accounting."""
    _, plan, state, plan_sha, config_sha = _finalizable_root(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (tmp_path / "unsafe-directory").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ExperimentOrchestrationError, match="symlink"):
        _finalize(
            artifact_root=tmp_path,
            state=state,  # type: ignore[arg-type]
            plan=plan,
            release_identity=RELEASE,
            config_sha256=config_sha,
            process_plan_sha256=plan_sha,
        )


def test_finalizer_detects_a_permanent_artifact_mutated_after_seal(tmp_path: Path) -> None:
    spec, plan, state, plan_sha, config_sha = _finalizable_root(tmp_path)
    _finalize(
        artifact_root=tmp_path,
        state=state,  # type: ignore[arg-type]
        plan=plan,
        release_identity=RELEASE,
        config_sha256=config_sha,
        process_plan_sha256=plan_sha,
    )
    atomic_write_text(
        tmp_path / "processes" / spec.process_id / "process.log",
        "tampered after seal\n",
    )

    with pytest.raises(ExperimentOrchestrationError, match="SHA256SUMS mismatch"):
        _finalize(
            artifact_root=tmp_path,
            state=state,  # type: ignore[arg-type]
            plan=plan,
            release_identity=RELEASE,
            config_sha256=config_sha,
            process_plan_sha256=plan_sha,
        )


def test_finalized_canonical_h100_artifact_passes_integrity_and_manifest_validation(
    tmp_path: Path,
) -> None:
    plan, state = _finalized_h100_root(tmp_path)
    assert len(plan) == 30

    manifest, state_out, normalized_plan = _manifest_context(tmp_path)
    assert len(normalized_plan) == 30
    assert manifest["schema_version"] == 2
    assert state_out["finalization"]["status"] == "complete"

    verified = verify_finalized_h100_int4_artifact(tmp_path)
    assert len(verified) > 0
    assert (tmp_path / "run_manifest.json").resolve() in verified
    assert (tmp_path / "state.json").resolve() in verified


def test_h100_process_payload_serializes_benchmark() -> None:
    quality_spec = ProcessSpec("24-quality-gsm8k", "quality", "KV_BF16", benchmark="gsm8k")
    payload = _h100_process_payload(quality_spec)
    assert payload["benchmark"] == "gsm8k"

    preflight_spec = ProcessSpec("01-preflight", "preflight", "KV_BF16")
    preflight_payload = _h100_process_payload(preflight_spec)
    assert "benchmark" not in preflight_payload


def test_validate_worker_payload_checks_benchmark() -> None:
    spec = ProcessSpec("24-quality-gsm8k", "quality", "KV_BF16", benchmark="gsm8k")
    _validate_worker_payload(
        {"stage": "quality", "mode": "KV_BF16", "benchmark": "gsm8k"},
        spec=spec,
    )

    with pytest.raises(ExperimentOrchestrationError, match="benchmark"):
        _validate_worker_payload(
            {"stage": "quality", "mode": "KV_BF16", "benchmark": "humaneval"},
            spec=spec,
        )

    with pytest.raises(ExperimentOrchestrationError, match="benchmark"):
        _validate_worker_payload(
            {"stage": "quality", "mode": "KV_BF16"},
            spec=spec,
        )

    # Non-benchmark process must reject unexpected benchmark in payload
    preflight_spec = ProcessSpec("01-preflight", "preflight", "KV_BF16")
    with pytest.raises(ExperimentOrchestrationError, match="benchmark must be null"):
        _validate_worker_payload(
            {"stage": "preflight", "mode": "KV_BF16", "benchmark": "gsm8k"},
            spec=preflight_spec,
        )


def test_manifest_context_rejects_quality_spec_without_or_with_invalid_benchmark(
    tmp_path: Path,
) -> None:
    _finalized_h100_root(tmp_path)
    manifest_path = tmp_path / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Case 1: quality spec missing benchmark
    plan_copy = [dict(spec) for spec in manifest["process_plan"]]
    for spec in plan_copy:
        if spec.get("stage") == "quality":
            del spec["benchmark"]
            break
    manifest_case1 = dict(manifest)
    manifest_case1["process_plan"] = plan_copy
    manifest_case1["process_plan_sha256"] = _plan_sha256(
        tuple(ProcessSpec(**item) for item in plan_copy)
    )
    atomic_write_json(manifest_path, manifest_case1)
    with pytest.raises(ExperimentWorkerError, match="missing benchmark"):
        _manifest_context(tmp_path)

    # Case 2: quality spec with empty/invalid benchmark
    plan_copy = [dict(spec) for spec in manifest["process_plan"]]
    for spec in plan_copy:
        if spec.get("stage") == "quality":
            spec["benchmark"] = ""
            break
    manifest_case2 = dict(manifest)
    manifest_case2["process_plan"] = plan_copy
    manifest_case2["process_plan_sha256"] = _plan_sha256(
        tuple(ProcessSpec(**item) for item in plan_copy)
    )
    atomic_write_json(manifest_path, manifest_case2)
    with pytest.raises(ExperimentWorkerError, match="invalid benchmark"):
        _manifest_context(tmp_path)

    # Case 3: non-quality spec with unexpected benchmark
    plan_copy = [dict(spec) for spec in manifest["process_plan"]]
    for spec in plan_copy:
        if spec.get("stage") == "preflight":
            spec["benchmark"] = "unexpected"
            break
    manifest_case3 = dict(manifest)
    manifest_case3["process_plan"] = plan_copy
    manifest_case3["process_plan_sha256"] = _plan_sha256(
        tuple(ProcessSpec(**item) for item in plan_copy)
    )
    atomic_write_json(manifest_path, manifest_case3)
    with pytest.raises(ExperimentWorkerError, match="unexpected benchmark"):
        _manifest_context(tmp_path)


def test_aggregate_filters_quality_entries_with_dict_specs() -> None:
    spec_gsm8k = {"process_id": "24-quality-gsm8k-kv_bf16", "stage": "quality", "benchmark": "gsm8k"}
    result_gsm8k = {"mode": "KV_BF16", "benchmark": "gsm8k"}
    spec_he = {"process_id": "26-quality-humaneval-kv_bf16", "stage": "quality", "benchmark": "humaneval"}
    result_he = {"mode": "KV_BF16", "benchmark": "humaneval"}

    quality_entries = [
        (spec_gsm8k, result_gsm8k, Path("p1")),
        (spec_he, result_he, Path("p2")),
    ]

    gsm8k_entries = [
        entry
        for entry in quality_entries
        if entry[0].get("benchmark", "gsm8k") in ("gsm8k", None)
        and entry[1].get("benchmark", "gsm8k") == "gsm8k"
    ]
    humaneval_entries = [
        entry
        for entry in quality_entries
        if entry[0].get("benchmark") == "humaneval"
        or entry[1].get("benchmark") == "humaneval"
    ]

    assert len(gsm8k_entries) == 1
    assert gsm8k_entries[0][0]["process_id"] == "24-quality-gsm8k-kv_bf16"
    assert len(humaneval_entries) == 1
    assert humaneval_entries[0][0]["process_id"] == "26-quality-humaneval-kv_bf16"


def test_the_real_data_stage_payload_passes_the_real_reference_walker(
    staged_volume: Path,
) -> None:
    """Every `path`-shaped key stage 00 emits must be an artifact that exists.

    The orchestrator's walker reads a bare ``path`` key as a file that must
    exist on the persistent volume, so a payload field holding a name relative
    to anything else fails stage 00 against its own result. That is exactly
    what ``model.fingerprint.files[0].path is missing: .gitattributes`` was on
    the pod on 2026-09-20, and a fabricated payload cannot catch it: the dry
    run substitutes the worker, so only the real payload exercises this.
    """
    from dgkv.int4_runtime.config import load_h100_int4_config
    from dgkv.int4_runtime.input_stage import (
        _inputs_manifest_payload,
        validate_gsm8k_lock,
        validate_humaneval_lock,
        validate_offline_h100_inputs,
    )
    from dgkv.v1_test_benchmark import (
        MODEL_STAGE_MANIFEST,
        build_model_stage_manifest,
        load_v1_test_config,
    )

    config = load_h100_int4_config(CONFIG)
    v1_config = load_v1_test_config(ROOT / "configs" / "h100_fp8_v1_test.yaml")
    hf_home = staged_volume / "hf"
    snapshot = next(hf_home.rglob("*/snapshots/*"))
    # A dotfile sorts first, so a mis-typed fingerprint entry surfaces here the
    # same way it did on the pod.
    (snapshot / ".gitattributes").write_bytes(b"* text=auto\n")
    atomic_write_json(
        hf_home / MODEL_STAGE_MANIFEST,
        build_model_stage_manifest(hf_home, v1_config, snapshot),
    )
    atomic_write_json(
        staged_volume / "inputs_manifest.json",
        _inputs_manifest_payload(
            staged_volume,
            config,
            validate_gsm8k_lock(staged_volume, config),
            validate_humaneval_lock(staged_volume, config),
        ),
    )
    artifacts = staged_volume / "artifacts"

    payload = validate_offline_h100_inputs(config, artifacts)

    assert payload["model"]["content_verified"] is True
    assert [entry["file_relative_path"] for entry in payload["model"]["fingerprint"]["files"]] == [
        ".gitattributes",
        "model.safetensors",
    ]
    # No exception: every reference stage 00 emits resolves to a real file.
    _validate_result_references(artifacts, {"stage": "data", **payload})


def test_later_stages_accept_the_fingerprint_stage_00_wrote_as_json(
    staged_volume: Path,
) -> None:
    """The stat-only handoff must survive a JSON round trip through result.json.

    Stage 00 hashes the ~27 GB model once and records a size/mtime
    fingerprint; every stage after it compares that fingerprint instead of
    re-hashing, which is where 30-80 minutes of pod time per run went. The
    expected value reaches those stages as parsed JSON, not as the dict stage
    00 built, so the comparison has to hold across that boundary.
    """
    from dgkv.int4_runtime.config import load_h100_int4_config
    from dgkv.int4_runtime.input_stage import (
        InputStageError,
        _inputs_manifest_payload,
        validate_gsm8k_lock,
        validate_humaneval_lock,
        validate_offline_h100_inputs,
    )

    config = load_h100_int4_config(CONFIG)
    atomic_write_json(
        staged_volume / "inputs_manifest.json",
        _inputs_manifest_payload(
            staged_volume,
            config,
            validate_gsm8k_lock(staged_volume, config),
            validate_humaneval_lock(staged_volume, config),
        ),
    )
    artifacts = staged_volume / "artifacts"
    sealed = validate_offline_h100_inputs(config, artifacts)
    round_tripped = json.loads(json.dumps(sealed["model"]["fingerprint"]))

    checked = validate_offline_h100_inputs(config, artifacts, model_fingerprint=round_tripped)

    assert checked["model"]["fingerprint"] == sealed["model"]["fingerprint"]
    # Stage 00 hashed the content; a stat-only check must not claim it did.
    assert sealed["model"]["content_verified"] is True
    assert checked["model"]["content_verified"] is False

    weights = next((staged_volume / "hf").rglob("model.safetensors"))
    weights.write_bytes(b"tampered-fp8-weigh")
    with pytest.raises(InputStageError):
        validate_offline_h100_inputs(config, artifacts, model_fingerprint=round_tripped)


def test_the_gpu_is_handed_to_the_next_stage_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stage handoff must not race the driver's context teardown.

    A worker that has exited still holds the GPU while the driver tears its
    context down, and the next stage opens by asserting nothing else is
    computing. That made handoff a coin flip: in the smoke run of 2026-09-20
    `07-memory-1024-int4_canvas256` failed with "the H100 already has compute
    processes" while the stages either side of it passed.
    """
    from dgkv.int4_runtime import experiment as experiment_module

    counts = iter([2, 1, 0])
    monkeypatch.setattr(experiment_module, "_gpu_compute_process_count", lambda: next(counts))
    monkeypatch.setattr(experiment_module.time, "sleep", lambda _: None)

    experiment_module._await_gpu_release(timeout=5.0)

    # The generator is drained exactly to the zero reading, never past it.
    assert next(counts, "drained") == "drained"


def test_waiting_for_the_gpu_is_bounded_so_a_shared_pod_fails_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A foreign workload must not hang the run; the worker's check is authority."""
    from dgkv.int4_runtime import experiment as experiment_module

    clock = iter([0.0, 1.0, 2.0, 3.0, 99.0])
    monkeypatch.setattr(experiment_module, "_gpu_compute_process_count", lambda: 1)
    monkeypatch.setattr(experiment_module.time, "sleep", lambda _: None)
    monkeypatch.setattr(experiment_module.time, "monotonic", lambda: next(clock))

    experiment_module._await_gpu_release(timeout=5.0)  # returns rather than hanging


def test_a_host_without_a_gpu_driver_does_not_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    from dgkv.int4_runtime import experiment as experiment_module

    monkeypatch.setattr(experiment_module, "_gpu_compute_process_count", lambda: None)

    def _fail(_: float) -> None:
        raise AssertionError("must not sleep when the driver cannot be read")

    monkeypatch.setattr(experiment_module.time, "sleep", _fail)

    experiment_module._await_gpu_release(timeout=5.0)
