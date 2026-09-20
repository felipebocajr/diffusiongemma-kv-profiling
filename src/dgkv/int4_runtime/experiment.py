"""Process-isolated orchestration for the complete H100 experiment.

Workers create stage payloads. This module is the sole authority for release
provenance, result completion, and final artifact checksums.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import fcntl
import json
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, TextIO

from dgkv.capture_io import atomic_write_json, atomic_write_text, sha256_file, write_sha256sums
from dgkv.int4_runtime.config import load_h100_int4_config
from dgkv.int4_runtime.failure_inspection import (
    FailureInspectionError,
    build_failure_report,
    inspect_artifact_failures,
    write_failure_report,
)
from dgkv.int4_runtime.input_stage import InputStageError, validate_persistent_root
from dgkv.int4_runtime.layout import CACHE_MODE_BF16, CACHE_MODE_DIRECT, CACHE_MODE_VALIDATE

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "h100_fp8_int4.yaml"
SCHEMA_VERSION = 2
EXPERIMENT_NAME = "h100_fp8_int4"
LOCK_NAME = ".orchestration.lock"
CHECKSUM_NAME = "SHA256SUMS"
CONFIG_SNAPSHOT_NAME = "h100_fp8_int4.config.yaml"
# A worker that has emitted nothing for this long is treated as hung.  The
# budget is generous because staging re-hashes the ~27 GB model in silence
# before every stage; it exists to bound a deadlocked engine, not to pace work.
DEFAULT_WORKER_SILENCE_TIMEOUT_SECONDS = 1800.0
# The driver keeps reporting a finished worker's context for a moment after
# the process is gone; 60s is far beyond the sub-second teardown observed and
# still bounded, so a genuinely shared Pod fails promptly at the worker's own
# isolation check rather than hanging here.
GPU_RELEASE_TIMEOUT_SECONDS = 60.0
WORKER_SILENCE_TIMEOUT_ENV = "DGKV_WORKER_SILENCE_TIMEOUT_SECONDS"
WORKER_POLL_INTERVAL_SECONDS = 5.0

IMAGE_PATTERN = re.compile(
    r"^ghcr\.io/felipebocajr/diffusiongemma-kv-profiling@sha256:[0-9a-f]{64}$"
)
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


RUN_KIND_FORMAL = "formal"
RUN_KIND_SMOKE = "smoke"


class ExperimentOrchestrationError(RuntimeError):
    """Raised when process isolation or artifact state is invalid."""


@dataclass(frozen=True)
class ProcessSpec:
    """One independently invoked worker and its validated predecessors."""

    process_id: str
    stage: str
    mode: str | None = None
    capacity: int | None = None
    profile_cuda: bool = False
    benchmark: str | None = None
    depends_on: tuple[str, ...] = ()
    # Bound into every spec, and therefore into the plan hash: a smoke root
    # can never be resumed as, or aggregated into, a formal run.
    run_kind: str = RUN_KIND_FORMAL


def _canonical_json_sha256(value: object) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _plan_payload(plan: tuple[ProcessSpec, ...]) -> list[dict[str, Any]]:
    return [_process_spec_payload(spec) for spec in plan]


def _process_spec_payload(spec: ProcessSpec) -> dict[str, Any]:
    """Serialize the complete process contract in stable JSON form."""
    payload: dict[str, Any] = {
        "process_id": spec.process_id,
        "stage": spec.stage,
        "mode": spec.mode,
        "capacity": spec.capacity,
        "profile_cuda": spec.profile_cuda,
        "depends_on": list(spec.depends_on),
        "run_kind": spec.run_kind,
    }
    if spec.benchmark is not None:
        payload["benchmark"] = spec.benchmark
    return payload


def _plan_sha256(plan: tuple[ProcessSpec, ...]) -> str:
    return _canonical_json_sha256(_plan_payload(plan))


def build_process_plan(
    config_path: Path,
    run_kind: str = RUN_KIND_FORMAL,
) -> tuple[ProcessSpec, ...]:
    """Return the canonical independent-process sequence and its dependency graph.

    The list order is the execution order.  Dependencies name only real
    prerequisites, so the two tracks stay separable: every KV_BF16-only
    process depends on the ``02`` baseline generation of the default model,
    every INT4-only process on the ``03``-``05`` INT4 gates, and only the
    interleaved throughput, profiles, and aggregate need both.
    """
    if run_kind not in (RUN_KIND_FORMAL, RUN_KIND_SMOKE):
        raise ExperimentOrchestrationError(f"unsupported run kind: {run_kind}")
    config = load_h100_int4_config(config_path)

    def spec(process_id: str, stage: str, mode: str | None = None, **kwargs: Any) -> ProcessSpec:
        return ProcessSpec(process_id, stage, mode, run_kind=run_kind, **kwargs)

    data = spec("00-data-stage", "data")
    preflight = spec("01-preflight", "preflight", CACHE_MODE_BF16, depends_on=(data.process_id,))
    baseline = spec(
        f"02-baseline-{CACHE_MODE_BF16.lower()}",
        "baseline",
        CACHE_MODE_BF16,
        depends_on=(preflight.process_id,),
    )
    kernels = spec("03-kernel-validation", "kernels", depends_on=(preflight.process_id,))
    numerical = spec(
        "04-numerical-validation",
        "numerical",
        CACHE_MODE_VALIDATE,
        depends_on=(kernels.process_id,),
    )
    direct = spec(
        "05-direct-generation",
        "numerical",
        CACHE_MODE_DIRECT,
        depends_on=(numerical.process_id,),
    )
    plan: list[ProcessSpec] = [data, preflight, baseline, kernels, numerical, direct]
    # The last gate of each track.
    track_gate = {CACHE_MODE_BF16: baseline.process_id, CACHE_MODE_DIRECT: direct.process_id}
    # Capacity-only allocations need a validated platform, not a generation.
    memory_gate = {CACHE_MODE_BF16: preflight.process_id, CACHE_MODE_DIRECT: kernels.process_id}

    process_number = len(plan)
    for capacity in config.memory_token_capacities:
        for mode in config.formal_comparison_modes:
            plan.append(
                spec(
                    f"{process_number:02d}-memory-{capacity}-{mode.lower()}",
                    "memory",
                    mode,
                    capacity=capacity,
                    depends_on=(memory_gate[mode],),
                )
            )
            process_number += 1

    warmups: list[ProcessSpec] = []
    for mode in (CACHE_MODE_BF16, CACHE_MODE_DIRECT):
        warmups.append(
            spec(
                f"{process_number:02d}-warmup-{mode.lower()}",
                "warmup",
                mode,
                depends_on=(track_gate[mode],),
            )
        )
        process_number += 1
    plan.extend(warmups)
    warmup_ids = tuple(item.process_id for item in warmups)

    # The formal comparison interleaves the two modes on one Pod so thermal
    # and clock drift cannot masquerade as a cache effect; the chain order is
    # therefore part of the protocol, not a convenience.
    throughput: list[ProcessSpec] = []
    for index, mode in enumerate(config.throughput_process_order, start=1):
        dependencies = warmup_ids if not throughput else (throughput[-1].process_id,)
        throughput.append(
            spec(
                f"{process_number:02d}-throughput-{index}-{mode.lower()}",
                "throughput",
                mode,
                depends_on=dependencies,
            )
        )
        process_number += 1
    plan.extend(throughput)

    profiles: list[ProcessSpec] = []
    for mode in (CACHE_MODE_BF16, CACHE_MODE_DIRECT):
        profiles.append(
            spec(
                f"{process_number:02d}-profile-{mode.lower()}",
                "profile",
                mode,
                profile_cuda=True,
                depends_on=(throughput[-1].process_id,),
            )
        )
        process_number += 1
    plan.extend(profiles)

    profile_report = spec(
        f"{process_number:02d}-profile-report",
        "profile-report",
        depends_on=tuple(item.process_id for item in profiles),
    )
    process_number += 1
    plan.append(profile_report)

    for benchmark in ("gsm8k", "humaneval"):
        for mode in (CACHE_MODE_BF16, CACHE_MODE_DIRECT):
            plan.append(
                spec(
                    f"{process_number:02d}-quality-{benchmark}-{mode.lower()}",
                    "quality",
                    mode,
                    benchmark=benchmark,
                    depends_on=(track_gate[mode],),
                )
            )
            process_number += 1

    plan.append(
        spec(
            f"{process_number:02d}-aggregate",
            "aggregate",
            depends_on=tuple(item.process_id for item in plan),
        )
    )
    return tuple(plan)


def _artifact_root(value: str) -> Path:
    root = Path(value).resolve()
    persistent_raw = os.environ.get("DGKV_PERSISTENT_ROOT", "")
    if not persistent_raw:
        raise ExperimentOrchestrationError(
            "DGKV_PERSISTENT_ROOT must identify the mounted network volume"
        )
    try:
        persistent = validate_persistent_root(Path(persistent_raw))
    except InputStageError as error:
        raise ExperimentOrchestrationError(
            f"DGKV_PERSISTENT_ROOT is not a dedicated persistent mount: {error}"
        ) from error
    try:
        root.relative_to(persistent / "artifacts")
    except ValueError as error:
        raise ExperimentOrchestrationError(
            "artifact root must be below DGKV_PERSISTENT_ROOT/artifacts"
        ) from error
    return root


def _new_artifact_root(run_kind: str = RUN_KIND_FORMAL) -> Path:
    persistent = Path(os.environ.get("DGKV_PERSISTENT_ROOT", "")).resolve()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    prefix = "h100-fp8-int4" if run_kind == RUN_KIND_FORMAL else "h100-fp8-int4-smoke"
    return _artifact_root(str(persistent / "artifacts" / f"{prefix}-{stamp}"))


def _write_config_snapshot(
    config_path: Path,
    artifact_root: Path,
    *,
    config_sha256: str,
) -> Path:
    """Copy the exact config into a new artifact root before any worker runs."""
    destination = artifact_root / CONFIG_SNAPSHOT_NAME
    if destination.exists():
        raise ExperimentOrchestrationError(
            f"refusing to overwrite the immutable config snapshot: {destination}"
        )
    atomic_write_text(destination, config_path.read_text(encoding="utf-8"))
    if sha256_file(destination) != config_sha256:
        raise ExperimentOrchestrationError("config snapshot hash differs from the requested config")
    return destination


def _validated_release_identity() -> dict[str, str]:
    image = os.environ.get("DGKV_IMAGE_REFERENCE", "")
    commit = os.environ.get("DGKV_SOURCE_COMMIT", "")
    if not IMAGE_PATTERN.fullmatch(image):
        raise ExperimentOrchestrationError("DGKV_IMAGE_REFERENCE must be an immutable GHCR digest")
    if not COMMIT_PATTERN.fullmatch(commit):
        raise ExperimentOrchestrationError("DGKV_SOURCE_COMMIT must be a 40-character commit")
    embedded_commit_path = PROJECT_ROOT / "SOURCE_COMMIT"
    if not embedded_commit_path.is_file() or embedded_commit_path.is_symlink():
        raise ExperimentOrchestrationError(
            "the release image must contain a regular SOURCE_COMMIT file"
        )
    embedded_commit = embedded_commit_path.read_text(encoding="utf-8").strip()
    if not COMMIT_PATTERN.fullmatch(embedded_commit):
        raise ExperimentOrchestrationError("the image SOURCE_COMMIT is not a full commit hash")
    if commit != embedded_commit:
        raise ExperimentOrchestrationError(
            "DGKV_SOURCE_COMMIT does not match the commit embedded in the image"
        )
    return {"image_reference": image, "source_commit": commit}


def _spec_record(spec: ProcessSpec) -> dict[str, Any]:
    return {
        "status": "pending",
        **_process_spec_payload(spec),
    }


def _initial_state(
    plan: tuple[ProcessSpec, ...],
    *,
    release_identity: Mapping[str, str],
    config_sha256: str,
    process_plan_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT_NAME,
        "release_identity": dict(release_identity),
        "config_sha256": config_sha256,
        "process_plan_sha256": process_plan_sha256,
        "processes": {spec.process_id: _spec_record(spec) for spec in plan},
        "finalization": {"status": "pending"},
    }


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExperimentOrchestrationError(f"{label} is not valid JSON: {path}") from error
    if not isinstance(payload, dict):
        raise ExperimentOrchestrationError(f"{label} must be a JSON object: {path}")
    return payload


def _require_equal(actual: object, expected: object, label: str) -> None:
    if actual != expected:
        raise ExperimentOrchestrationError(
            f"{label} does not match this immutable experiment: {actual!r} versus {expected!r}"
        )


def _validate_manifest(
    manifest: Mapping[str, Any],
    *,
    plan: tuple[ProcessSpec, ...],
    release_identity: Mapping[str, str],
    config_sha256: str,
    process_plan_sha256: str,
) -> None:
    _require_equal(manifest.get("schema_version"), SCHEMA_VERSION, "manifest schema_version")
    _require_equal(manifest.get("experiment"), EXPERIMENT_NAME, "manifest experiment")
    _require_equal(manifest.get("release_identity"), dict(release_identity), "manifest release_identity")
    _require_equal(manifest.get("config_sha256"), config_sha256, "manifest config_sha256")
    _require_equal(
        manifest.get("config_snapshot"), CONFIG_SNAPSHOT_NAME, "manifest config_snapshot"
    )
    _require_equal(
        manifest.get("config_snapshot_sha256"),
        config_sha256,
        "manifest config_snapshot_sha256",
    )
    _require_equal(
        manifest.get("process_plan_sha256"), process_plan_sha256, "manifest process_plan_sha256"
    )
    _require_equal(manifest.get("process_plan"), _plan_payload(plan), "manifest process_plan")
    _require_equal(manifest.get("run_kind"), plan[0].run_kind, "manifest run_kind")
    _require_equal(
        manifest.get("automatic_runpod_actions"), False, "manifest automatic_runpod_actions"
    )


def _validate_state(
    state: Mapping[str, Any],
    *,
    plan: tuple[ProcessSpec, ...],
    release_identity: Mapping[str, str],
    config_sha256: str,
    process_plan_sha256: str,
) -> None:
    _require_equal(state.get("schema_version"), SCHEMA_VERSION, "state schema_version")
    _require_equal(state.get("experiment"), EXPERIMENT_NAME, "state experiment")
    _require_equal(state.get("release_identity"), dict(release_identity), "state release_identity")
    _require_equal(state.get("config_sha256"), config_sha256, "state config_sha256")
    _require_equal(
        state.get("process_plan_sha256"), process_plan_sha256, "state process_plan_sha256"
    )
    processes = state.get("processes")
    if not isinstance(processes, Mapping):
        raise ExperimentOrchestrationError("state processes must be an object")
    expected_ids = {spec.process_id for spec in plan}
    if set(processes) != expected_ids:
        raise ExperimentOrchestrationError("resume state does not match the canonical process plan")
    for spec in plan:
        record = processes[spec.process_id]
        if not isinstance(record, Mapping):
            raise ExperimentOrchestrationError(f"state record is invalid: {spec.process_id}")
        for field, expected in _spec_record(spec).items():
            if field != "status":
                _require_equal(record.get(field), expected, f"state {spec.process_id}.{field}")
        if record.get("status") not in {"pending", "running", "failed", "complete"}:
            raise ExperimentOrchestrationError(f"state has an invalid status for {spec.process_id}")
    finalization = state.get("finalization")
    if not isinstance(finalization, Mapping) or finalization.get("status") not in {
        "pending",
        "finalizing",
        "complete",
    }:
        raise ExperimentOrchestrationError("state finalization is invalid")


def _load_state(
    path: Path,
    plan: tuple[ProcessSpec, ...],
    *,
    release_identity: Mapping[str, str],
    config_sha256: str,
    process_plan_sha256: str,
) -> dict[str, Any]:
    if not path.is_file():
        raise ExperimentOrchestrationError("schema-v2 resume state is missing")
    state = _read_json_object(path, "state")
    _validate_state(
        state,
        plan=plan,
        release_identity=release_identity,
        config_sha256=config_sha256,
        process_plan_sha256=process_plan_sha256,
    )
    try:
        inspect_artifact_failures(path.parent)
    except FailureInspectionError as error:
        raise ExperimentOrchestrationError(
            f"resume failure history is invalid: {error}"
        ) from error
    return state


@contextmanager
def _artifact_lock(root: Path) -> Iterator[None]:
    """Hold a non-blocking advisory lock for the entire artifact-root run."""
    lock_path = root / LOCK_NAME
    if _has_symlink_component(lock_path, root):
        raise ExperimentOrchestrationError(
            f"artifact root lock must not be a symlink: {lock_path}"
        )
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(lock_path, flags, 0o600)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ExperimentOrchestrationError(
                f"artifact root lock must not be a symlink: {lock_path}"
            ) from error
        raise
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ExperimentOrchestrationError(
                f"artifact root lock must be a regular file: {lock_path}"
            )
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ExperimentOrchestrationError(
                f"artifact root is already being orchestrated: {root}"
            ) from error
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _result_path(artifact_root: Path, spec: ProcessSpec) -> Path:
    return artifact_root / "processes" / spec.process_id / "result.json"


def _is_path_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _lexical_path(path: Path) -> Path:
    """Normalize dot components without following a possible symlink."""
    return Path(os.path.abspath(path))


def _has_symlink_component(path: Path, parent: Path) -> bool:
    """Reject a link in any reference component below a canonical root."""
    candidate = _lexical_path(path)
    boundary = _lexical_path(parent)
    try:
        relative = candidate.relative_to(boundary)
    except ValueError:
        return True
    if boundary.is_symlink():
        return True
    current = boundary
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            return True
    return False


def _validate_config_snapshot(
    artifact_root: Path,
    manifest: Mapping[str, Any],
    *,
    config_sha256: str,
) -> None:
    """Require the manifest's config snapshot to be an immutable local file."""
    raw_path = manifest.get("config_snapshot")
    if raw_path != CONFIG_SNAPSHOT_NAME:
        raise ExperimentOrchestrationError("run manifest config snapshot is invalid")
    candidate = artifact_root / raw_path
    if _has_symlink_component(candidate, artifact_root):
        raise ExperimentOrchestrationError("run manifest config snapshot is missing or unsafe")
    path = candidate.resolve()
    if not _is_path_within(path, artifact_root) or not path.is_file():
        raise ExperimentOrchestrationError("run manifest config snapshot is missing or unsafe")
    if sha256_file(path) != config_sha256:
        raise ExperimentOrchestrationError("run manifest config snapshot hash changed")


def _result_file_references(payload: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    """Yield real path-like result fields, not dotted Python import paths."""
    explicit = {
        "inputs_manifest",
        "stage_manifest",
        "summary",
        "throughput_csv",
        "memory_csv",
        "profile_csv",
        "profile_steps_csv",
        "profile_components_csv",
        "profile_summary_csv",
        "profile_denoise_by_prefix_plot",
        "profile_causal_append_plot",
        "profile_end_to_end_plot",
        "numerical_error_csv",
        "changed_examples",
        "humaneval_changed_examples",
        "quality_mechanism_summary",
    }
    # These are provenance labels or in-container library files, not artifact
    # references on the persistent volume. In particular, the vLLM CUSTOM
    # backend is recorded as a dotted Python class path, and sampler_source
    # records the in-container library source file.
    non_file_path_fields = {"attention_backend_path"}
    ignored_provenance_paths = {"runtime.sampler_source.path"}

    def visit(value: object, prefix: str = "") -> Iterator[tuple[str, str]]:
        if isinstance(value, Mapping):
            for key, nested in value.items():
                if not isinstance(key, str):
                    continue
                name = f"{prefix}.{key}" if prefix else key
                if name in ignored_provenance_paths or name.endswith(".sampler_source.path"):
                    continue
                if (
                    isinstance(nested, str)
                    and (
                        key == "path"
                        or key in explicit
                        or (
                            key.endswith("_path")
                            and not key.endswith("_relative_path")
                            and key not in non_file_path_fields
                        )
                    )
                ):
                    yield name, nested
                yield from visit(nested, name)
        elif isinstance(value, list):
            for index, nested in enumerate(value):
                yield from visit(nested, f"{prefix}[{index}]")

    yield from visit(payload)


def _validate_result_references(artifact_root: Path, payload: Mapping[str, Any]) -> None:
    persistent_root = Path(os.environ["DGKV_PERSISTENT_ROOT"]).resolve()
    references: dict[str, Path] = {}
    for field, raw_path in _result_file_references(payload):
        raw_candidate = Path(raw_path)
        candidate = raw_candidate if raw_candidate.is_absolute() else artifact_root / raw_candidate
        if _has_symlink_component(candidate, persistent_root):
            raise ExperimentOrchestrationError(
                f"result reference {field} must not be a symlink: {raw_path}"
            )
        resolved = candidate.resolve()
        if not _is_path_within(resolved, persistent_root):
            raise ExperimentOrchestrationError(
                f"result reference {field} escapes DGKV_PERSISTENT_ROOT: {raw_path}"
            )
        if not resolved.is_file() or resolved.is_symlink():
            raise ExperimentOrchestrationError(
                f"result reference {field} is missing: {raw_path}"
            )
        references[field] = resolved
    checksum_fields: tuple[str, ...] = ()
    if payload.get("stage") == "profile-report":
        checksum_fields = (
            "profile_csv",
            "profile_steps_csv",
            "profile_components_csv",
            "profile_summary_csv",
            "profile_denoise_by_prefix_plot",
            "profile_causal_append_plot",
            "profile_end_to_end_plot",
        )
    elif payload.get("stage") == "aggregate":
        checksum_fields = (
            "summary",
            "throughput_csv",
            "memory_csv",
            "profile_csv",
            "profile_steps_csv",
            "profile_components_csv",
            "profile_summary_csv",
            "profile_denoise_by_prefix_plot",
            "profile_causal_append_plot",
            "profile_end_to_end_plot",
            "numerical_error_csv",
            "changed_examples",
            "humaneval_changed_examples",
            "quality_mechanism_summary",
        )
    for field in checksum_fields:
        path = references.get(field)
        digest = payload.get(f"{field}_sha256")
        if path is None or not isinstance(digest, str) or digest != sha256_file(path):
            raise ExperimentOrchestrationError(
                f"{payload.get('stage')} result has an invalid checksum for {field}"
            )


def _validate_worker_payload(payload: Mapping[str, Any], spec: ProcessSpec) -> None:
    """Check stage-owned fields before binding a result to a release."""
    _require_equal(payload.get("stage"), spec.stage, f"worker result {spec.process_id}.stage")
    if spec.mode is not None:
        _require_equal(payload.get("mode"), spec.mode, f"worker result {spec.process_id}.mode")
    elif payload.get("mode") is not None:
        raise ExperimentOrchestrationError(
            f"worker result {spec.process_id}.mode must be null for this process"
        )
    capacity = payload.get("token_capacity", payload.get("capacity"))
    if spec.capacity is None:
        _require_equal(capacity, None, f"worker result {spec.process_id}.capacity")
    else:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise ExperimentOrchestrationError(
                f"worker result {spec.process_id}.capacity must be an integer"
            )
        _require_equal(capacity, spec.capacity, f"worker result {spec.process_id}.capacity")
    profile_cuda = payload.get("profile_cuda", False)
    if not isinstance(profile_cuda, bool):
        raise ExperimentOrchestrationError(
            f"worker result {spec.process_id}.profile_cuda must be a boolean"
        )
    _require_equal(
        profile_cuda, spec.profile_cuda, f"worker result {spec.process_id}.profile_cuda"
    )
    if spec.benchmark is not None:
        _require_equal(
            payload.get("benchmark"), spec.benchmark, f"worker result {spec.process_id}.benchmark"
        )
    elif payload.get("benchmark") is not None:
        raise ExperimentOrchestrationError(
            f"worker result {spec.process_id}.benchmark must be null for this process"
        )


def _result_envelope(
    payload: Mapping[str, Any],
    *,
    spec: ProcessSpec,
    release_identity: Mapping[str, str],
    config_sha256: str,
    process_plan_sha256: str,
) -> dict[str, Any]:
    _validate_worker_payload(payload, spec)
    result = dict(payload)
    result.update(
        {
            "schema_version": SCHEMA_VERSION,
            "process_id": spec.process_id,
            "stage": spec.stage,
            "mode": spec.mode,
            "capacity": spec.capacity,
            "profile_cuda": spec.profile_cuda,
            "process_spec": _process_spec_payload(spec),
            "release_identity": dict(release_identity),
            "config_sha256": config_sha256,
            "process_plan_sha256": process_plan_sha256,
        }
    )
    return result


def _validate_result_envelope(
    payload: Mapping[str, Any],
    *,
    spec: ProcessSpec,
    release_identity: Mapping[str, str],
    config_sha256: str,
    process_plan_sha256: str,
) -> None:
    for field, expected in {
        "schema_version": SCHEMA_VERSION,
        "process_id": spec.process_id,
        "stage": spec.stage,
        "mode": spec.mode,
        "capacity": spec.capacity,
        "profile_cuda": spec.profile_cuda,
        "process_spec": _process_spec_payload(spec),
        "release_identity": dict(release_identity),
        "config_sha256": config_sha256,
        "process_plan_sha256": process_plan_sha256,
    }.items():
        _require_equal(payload.get(field), expected, f"result {spec.process_id}.{field}")
    _validate_worker_payload(payload, spec)


def _record_complete(
    spec: ProcessSpec,
    *,
    artifact_root: Path,
    state: dict[str, Any],
    release_identity: Mapping[str, str],
    config_sha256: str,
    process_plan_sha256: str,
    recovered: bool = False,
) -> None:
    path = _result_path(artifact_root, spec)
    if _has_symlink_component(path, artifact_root) or not path.is_file():
        raise ExperimentOrchestrationError(f"{spec.process_id} produced no result.json")
    payload = _read_json_object(path, f"result {spec.process_id}")
    if payload.get("schema_version") == SCHEMA_VERSION and "process_id" in payload:
        _validate_result_envelope(
            payload,
            spec=spec,
            release_identity=release_identity,
            config_sha256=config_sha256,
            process_plan_sha256=process_plan_sha256,
        )
    else:
        payload = _result_envelope(
            payload,
            spec=spec,
            release_identity=release_identity,
            config_sha256=config_sha256,
            process_plan_sha256=process_plan_sha256,
        )
        atomic_write_json(path, payload)
    _validate_result_references(artifact_root, payload)
    record = state["processes"][spec.process_id]
    record.update(
        {
            "status": "complete",
            "result": str(path.relative_to(artifact_root)),
            "result_sha256": sha256_file(path),
        }
    )
    record.pop("current_attempt", None)
    if isinstance(record.get("attempts"), int):
        record["successful_attempt"] = record["attempts"]
    if recovered:
        # The worker result was authenticated against the immutable process
        # specification above.  A crash after its log closed but before the
        # parent persisted the successful return code is recoverable; record
        # the recovered success explicitly so aggregate treats it exactly like
        # an uninterrupted worker completion.
        record.update(
            {
                "returncode": 0,
                "recovered_on_resume": True,
                "recovered_at_utc": datetime.now(UTC).isoformat(),
            }
        )


def _validate_complete_record(
    spec: ProcessSpec,
    *,
    artifact_root: Path,
    state: Mapping[str, Any],
    release_identity: Mapping[str, str],
    config_sha256: str,
    process_plan_sha256: str,
) -> None:
    record = state["processes"][spec.process_id]
    if record.get("status") != "complete":
        raise ExperimentOrchestrationError(f"{spec.process_id} is not complete")
    path = _result_path(artifact_root, spec)
    _require_equal(
        record.get("result"), str(path.relative_to(artifact_root)), f"state {spec.process_id}.result"
    )
    recorded_hash = record.get("result_sha256")
    if not isinstance(recorded_hash, str) or not SHA256_PATTERN.fullmatch(recorded_hash):
        raise ExperimentOrchestrationError(f"state {spec.process_id} has no valid result_sha256")
    if _has_symlink_component(path, artifact_root) or not path.is_file():
        raise ExperimentOrchestrationError(
            f"resume state marks {spec.process_id} complete but its result is missing"
        )
    if sha256_file(path) != recorded_hash:
        raise ExperimentOrchestrationError(f"result hash changed for {spec.process_id}")
    payload = _read_json_object(path, f"result {spec.process_id}")
    _validate_result_envelope(
        payload,
        spec=spec,
        release_identity=release_identity,
        config_sha256=config_sha256,
        process_plan_sha256=process_plan_sha256,
    )
    _validate_result_references(artifact_root, payload)


def _ensure_predecessors_complete(
    spec: ProcessSpec,
    *,
    artifact_root: Path,
    state: Mapping[str, Any],
    plan_by_id: Mapping[str, ProcessSpec],
    release_identity: Mapping[str, str],
    config_sha256: str,
    process_plan_sha256: str,
    _seen: set[str] | None = None,
) -> None:
    seen = set() if _seen is None else _seen
    if spec.process_id in seen:
        raise ExperimentOrchestrationError(
            f"canonical plan contains a dependency cycle at {spec.process_id}"
        )
    seen.add(spec.process_id)
    for process_id in spec.depends_on:
        predecessor = plan_by_id.get(process_id)
        if predecessor is None:
            raise ExperimentOrchestrationError(
                f"canonical plan has an unknown predecessor for {spec.process_id}: {process_id}"
            )
        _validate_complete_record(
            predecessor,
            artifact_root=artifact_root,
            state=state,
            release_identity=release_identity,
            config_sha256=config_sha256,
            process_plan_sha256=process_plan_sha256,
        )
        _ensure_predecessors_complete(
            predecessor,
            artifact_root=artifact_root,
            state=state,
            plan_by_id=plan_by_id,
            release_identity=release_identity,
            config_sha256=config_sha256,
            process_plan_sha256=process_plan_sha256,
            _seen=seen,
        )
    seen.remove(spec.process_id)


def _remove_stale_checksums(artifact_root: Path) -> None:
    checksum_path = artifact_root / CHECKSUM_NAME
    if checksum_path.exists():
        if not checksum_path.is_file():
            raise ExperimentOrchestrationError("SHA256SUMS exists but is not a regular file")
        checksum_path.unlink()


def _worker_silence_timeout() -> float | None:
    """Seconds of worker silence that count as a hang; ``0`` disables the guard."""
    raw = os.environ.get(WORKER_SILENCE_TIMEOUT_ENV, "").strip()
    if not raw:
        return DEFAULT_WORKER_SILENCE_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError as error:
        raise ExperimentOrchestrationError(
            f"{WORKER_SILENCE_TIMEOUT_ENV} must be a number, got {raw!r}"
        ) from error
    if value < 0:
        raise ExperimentOrchestrationError(
            f"{WORKER_SILENCE_TIMEOUT_ENV} must not be negative, got {value}"
        )
    return value or None


def _signal_worker_group(process: subprocess.Popen[str], signum: int) -> None:
    # The worker leads its own session, so its pid is the group id.  The group
    # outlives the worker while any vLLM EngineCore child is still alive.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signum)


def _stop_worker(process: subprocess.Popen[str]) -> None:
    """Stop the worker and every process it spawned, including EngineCore.

    Signalling only the worker used to leave an orphaned EngineCore holding the
    GPU and the inherited stdout pipe, so the next stage could not allocate and
    the log reader never reached EOF.
    """
    if process.poll() is None:
        _signal_worker_group(process, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _signal_worker_group(process, signal.SIGKILL)
            process.wait()
    _signal_worker_group(process, signal.SIGKILL)


def _gpu_compute_process_count() -> int | None:
    """How many compute processes the driver still reports, or None if unknown."""
    try:
        import pynvml
    except ImportError:  # pragma: no cover - the H100 image always has pynvml
        return None
    try:
        pynvml.nvmlInit()
    except Exception:  # noqa: BLE001 - absent or unusable driver is not fatal here
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        getter = getattr(pynvml, "nvmlDeviceGetComputeRunningProcesses_v3", None)
        if getter is None:
            getter = pynvml.nvmlDeviceGetComputeRunningProcesses
        return len(getter(handle))
    except Exception:  # noqa: BLE001 - treat a driver hiccup as "unknown"
        return None
    finally:
        with contextlib.suppress(Exception):
            pynvml.nvmlShutdown()


def _await_gpu_release(timeout: float = GPU_RELEASE_TIMEOUT_SECONDS) -> None:
    """Wait for the finished worker's CUDA context to leave the driver.

    A worker that has exited still holds the GPU for a moment while the driver
    tears its context down, and the next stage opens by asserting that nothing
    else is computing on the card.  That made stage handoff a race: in the
    smoke run of 2026-09-20 `07-memory-1024-int4_canvas256` failed with "the
    H100 already has compute processes" while the stages on either side of it
    passed.

    Waiting here makes the handoff deterministic without weakening anything:
    the worker's own isolation check stays the authority, so a genuinely
    shared Pod still fails once this bounded wait gives up.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        count = _gpu_compute_process_count()
        if count is None or count == 0:
            return
        time.sleep(0.5)


def _run_logged_command(command: list[str], log: TextIO) -> int:
    """Run one worker while mirroring its output to the SSH-visible console.

    A hung worker used to hang the whole experiment: both the read loop and
    ``wait()`` were unbounded, so a deadlocked engine burned pod time until a
    human noticed.  Output is drained on a reader thread so the main thread can
    hold the worker to a silence budget.  The budget is inactivity, not total
    runtime, because a full GSM8K stage legitimately runs for hours.
    """
    timeout = _worker_silence_timeout()
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        env=os.environ.copy(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        start_new_session=True,
    )
    if process.stdout is None:  # pragma: no cover - guaranteed by stdout=PIPE
        process.terminate()
        raise ExperimentOrchestrationError("worker stdout pipe was not created")
    state_lock = threading.Lock()
    last_activity = time.monotonic()

    def _drain() -> None:
        nonlocal last_activity
        mirror_enabled = True
        for line in process.stdout:  # type: ignore[union-attr]
            log.write(line)
            log.flush()
            with state_lock:
                last_activity = time.monotonic()
            if mirror_enabled:
                try:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                except BrokenPipeError:
                    mirror_enabled = False

    reader = threading.Thread(target=_drain, name="dgkv-worker-log", daemon=True)
    reader.start()
    poll_seconds = WORKER_POLL_INTERVAL_SECONDS
    if timeout is not None:
        poll_seconds = min(poll_seconds, timeout)
    try:
        while True:
            try:
                returncode = process.wait(timeout=poll_seconds)
                # A worker that exited can still leave an EngineCore behind.
                _stop_worker(process)
                break
            except subprocess.TimeoutExpired:
                if timeout is None:
                    continue
                with state_lock:
                    idle_seconds = time.monotonic() - last_activity
                if idle_seconds > timeout:
                    _stop_worker(process)
                    raise ExperimentOrchestrationError(
                        f"worker produced no output for {idle_seconds:.0f}s "
                        f"(limit {timeout:.0f}s); treating it as hung. Raise or "
                        f"disable the budget with {WORKER_SILENCE_TIMEOUT_ENV}."
                    ) from None
        return returncode
    except BaseException:
        _stop_worker(process)
        raise
    finally:
        # Terminating the worker closes the pipe, so the reader always reaches
        # EOF; join before closing it so the drain never writes to a dead file.
        reader.join(timeout=30)
        process.stdout.close()
        log.flush()
        os.fsync(log.fileno())
        # Hand the GPU to the next stage clean, not mid-teardown.
        _await_gpu_release()


def _record_attempt_failure(
    *,
    spec: ProcessSpec,
    attempt: int,
    phase: str,
    artifact_root: Path,
    process_root: Path,
    log_path: Path,
    record: dict[str, Any],
    started_at_utc: str,
    finished_at_utc: str,
    returncode: int | None,
    exception: BaseException | None = None,
) -> dict[str, Any]:
    """Persist immutable failure evidence and bind it into resumable state."""
    report_path = process_root / "failures" / f"attempt_{attempt:02d}.json"
    report_relative = str(report_path.relative_to(artifact_root))
    log_relative = str(log_path.relative_to(artifact_root))
    payload = build_failure_report(
        process_id=spec.process_id,
        stage=spec.stage,
        mode=spec.mode,
        attempt=attempt,
        phase=phase,
        log_path=log_path,
        log_path_relative=log_relative,
        started_at_utc=started_at_utc,
        finished_at_utc=finished_at_utc,
        returncode=returncode,
        exception=exception,
    )
    digest = write_failure_report(report_path, payload)
    entry = {
        "attempt": attempt,
        "phase": phase,
        "category": payload["category"],
        "summary": payload["summary"],
        "path": report_relative,
        "sha256": digest,
    }
    failures = record.setdefault("failures", [])
    if not isinstance(failures, list):
        raise ExperimentOrchestrationError(f"{spec.process_id} failure history is invalid")
    failures.append(entry)
    record["latest_failure"] = entry
    quarantined = _quarantine_unbound_result(
        spec, artifact_root=artifact_root, process_root=process_root, attempt=attempt
    )
    if quarantined is not None:
        entry["quarantined_result"] = quarantined
    return entry


def _quarantine_unbound_result(
    spec: ProcessSpec, *, artifact_root: Path, process_root: Path, attempt: int
) -> str | None:
    """Move a failed attempt's ``result.json`` aside so resume is not dead-ended.

    A worker that writes its result and then dies during teardown, or whose
    result fails envelope validation, leaves ``result.json`` on disk while the
    process is recorded as ``failed``.  Resume refuses to bind such a file and
    refuses to delete it, so the artifact root becomes permanently unresumable
    and the only recovery is a manual ``rm``.  Retaining the file under
    ``failures/`` keeps the original evidence — required by the release and
    failure-inspection contract — while letting the stage run again.
    """
    result_path = _result_path(artifact_root, spec)
    if not result_path.is_file():
        return None
    destination = process_root / "failures" / f"attempt_{attempt:02d}.result.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ExperimentOrchestrationError(
            f"{spec.process_id} already quarantined a result for attempt {attempt}"
        )
    result_path.replace(destination)
    return str(destination.relative_to(artifact_root))


def _failure_guidance(artifact_root: Path, failure: Mapping[str, Any]) -> str:
    report = artifact_root / str(failure["path"])
    return (
        f"report {report}; inspect all attempts with: {sys.executable} -m "
        f"dgkv.int4_runtime.failure_inspection --artifact-root {artifact_root}"
    )


def _run_process(
    spec: ProcessSpec,
    *,
    config_path: Path,
    artifact_root: Path,
    state: dict[str, Any],
    release_identity: Mapping[str, str],
    config_sha256: str,
    process_plan_sha256: str,
) -> None:
    process_root = artifact_root / "processes" / spec.process_id
    process_root.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "dgkv.int4_runtime.experiment_worker",
        "--stage",
        spec.stage,
        "--config",
        str(config_path),
        "--artifact-root",
        str(artifact_root),
        "--process-root",
        str(process_root),
    ]
    if spec.mode is not None:
        command.extend(("--mode", spec.mode))
    if spec.capacity is not None:
        command.extend(("--capacity", str(spec.capacity)))
    if spec.benchmark is not None:
        command.extend(("--benchmark", spec.benchmark))
    if spec.profile_cuda:
        command.append("--profile-cuda")
    command.extend(("--run-kind", spec.run_kind))
    _remove_stale_checksums(artifact_root)
    record = state["processes"][spec.process_id]
    attempt = int(record.get("attempts", 0)) + 1
    started_at_utc = datetime.now(UTC).isoformat()
    record.update(
        {
            "status": "running",
            "started_at_utc": started_at_utc,
            "command": command,
            "attempts": attempt,
            "current_attempt": attempt,
        }
    )
    state["finalization"] = {"status": "pending"}
    atomic_write_json(artifact_root / "state.json", state)
    log_path = process_root / "process.log"
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n=== attempt {attempt} started {started_at_utc} ===\n")
        log.flush()
        try:
            returncode = _run_logged_command(command, log)
        except Exception as error:
            finished_at_utc = datetime.now(UTC).isoformat()
            log.write(
                f"\n[orchestrator] worker launch/stream failure: "
                f"{type(error).__name__}: {error}\n"
            )
            log.flush()
            record.update(
                {
                    "status": "failed",
                    "finished_at_utc": finished_at_utc,
                    "returncode": None,
                }
            )
            failure = _record_attempt_failure(
                spec=spec,
                attempt=attempt,
                phase="worker_launch_or_stream",
                artifact_root=artifact_root,
                process_root=process_root,
                log_path=log_path,
                record=record,
                started_at_utc=started_at_utc,
                finished_at_utc=finished_at_utc,
                returncode=None,
                exception=error,
            )
            atomic_write_json(artifact_root / "state.json", state)
            raise ExperimentOrchestrationError(
                f"{spec.process_id} could not run ({failure['category']}: "
                f"{failure['summary']}); {_failure_guidance(artifact_root, failure)}"
            ) from error
        finished_at_utc = datetime.now(UTC).isoformat()
        log.write(f"=== attempt {attempt} finished {finished_at_utc} rc={returncode} ===\n")
        log.flush()
        os.fsync(log.fileno())
    record["finished_at_utc"] = finished_at_utc
    record["returncode"] = returncode
    if returncode != 0:
        record["status"] = "failed"
        failure = _record_attempt_failure(
            spec=spec,
            attempt=attempt,
            phase="worker_exit",
            artifact_root=artifact_root,
            process_root=process_root,
            log_path=log_path,
            record=record,
            started_at_utc=started_at_utc,
            finished_at_utc=finished_at_utc,
            returncode=returncode,
        )
        atomic_write_json(artifact_root / "state.json", state)
        raise ExperimentOrchestrationError(
            f"{spec.process_id} failed ({failure['category']}: {failure['summary']}); "
            f"{_failure_guidance(artifact_root, failure)}"
        )
    try:
        _record_complete(
            spec,
            artifact_root=artifact_root,
            state=state,
            release_identity=release_identity,
            config_sha256=config_sha256,
            process_plan_sha256=process_plan_sha256,
        )
    except Exception as error:
        record["status"] = "failed"
        with log_path.open("a", encoding="utf-8") as log:
            log.write(
                f"\n[orchestrator] result validation failure: "
                f"{type(error).__name__}: {error}\n"
            )
            log.flush()
            os.fsync(log.fileno())
        failure = _record_attempt_failure(
            spec=spec,
            attempt=attempt,
            phase="result_validation",
            artifact_root=artifact_root,
            process_root=process_root,
            log_path=log_path,
            record=record,
            started_at_utc=started_at_utc,
            finished_at_utc=finished_at_utc,
            returncode=returncode,
            exception=error,
        )
        atomic_write_json(artifact_root / "state.json", state)
        raise ExperimentOrchestrationError(
            f"{spec.process_id} produced an invalid result ({failure['category']}: "
            f"{failure['summary']}); {_failure_guidance(artifact_root, failure)}"
        ) from error
    atomic_write_json(artifact_root / "state.json", state)


def _permanent_artifact_paths(root: Path) -> list[Path]:
    paths: list[Path] = []
    for path in root.rglob("*"):
        if _has_symlink_component(path, root):
            raise ExperimentOrchestrationError(
                f"permanent artifact is a symlink or escapes its root: {path}"
            )
        if not path.is_file() or path in {
            root / CHECKSUM_NAME,
            root / LOCK_NAME,
        }:
            continue
        if not _is_path_within(path.resolve(), root):
            raise ExperimentOrchestrationError(
                f"permanent artifact escapes its root: {path}"
            )
        paths.append(path)
    return paths


def _verify_sha256sums(root: Path) -> None:
    path = root / CHECKSUM_NAME
    if _has_symlink_component(path, root):
        raise ExperimentOrchestrationError("final artifact SHA256SUMS must not be a symlink")
    if not path.is_file():
        raise ExperimentOrchestrationError("final artifact is missing SHA256SUMS")
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, separator, relative = line.partition("  ")
        if not separator or not SHA256_PATTERN.fullmatch(digest) or not relative:
            raise ExperimentOrchestrationError("SHA256SUMS contains an invalid row")
        if relative in entries:
            raise ExperimentOrchestrationError("SHA256SUMS contains a duplicate path")
        candidate = (root / relative).resolve()
        if not _is_path_within(candidate, root) or not candidate.is_file():
            raise ExperimentOrchestrationError("SHA256SUMS references a missing or unsafe path")
        entries[relative] = digest
    expected = {str(item.relative_to(root)) for item in _permanent_artifact_paths(root)}
    if set(entries) != expected:
        raise ExperimentOrchestrationError("SHA256SUMS does not cover exactly the permanent artifacts")
    for relative, expected_digest in entries.items():
        if sha256_file(root / relative) != expected_digest:
            raise ExperimentOrchestrationError(f"SHA256SUMS mismatch: {relative}")


def _finalize(
    *,
    artifact_root: Path,
    state: dict[str, Any],
    plan: tuple[ProcessSpec, ...],
    release_identity: Mapping[str, str],
    config_sha256: str,
    process_plan_sha256: str,
) -> None:
    """Seal a complete root after every mutable log/state write is done."""
    manifest = _read_json_object(artifact_root / "run_manifest.json", "run manifest")
    _validate_manifest(
        manifest,
        plan=plan,
        release_identity=release_identity,
        config_sha256=config_sha256,
        process_plan_sha256=process_plan_sha256,
    )
    _validate_config_snapshot(artifact_root, manifest, config_sha256=config_sha256)
    for spec in plan:
        _validate_complete_record(
            spec,
            artifact_root=artifact_root,
            state=state,
            release_identity=release_identity,
            config_sha256=config_sha256,
            process_plan_sha256=process_plan_sha256,
        )
    checksum_path = artifact_root / CHECKSUM_NAME
    if state["finalization"].get("status") == "complete" and checksum_path.is_file():
        _verify_sha256sums(artifact_root)
        return
    _remove_stale_checksums(artifact_root)
    state["finalization"] = {
        "status": "complete",
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "sha256sums": CHECKSUM_NAME,
    }
    # Deliberately the final mutable artifact before checksumming.
    atomic_write_json(artifact_root / "state.json", state)
    write_sha256sums(artifact_root, _permanent_artifact_paths(artifact_root))
    _verify_sha256sums(artifact_root)


def _new_manifest(
    *,
    config_path: Path,
    plan: tuple[ProcessSpec, ...],
    release_identity: Mapping[str, str],
    config_sha256: str,
    process_plan_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT_NAME,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "release_identity": dict(release_identity),
        "config": str(config_path),
        "config_sha256": config_sha256,
        "config_snapshot": CONFIG_SNAPSHOT_NAME,
        "config_snapshot_sha256": config_sha256,
        "process_plan_sha256": process_plan_sha256,
        "process_plan": _plan_payload(plan),
        "run_kind": plan[0].run_kind,
        "automatic_runpod_actions": False,
    }


def run_experiment(
    config_path: Path,
    *,
    artifact_root: Path | None = None,
    resume: bool = False,
    selected_stages: set[str] | None = None,
    run_kind: str = RUN_KIND_FORMAL,
    keep_going: bool = False,
) -> Path:
    """Run selected stages only after immutable provenance checks pass.

    With ``keep_going`` a failed process no longer stops the run: processes
    that depend on it are skipped, independent ones continue, and every
    failure is reported together at the end.  A smoke run uses it by default
    so one pass surfaces every broken stage type.
    """
    config_path = Path(config_path).resolve()
    plan = build_process_plan(config_path, run_kind)
    plan_by_id = {spec.process_id: spec for spec in plan}
    known_stages = {spec.stage for spec in plan}
    if selected_stages is not None and not selected_stages.issubset(known_stages):
        raise ExperimentOrchestrationError("selected stages are not in the canonical process plan")
    if selected_stages is not None and "profile" in selected_stages:
        selected_stages = {*selected_stages, "profile-report"}
    release_identity = _validated_release_identity()
    config_sha256 = sha256_file(config_path)
    process_plan_sha256 = _plan_sha256(plan)
    root = artifact_root.resolve() if artifact_root is not None else _new_artifact_root(run_kind)
    root = _artifact_root(str(root))
    manifest_path = root / "run_manifest.json"
    state_path = root / "state.json"
    if resume:
        if not root.is_dir():
            raise ExperimentOrchestrationError("cannot resume a missing artifact root")
    else:
        try:
            root.mkdir(parents=True, exist_ok=False)
        except FileExistsError as error:
            raise ExperimentOrchestrationError(
                f"refusing to overwrite existing artifact root: {root}"
            ) from error

    print(f"[orchestrator] artifact_root={root}", flush=True)

    with _artifact_lock(root):
        if resume:
            if not manifest_path.is_file() or not state_path.is_file():
                raise ExperimentOrchestrationError(
                    "resume requires a complete schema-v2 run_manifest.json and state.json"
                )
            manifest = _read_json_object(manifest_path, "run manifest")
            _validate_manifest(
                manifest,
                plan=plan,
                release_identity=release_identity,
                config_sha256=config_sha256,
                process_plan_sha256=process_plan_sha256,
            )
            _validate_config_snapshot(root, manifest, config_sha256=config_sha256)
            state = _load_state(
                state_path,
                plan,
                release_identity=release_identity,
                config_sha256=config_sha256,
                process_plan_sha256=process_plan_sha256,
            )
        else:
            _write_config_snapshot(
                config_path,
                root,
                config_sha256=config_sha256,
            )
            atomic_write_json(
                manifest_path,
                _new_manifest(
                    config_path=config_path,
                    plan=plan,
                    release_identity=release_identity,
                    config_sha256=config_sha256,
                    process_plan_sha256=process_plan_sha256,
                ),
            )
            state = _initial_state(
                plan,
                release_identity=release_identity,
                config_sha256=config_sha256,
                process_plan_sha256=process_plan_sha256,
            )
            atomic_write_json(state_path, state)

        # A worker must consume the immutable local copy, never a config file
        # that could be modified outside the artifact root while the run is in
        # progress.  The source path is used only for the initial identity
        # comparison above.
        worker_config_path = root / CONFIG_SNAPSHOT_NAME
        failed: dict[str, str] = {}
        blocked: dict[str, list[str]] = {}

        for spec in plan:
            if selected_stages is not None and spec.stage not in selected_stages:
                continue
            unmet = [
                process_id
                for process_id in spec.depends_on
                if process_id in failed or process_id in blocked
            ]
            if unmet:
                blocked[spec.process_id] = unmet
                print(
                    f"[orchestrator] skipping {spec.process_id}: blocked by {', '.join(unmet)}",
                    flush=True,
                )
                continue
            record = state["processes"][spec.process_id]
            if record["status"] == "complete":
                _validate_complete_record(
                    spec,
                    artifact_root=root,
                    state=state,
                    release_identity=release_identity,
                    config_sha256=config_sha256,
                    process_plan_sha256=process_plan_sha256,
                )
                continue
            _ensure_predecessors_complete(
                spec,
                artifact_root=root,
                state=state,
                plan_by_id=plan_by_id,
                release_identity=release_identity,
                config_sha256=config_sha256,
                process_plan_sha256=process_plan_sha256,
            )
            process_result = _result_path(root, spec)
            if resume and process_result.is_file():
                if state["processes"][spec.process_id].get("status") != "running":
                    raise ExperimentOrchestrationError(
                        f"orphan result.json for {spec.process_id} cannot be bound to this release"
                    )
                _record_complete(
                    spec,
                    artifact_root=root,
                    state=state,
                    release_identity=release_identity,
                    config_sha256=config_sha256,
                    process_plan_sha256=process_plan_sha256,
                    recovered=True,
                )
                atomic_write_json(state_path, state)
                continue
            if record["status"] in {"running", "failed"}:
                record["status"] = "pending"
                record["resumed_after_interruption"] = True
                atomic_write_json(state_path, state)
            try:
                _run_process(
                    spec,
                    config_path=worker_config_path,
                    artifact_root=root,
                    state=state,
                    release_identity=release_identity,
                    config_sha256=config_sha256,
                    process_plan_sha256=process_plan_sha256,
                )
            except ExperimentOrchestrationError as error:
                if not keep_going:
                    raise
                failed[spec.process_id] = str(error)
                print(f"[orchestrator] {spec.process_id} failed; continuing: {error}", flush=True)

        if failed or blocked:
            lines = [f"{process_id}: {reason}" for process_id, reason in failed.items()]
            lines += [
                f"{process_id}: blocked by {', '.join(reasons)}"
                for process_id, reasons in blocked.items()
            ]
            raise ExperimentOrchestrationError(
                f"{len(failed)} process(es) failed and {len(blocked)} were skipped:\n"
                + "\n".join(lines)
            )

        if selected_stages is None or "aggregate" in selected_stages:
            aggregate = next(spec for spec in plan if spec.stage == "aggregate")
            if state["processes"][aggregate.process_id]["status"] == "complete":
                _finalize(
                    artifact_root=root,
                    state=state,
                    plan=plan,
                    release_identity=release_identity,
                    config_sha256=config_sha256,
                    process_plan_sha256=process_plan_sha256,
                )
    return root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true")
    selection.add_argument(
        "--stage",
        action="append",
        choices=(
            "data",
            "preflight",
            "baseline",
            "kernels",
            "numerical",
            "memory",
            "warmup",
            "throughput",
            "profile",
            "profile-report",
            "quality",
            "aggregate",
        ),
    )
    parser.add_argument("--artifact-root")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "run every process on the head of each quality dataset in a separate, "
            "non-formal artifact root; implies --keep-going"
        ),
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="continue independent processes after a failure and report all failures at the end",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.resume and not args.artifact_root:
        raise ExperimentOrchestrationError("--resume requires --artifact-root")
    selected = None if args.all else set(args.stage)
    root = run_experiment(
        Path(args.config),
        artifact_root=Path(args.artifact_root) if args.artifact_root else None,
        resume=args.resume,
        selected_stages=selected,
        run_kind=RUN_KIND_SMOKE if args.smoke else RUN_KIND_FORMAL,
        keep_going=args.keep_going or args.smoke,
    )
    print(root)


if __name__ == "__main__":
    main()
