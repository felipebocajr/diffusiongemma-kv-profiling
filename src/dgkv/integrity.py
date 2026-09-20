"""Artifact-level integrity checks used before manual retrieval from a pod."""

from __future__ import annotations

import json
import os
import re
from hashlib import sha256
from pathlib import Path

from .capture_io import sha256_file


class IntegrityError(ValueError):
    pass


_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_H100_EXPERIMENT = "h100_fp8_int4"
_H100_SCHEMA_VERSION = 2
_H100_IMAGE_PATTERN = re.compile(
    r"^ghcr\.io/felipebocajr/diffusiongemma-kv-profiling@sha256:[0-9a-f]{64}$"
)
_H100_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")


def _lexical_path(path: Path) -> Path:
    return Path(os.path.abspath(path))


def _has_symlink_component(path: Path, root: Path) -> bool:
    candidate = _lexical_path(path)
    boundary = _lexical_path(root)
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


def _permanent_artifact_paths(root: Path) -> set[Path]:
    paths: set[Path] = set()
    for path in root.rglob("*"):
        if _has_symlink_component(path, root):
            raise IntegrityError(f"artifact contains a symlink or unsafe path: {path}")
        if path.is_file() and path not in {
            root / "SHA256SUMS",
            root / ".orchestration.lock",
        }:
            paths.add(path.resolve())
    return paths


def verify_sha256sums(output_root: Path, *, require_complete: bool = False) -> list[Path]:
    """Verify a checksum manifest, optionally requiring complete root coverage.

    Legacy artifacts may intentionally checksum a selected report subset, so
    the strict coverage mode is opt-in.  The H100 final-artifact tools enable
    it to prove that every immutable run file was covered before transfer.
    """
    output_root = Path(output_root)
    if output_root.is_symlink() or not output_root.is_dir():
        raise IntegrityError(f"artifact root must be a regular directory: {output_root}")
    output_root = output_root.resolve()
    sums_path = output_root / "SHA256SUMS"
    if sums_path.is_symlink() or not sums_path.is_file():
        raise IntegrityError(f"missing checksum manifest: {sums_path}")
    verified: list[Path] = []
    seen: set[Path] = set()
    root_resolved = output_root.resolve()
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            expected, relative = line.split("  ", maxsplit=1)
        except ValueError as error:
            raise IntegrityError(f"invalid SHA256SUMS line: {line!r}") from error
        if not _SHA256_PATTERN.fullmatch(expected):
            raise IntegrityError(f"invalid SHA256SUMS digest: {expected!r}")
        candidate = output_root / relative
        if _has_symlink_component(candidate, output_root):
            raise IntegrityError(f"checksum target must not be a symlink: {relative}")
        path = candidate.resolve()
        try:
            path.resolve().relative_to(root_resolved)
        except ValueError as error:
            raise IntegrityError(f"checksum target escapes artifact root: {relative}") from error
        if not path.is_file():
            raise IntegrityError(f"checksum target does not exist: {relative}")
        if relative != str(path.relative_to(root_resolved)):
            raise IntegrityError(f"checksum target is not canonical: {relative}")
        if path in seen:
            raise IntegrityError(f"duplicate checksum target: {relative}")
        actual = sha256_file(path)
        if actual != expected:
            raise IntegrityError(f"checksum mismatch: {relative}")
        verified.append(path)
    if not verified:
        raise IntegrityError("checksum manifest was empty")
    if require_complete:
        expected = _permanent_artifact_paths(output_root)
        if set(verified) != expected:
            missing = sorted(str(path.relative_to(output_root)) for path in expected - set(verified))
            extra = sorted(str(path.relative_to(output_root)) for path in set(verified) - expected)
            raise IntegrityError(
                f"checksum manifest does not cover exactly the artifact files; missing={missing}, extra={extra}"
            )
    return verified


def verify_finalized_artifact(output_root: Path) -> list[Path]:
    """Verify both parent finalization state and complete artifact coverage."""
    root = Path(output_root)
    if root.is_symlink() or not root.is_dir():
        raise IntegrityError(f"artifact root must be a regular directory: {root}")
    root = root.resolve()
    state_path = root / "state.json"
    if _has_symlink_component(state_path, root) or not state_path.is_file():
        raise IntegrityError(f"finalized artifact has no regular state.json: {root}")
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise IntegrityError(f"final state is invalid JSON: {state_path}") from error
    finalization = state.get("finalization") if isinstance(state, dict) else None
    if not isinstance(finalization, dict) or finalization.get("status") != "complete":
        raise IntegrityError("artifact root is not finalized by the parent orchestrator")
    return verify_sha256sums(root, require_complete=True)


def _read_h100_json(root: Path, relative: str, label: str) -> dict[str, object]:
    path = root / relative
    if _has_symlink_component(path, root) or not path.is_file():
        raise IntegrityError(f"H100 {label} is missing or unsafe: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise IntegrityError(f"H100 {label} is not valid JSON: {path}") from error
    if not isinstance(payload, dict):
        raise IntegrityError(f"H100 {label} must be a JSON object: {path}")
    return payload


def _h100_process_payload(spec: object) -> dict[str, object]:
    """Serialize an experiment ProcessSpec without importing it at module load time."""
    payload: dict[str, object] = {
        "process_id": str(spec.process_id),
        "stage": str(spec.stage),
        "mode": spec.mode,
        "capacity": spec.capacity,
        "profile_cuda": bool(spec.profile_cuda),
        "depends_on": list(spec.depends_on),
        "run_kind": str(spec.run_kind),
    }
    if getattr(spec, "benchmark", None) is not None:
        payload["benchmark"] = spec.benchmark
    return payload


def _canonical_json_sha256(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def verify_finalized_h100_int4_artifact(output_root: Path) -> list[Path]:
    """Verify a sealed artifact is specifically the schema-v2 H100 experiment.

    ``verify_finalized_artifact`` remains intentionally generic for historical
    artifacts.  This stricter verifier is used by the H100 package and fetch
    helpers so a syntactically finalized legacy root cannot be labelled or
    transferred as a final H100 INT4 result.
    """
    verified = verify_finalized_artifact(output_root)
    root = Path(output_root).resolve()
    state = _read_h100_json(root, "state.json", "state")
    manifest = _read_h100_json(root, "run_manifest.json", "run manifest")
    for label, payload in (("state", state), ("run manifest", manifest)):
        if payload.get("schema_version") != _H100_SCHEMA_VERSION:
            raise IntegrityError(f"H100 {label} does not use schema-v2")
        if payload.get("experiment") != _H100_EXPERIMENT:
            raise IntegrityError(f"H100 {label} is not the INT4 experiment")

    release_identity = manifest.get("release_identity")
    if not isinstance(release_identity, dict):
        raise IntegrityError("H100 run manifest has no release identity")
    image = release_identity.get("image_reference")
    commit = release_identity.get("source_commit")
    if not isinstance(image, str) or not _H100_IMAGE_PATTERN.fullmatch(image):
        raise IntegrityError("H100 run manifest has an invalid immutable image reference")
    if not isinstance(commit, str) or not _H100_COMMIT_PATTERN.fullmatch(commit):
        raise IntegrityError("H100 run manifest has an invalid source commit")
    if state.get("release_identity") != release_identity:
        raise IntegrityError("H100 state release identity differs from the run manifest")

    config_sha256 = manifest.get("config_sha256")
    if not isinstance(config_sha256, str) or not _SHA256_PATTERN.fullmatch(config_sha256):
        raise IntegrityError("H100 run manifest has an invalid config hash")
    if state.get("config_sha256") != config_sha256:
        raise IntegrityError("H100 state config hash differs from the run manifest")
    if (
        manifest.get("config_snapshot") != "h100_fp8_int4.config.yaml"
        or manifest.get("config_snapshot_sha256") != config_sha256
    ):
        raise IntegrityError("H100 run manifest does not bind its immutable config snapshot")
    snapshot = root / "h100_fp8_int4.config.yaml"
    if _has_symlink_component(snapshot, root) or not snapshot.is_file():
        raise IntegrityError("H100 config snapshot is missing or unsafe")
    if sha256_file(snapshot) != config_sha256:
        raise IntegrityError("H100 config snapshot hash differs from the manifest")

    # This lazy import avoids coupling generic checksum verification to the
    # optional H100 runtime until the caller explicitly asks for this format.
    from dgkv.int4_runtime.experiment import build_process_plan

    run_kind = manifest.get("run_kind")
    if run_kind not in ("formal", "smoke"):
        raise IntegrityError("H100 run manifest has no valid run kind")
    expected_plan = [
        _h100_process_payload(spec) for spec in build_process_plan(snapshot, str(run_kind))
    ]
    plan = manifest.get("process_plan")
    if plan != expected_plan:
        raise IntegrityError("H100 run manifest does not contain the canonical process plan")
    process_plan_sha256 = _canonical_json_sha256(expected_plan)
    if manifest.get("process_plan_sha256") != process_plan_sha256:
        raise IntegrityError("H100 run manifest process-plan hash is invalid")
    if state.get("process_plan_sha256") != process_plan_sha256:
        raise IntegrityError("H100 state process-plan hash differs from the run manifest")
    if manifest.get("automatic_runpod_actions") is not False:
        raise IntegrityError("H100 run manifest permits automatic RunPod actions")

    state_processes = state.get("processes")
    if not isinstance(state_processes, dict):
        raise IntegrityError("H100 state has no process records")
    expected_ids = {str(item["process_id"]) for item in expected_plan}
    if set(state_processes) != expected_ids:
        raise IntegrityError("H100 state process records differ from the canonical plan")
    for expected in expected_plan:
        process_id = str(expected["process_id"])
        record = state_processes.get(process_id)
        if not isinstance(record, dict):
            raise IntegrityError(f"H100 state record is invalid: {process_id}")
        for field, value in expected.items():
            if record.get(field) != value:
                raise IntegrityError(f"H100 state record differs from the plan: {process_id}.{field}")
        if record.get("status") != "complete" or record.get("returncode") != 0:
            raise IntegrityError(f"H100 process is not a successful completed worker: {process_id}")
        result_relative = f"processes/{process_id}/result.json"
        if record.get("result") != result_relative:
            raise IntegrityError(f"H100 state result path is invalid: {process_id}")
        recorded_hash = record.get("result_sha256")
        if not isinstance(recorded_hash, str) or not _SHA256_PATTERN.fullmatch(recorded_hash):
            raise IntegrityError(f"H100 state result hash is invalid: {process_id}")
        result_path = root / result_relative
        if _has_symlink_component(result_path, root) or not result_path.is_file():
            raise IntegrityError(f"H100 result is missing or unsafe: {process_id}")
        if sha256_file(result_path) != recorded_hash:
            raise IntegrityError(f"H100 result hash differs from state: {process_id}")
        result = _read_h100_json(root, result_relative, f"result {process_id}")
        for field, value in {
            "schema_version": _H100_SCHEMA_VERSION,
            "process_id": process_id,
            "stage": expected["stage"],
            "mode": expected["mode"],
            "capacity": expected["capacity"],
            "profile_cuda": expected["profile_cuda"],
            "process_spec": expected,
            "release_identity": release_identity,
            "config_sha256": config_sha256,
            "process_plan_sha256": process_plan_sha256,
        }.items():
            if result.get(field) != value:
                raise IntegrityError(f"H100 result provenance differs from the plan: {process_id}.{field}")
    return verified
