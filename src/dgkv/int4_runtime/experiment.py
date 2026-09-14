"""Process-isolated orchestration for the complete H100 experiment."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dgkv.capture_io import atomic_write_json
from dgkv.int4_runtime.config import load_h100_int4_config
from dgkv.int4_runtime.layout import CACHE_MODE_DIRECT, CACHE_MODE_F16, CACHE_MODE_VALIDATE

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "h100_fp8_int4.yaml"

IMAGE_PATTERN = re.compile(
    r"^ghcr\.io/felipebocajr/diffusiongemma-kv-profiling@sha256:[0-9a-f]{64}$"
)
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")


class ExperimentOrchestrationError(RuntimeError):
    """Raised when process isolation or artifact state is invalid."""


@dataclass(frozen=True)
class ProcessSpec:
    process_id: str
    stage: str
    mode: str | None = None
    capacity: int | None = None
    profile_cuda: bool = False


def build_process_plan(config_path: Path) -> tuple[ProcessSpec, ...]:
    """Return the canonical independent-process sequence."""
    config = load_h100_int4_config(config_path)
    plan: list[ProcessSpec] = [
        ProcessSpec("00-data-stage", "data"),
        ProcessSpec("01-preflight", "preflight", CACHE_MODE_F16),
        ProcessSpec("02-kernel-validation", "kernels"),
        ProcessSpec("03-numerical-validation", "numerical", CACHE_MODE_VALIDATE),
        ProcessSpec("04-direct-parity", "numerical", CACHE_MODE_DIRECT),
    ]
    process_number = 5
    for capacity in config.memory_token_capacities:
        for mode in config.formal_comparison_modes:
            plan.append(
                ProcessSpec(
                    f"{process_number:02d}-memory-{capacity}-{mode.lower()}",
                    "memory",
                    mode,
                    capacity,
                )
            )
            process_number += 1
    for mode in (CACHE_MODE_F16, CACHE_MODE_DIRECT):
        plan.append(
            ProcessSpec(
                f"{process_number:02d}-warmup-{mode.lower()}",
                "warmup",
                mode,
            )
        )
        process_number += 1
    for index, mode in enumerate(config.throughput_process_order, start=1):
        plan.append(
            ProcessSpec(
                f"{process_number:02d}-throughput-{index}-{mode.lower()}",
                "throughput",
                mode,
            )
        )
        process_number += 1
    for mode in (CACHE_MODE_F16, CACHE_MODE_DIRECT):
        plan.append(
            ProcessSpec(
                f"{process_number:02d}-profile-{mode.lower()}",
                "profile",
                mode,
                profile_cuda=True,
            )
        )
        process_number += 1
    for mode in (CACHE_MODE_F16, CACHE_MODE_DIRECT):
        plan.append(
            ProcessSpec(
                f"{process_number:02d}-quality-{mode.lower()}",
                "quality",
                mode,
            )
        )
        process_number += 1
    plan.append(ProcessSpec(f"{process_number:02d}-aggregate", "aggregate"))
    return tuple(plan)


def _artifact_root(value: str) -> Path:
    root = Path(value).resolve()
    persistent_raw = os.environ.get("DGKV_PERSISTENT_ROOT", "")
    if not persistent_raw:
        raise ExperimentOrchestrationError(
            "DGKV_PERSISTENT_ROOT must identify the mounted network volume"
        )
    persistent = Path(persistent_raw).resolve()
    try:
        root.relative_to(persistent / "artifacts")
    except ValueError as error:
        raise ExperimentOrchestrationError(
            "artifact root must be below DGKV_PERSISTENT_ROOT/artifacts"
        ) from error
    return root


def _new_artifact_root() -> Path:
    persistent = Path(os.environ.get("DGKV_PERSISTENT_ROOT", "")).resolve()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return _artifact_root(str(persistent / "artifacts" / f"h100-fp8-int4-{stamp}"))


def _validated_release_identity() -> tuple[str, str]:
    image = os.environ.get("DGKV_IMAGE_REFERENCE", "")
    commit = os.environ.get("DGKV_SOURCE_COMMIT", "")
    if not IMAGE_PATTERN.fullmatch(image):
        raise ExperimentOrchestrationError("DGKV_IMAGE_REFERENCE must be an immutable GHCR digest")
    if not COMMIT_PATTERN.fullmatch(commit):
        raise ExperimentOrchestrationError("DGKV_SOURCE_COMMIT must be a 40-character commit")
    embedded_commit_path = PROJECT_ROOT / "SOURCE_COMMIT"
    if embedded_commit_path.is_file():
        embedded_commit = embedded_commit_path.read_text(encoding="utf-8").strip()
        if commit != embedded_commit:
            raise ExperimentOrchestrationError(
                "DGKV_SOURCE_COMMIT does not match the commit embedded in the image"
            )
    return image, commit


def _initial_state(plan: tuple[ProcessSpec, ...]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "processes": {
            spec.process_id: {"status": "pending", "stage": spec.stage} for spec in plan
        },
    }


def _load_state(path: Path, plan: tuple[ProcessSpec, ...]) -> dict[str, Any]:
    import json

    if not path.is_file():
        return _initial_state(plan)
    state = json.loads(path.read_text(encoding="utf-8"))
    expected = {spec.process_id for spec in plan}
    found = set(state.get("processes", {}))
    if found != expected:
        raise ExperimentOrchestrationError("resume state does not match the canonical process plan")
    return state


def _run_process(
    spec: ProcessSpec,
    *,
    config_path: Path,
    artifact_root: Path,
    state: dict[str, Any],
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
    if spec.profile_cuda:
        command.append("--profile-cuda")
    record = state["processes"][spec.process_id]
    record.update(
        {
            "status": "running",
            "started_at_utc": datetime.now(UTC).isoformat(),
            "command": command,
        }
    )
    atomic_write_json(artifact_root / "state.json", state)
    log_path = process_root / "process.log"
    with log_path.open("a", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            cwd=Path(__file__).parents[3],
            env=os.environ.copy(),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
    record["finished_at_utc"] = datetime.now(UTC).isoformat()
    record["returncode"] = completed.returncode
    if completed.returncode != 0:
        record["status"] = "failed"
        atomic_write_json(artifact_root / "state.json", state)
        raise ExperimentOrchestrationError(
            f"{spec.process_id} failed; inspect {log_path}"
        )
    if not (process_root / "result.json").is_file():
        raise ExperimentOrchestrationError(f"{spec.process_id} produced no result.json")
    record["status"] = "complete"
    record["result"] = str((process_root / "result.json").relative_to(artifact_root))
    atomic_write_json(artifact_root / "state.json", state)


def run_experiment(
    config_path: Path,
    *,
    artifact_root: Path | None = None,
    resume: bool = False,
    selected_stages: set[str] | None = None,
) -> Path:
    """Run every selected stage, preserving an atomic resume state."""
    config_path = Path(config_path).resolve()
    plan = build_process_plan(config_path)
    image, commit = _validated_release_identity()
    root = artifact_root.resolve() if artifact_root is not None else _new_artifact_root()
    root = _artifact_root(str(root))
    if root.exists() and not resume:
        raise ExperimentOrchestrationError(f"refusing to overwrite existing artifact root: {root}")
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "state.json"
    state = _load_state(state_path, plan)
    manifest_path = root / "run_manifest.json"
    if not manifest_path.exists():
        atomic_write_json(
            manifest_path,
            {
                "schema_version": 1,
                "experiment": "h100_fp8_int4",
                "created_at_utc": datetime.now(UTC).isoformat(),
                "image_reference": image,
                "source_commit": commit,
                "config": str(config_path),
                "process_plan": [asdict(spec) for spec in plan],
                "automatic_runpod_actions": False,
            },
        )
    for spec in plan:
        if selected_stages is not None and spec.stage not in selected_stages:
            continue
        record = state["processes"][spec.process_id]
        process_result = root / "processes" / spec.process_id / "result.json"
        if record["status"] == "complete":
            result = root / str(record.get("result", ""))
            if result.is_file():
                continue
            raise ExperimentOrchestrationError(
                f"resume state marks {spec.process_id} complete but its result is missing"
            )
        if resume and process_result.is_file():
            import json

            payload = json.loads(process_result.read_text(encoding="utf-8"))
            if payload.get("stage") != spec.stage or (
                spec.mode is not None and payload.get("mode") != spec.mode
            ):
                raise ExperimentOrchestrationError(
                    f"existing result does not match {spec.process_id}"
                )
            record.update(
                {
                    "status": "complete",
                    "result": str(process_result.relative_to(root)),
                    "recovered_on_resume": True,
                }
            )
            atomic_write_json(state_path, state)
            continue
        _run_process(spec, config_path=config_path, artifact_root=root, state=state)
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
            "kernels",
            "numerical",
            "memory",
            "warmup",
            "throughput",
            "profile",
            "quality",
            "aggregate",
        ),
    )
    parser.add_argument("--artifact-root")
    parser.add_argument("--resume", action="store_true")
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
    )
    print(root)


if __name__ == "__main__":
    main()
