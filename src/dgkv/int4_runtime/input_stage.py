"""Explicit staging and offline validation for the H100 INT4 experiment inputs.

The staging command is deliberately separate from the H100 experiment worker:
it may download the pinned model and GSM8K lock on an explicitly authorized
staging machine, while the experiment itself only validates those immutable
inputs with Hugging Face offline mode enabled.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Mapping
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any

from dgkv.capture_io import atomic_write_json, atomic_write_text, sha256_file
from dgkv.int4_runtime.config import H100INT4Config, load_h100_int4_config
from dgkv.v1_test_benchmark import (
    MIN_VOLUME_FREE_BYTES,
    MODEL_STAGE_MANIFEST,
    V1TestBenchmarkError,
    _is_safe_hf_snapshot_file,
    _snapshot_relative_path,
    load_v1_test_config,
    validate_offline_model_stage,
)
from dgkv.v1_test_model_stage import stage_model_snapshot

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "h100_fp8_int4.yaml"
V1_CONFIG_PATH = PROJECT_ROOT / "configs" / "h100_fp8_v1_test.yaml"
INPUTS_MANIFEST = "inputs_manifest.json"
GSM8K_CONFIG = "main"
GSM8K_SPLIT = "test"
GSM8K_LOCK_NAME = "test.jsonl"
GSM8K_MANIFEST_NAME = "manifest.json"
HUMANEVAL_CONFIG = "openai_humaneval"
HUMANEVAL_SPLIT = "test"
HUMANEVAL_LOCK_NAME = "test.jsonl"
HUMANEVAL_MANIFEST_NAME = "manifest.json"
_EPHEMERAL_FILESYSTEMS = frozenset({"overlay", "tmpfs", "ramfs", "devtmpfs"})


class InputStageError(RuntimeError):
    """Raised when the staged H100 inputs are absent, mutable, or inconsistent."""


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _unescape_mount_path(value: str) -> str:
    return (
        value.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def _mount_record(path: Path) -> tuple[Path, str] | None:
    """Return the deepest Linux mount point and filesystem containing ``path``."""
    mountinfo = Path("/proc/self/mountinfo")
    if not mountinfo.is_file():  # pragma: no cover - Linux containers always provide it
        return None
    target = path.resolve()
    candidates: list[tuple[int, Path, str]] = []
    for line in mountinfo.read_text(encoding="utf-8").splitlines():
        try:
            left, right = line.split(" - ", maxsplit=1)
            fields = left.split()
            mount_point = Path(_unescape_mount_path(fields[4]))
            filesystem_type = right.split()[0]
        except (IndexError, ValueError):
            continue
        if _is_within(target, mount_point):
            candidates.append((len(mount_point.parts), mount_point, filesystem_type))
    if not candidates:
        return None
    _, mount_point, filesystem_type = max(candidates, key=lambda candidate: candidate[0])
    return mount_point, filesystem_type


def _mount_filesystem_type(path: Path) -> str | None:
    """Return the filesystem type of the deepest Linux mount containing ``path``."""
    record = _mount_record(path)
    return None if record is None else record[1]


def validate_persistent_root(persistent_root: Path) -> Path:
    """Fail closed unless the root sits below a dedicated persistent mount."""
    root = Path(persistent_root).resolve()
    if not root.is_dir():
        raise InputStageError("persistent_root must be an existing mounted directory")
    if root == Path("/"):
        raise InputStageError("persistent_root must be below a dedicated mounted volume")
    record = _mount_record(root)
    if record is None:
        raise InputStageError("could not determine the persistent_root filesystem type")
    mount_point, filesystem_type = record
    if mount_point == Path("/"):
        raise InputStageError("persistent_root must be below a dedicated mounted volume")
    if filesystem_type in _EPHEMERAL_FILESYSTEMS:
        raise InputStageError(
            "persistent_root is on an ephemeral filesystem "
            f"({filesystem_type}); use the mounted network volume"
        )
    return root


def _validate_persistent_child(path: Path, root: Path, label: str) -> Path:
    """Reject an ephemeral nested mount hidden below the network-volume root."""
    candidate = Path(path).resolve()
    if not _is_within(candidate, root):
        raise InputStageError(f"{label} must be below DGKV_PERSISTENT_ROOT")
    record = _mount_record(candidate)
    if record is None:
        raise InputStageError(f"could not determine the {label} filesystem type")
    mount_point, filesystem_type = record
    if mount_point == Path("/"):
        raise InputStageError(f"{label} must be below a dedicated mounted volume")
    if filesystem_type in _EPHEMERAL_FILESYSTEMS:
        raise InputStageError(
            f"{label} is on an ephemeral filesystem ({filesystem_type}); use the mounted volume"
        )
    return candidate


def config_contract_sha256(config: H100INT4Config) -> str:
    """Hash the resolved strict configuration rather than a YAML representation."""
    encoded = json.dumps(asdict(config), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def _validate_model_alignment(config: H100INT4Config) -> Any:
    v1_config = load_v1_test_config(V1_CONFIG_PATH)
    if config.execution_repository != v1_config.model_repository:
        raise InputStageError("H100 INT4 execution repository differs from the staged FP8 model")
    if config.execution_revision != v1_config.model_revision:
        raise InputStageError("H100 INT4 execution revision differs from the staged FP8 model")
    return v1_config


def _gsm8k_directory(root: Path, config: H100INT4Config) -> Path:
    return root / "datasets" / "gsm8k" / config.gsm8k_revision


def _gsm8k_paths(root: Path, config: H100INT4Config) -> tuple[Path, Path]:
    directory = _gsm8k_directory(root, config)
    return directory / GSM8K_LOCK_NAME, directory / GSM8K_MANIFEST_NAME


def _load_json_mapping(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise InputStageError(f"{label} is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise InputStageError(f"{label} is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise InputStageError(f"{label} must be a JSON object: {path}")
    return value


def _exact(actual: object, expected: object, label: str) -> None:
    if actual != expected:
        raise InputStageError(f"{label} must equal {expected!r}; found {actual!r}")


def _validate_gsm8k_rows(lock_path: Path, config: H100INT4Config) -> list[dict[str, str | int]]:
    if not lock_path.is_file():
        raise InputStageError(f"GSM8K lock is missing: {lock_path}")
    rows: list[dict[str, str | int]] = []
    for expected_index, line in enumerate(lock_path.read_text(encoding="utf-8").splitlines()):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise InputStageError(f"GSM8K lock contains invalid JSON at index {expected_index}") from error
        if not isinstance(row, dict):
            raise InputStageError(f"GSM8K lock row {expected_index} must be an object")
        if row.get("index") != expected_index:
            raise InputStageError("GSM8K lock indices must be contiguous and canonical")
        question = row.get("question")
        answer = row.get("answer")
        if not isinstance(question, str) or not question:
            raise InputStageError(f"GSM8K lock row {expected_index} has no question")
        if not isinstance(answer, str) or not answer:
            raise InputStageError(f"GSM8K lock row {expected_index} has no answer")
        rows.append({"index": expected_index, "question": question, "answer": answer})
    if len(rows) != config.gsm8k_expected_examples:
        raise InputStageError(
            "GSM8K lock does not contain the configured example count: "
            f"{len(rows)} versus {config.gsm8k_expected_examples}"
        )
    return rows


def validate_gsm8k_lock(root: Path, config: H100INT4Config) -> dict[str, Any]:
    """Verify the pinned GSM8K JSONL and its companion manifest without network access."""
    root = Path(root).resolve()
    lock_path, manifest_path = _gsm8k_paths(root, config)
    manifest = _load_json_mapping(manifest_path, "GSM8K manifest")
    _exact(manifest.get("schema_version"), 1, "GSM8K manifest.schema_version")
    _exact(manifest.get("repository"), config.gsm8k_repository, "GSM8K manifest.repository")
    _exact(manifest.get("revision"), config.gsm8k_revision, "GSM8K manifest.revision")
    _exact(manifest.get("config"), GSM8K_CONFIG, "GSM8K manifest.config")
    _exact(manifest.get("split"), GSM8K_SPLIT, "GSM8K manifest.split")
    _exact(manifest.get("examples"), config.gsm8k_expected_examples, "GSM8K manifest.examples")
    expected_relative = str(lock_path.relative_to(root))
    _exact(manifest.get("lock_relative_path"), expected_relative, "GSM8K manifest.lock_relative_path")
    lock_sha256 = sha256_file(lock_path)
    _exact(manifest.get("sha256"), lock_sha256, "GSM8K manifest.sha256")
    rows = _validate_gsm8k_rows(lock_path, config)
    return {
        "repository": config.gsm8k_repository,
        "revision": config.gsm8k_revision,
        "config": GSM8K_CONFIG,
        "split": GSM8K_SPLIT,
        "examples": len(rows),
        "lock_path": str(lock_path),
        "lock_relative_path": expected_relative,
        "sha256": lock_sha256,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "rows": rows,
    }


def _stage_gsm8k_lock(root: Path, config: H100INT4Config) -> dict[str, Any]:
    lock_path, manifest_path = _gsm8k_paths(root, config)
    if lock_path.is_file() and manifest_path.is_file():
        try:
            return validate_gsm8k_lock(root, config)
        except InputStageError:
            pass
    if lock_path.is_file():
        rows = _validate_gsm8k_rows(lock_path, config)
        manifest = {
            "schema_version": 1,
            "repository": config.gsm8k_repository,
            "revision": config.gsm8k_revision,
            "config": GSM8K_CONFIG,
            "split": GSM8K_SPLIT,
            "examples": len(rows),
            "lock_relative_path": str(lock_path.relative_to(root)),
            "sha256": sha256_file(lock_path),
        }
        atomic_write_json(manifest_path, manifest)
        return validate_gsm8k_lock(root, config)
    if manifest_path.exists():
        raise InputStageError("refusing to overwrite an incomplete GSM8K staging directory")
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise InputStageError("input staging requires the pinned datasets extra") from error
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    dataset = load_dataset(
        config.gsm8k_repository,
        GSM8K_CONFIG,
        revision=config.gsm8k_revision,
        split=GSM8K_SPLIT,
        cache_dir=str(root / "hf" / "datasets"),
    )
    if len(dataset) != config.gsm8k_expected_examples:
        raise InputStageError(
            "downloaded GSM8K split does not contain the configured example count"
        )
    rows: list[str] = []
    for index, row in enumerate(dataset):
        question = row.get("question")
        answer = row.get("answer")
        if not isinstance(question, str) or not question:
            raise InputStageError(f"downloaded GSM8K row {index} has no question")
        if not isinstance(answer, str) or not answer:
            raise InputStageError(f"downloaded GSM8K row {index} has no answer")
        rows.append(
            json.dumps(
                {"index": index, "question": question, "answer": answer},
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    atomic_write_text(lock_path, "\n".join(rows) + "\n")
    manifest = {
        "schema_version": 1,
        "repository": config.gsm8k_repository,
        "revision": config.gsm8k_revision,
        "config": GSM8K_CONFIG,
        "split": GSM8K_SPLIT,
        "examples": len(rows),
        "lock_relative_path": str(lock_path.relative_to(root)),
        "sha256": sha256_file(lock_path),
    }
    atomic_write_json(manifest_path, manifest)
    return validate_gsm8k_lock(root, config)


def _humaneval_directory(root: Path, config: H100INT4Config) -> Path:
    return root / "datasets" / "humaneval" / config.humaneval_revision


def _humaneval_paths(root: Path, config: H100INT4Config) -> tuple[Path, Path]:
    directory = _humaneval_directory(root, config)
    return directory / HUMANEVAL_LOCK_NAME, directory / HUMANEVAL_MANIFEST_NAME


def _validate_humaneval_rows(lock_path: Path, config: H100INT4Config) -> list[dict[str, Any]]:
    if not lock_path.is_file():
        raise InputStageError(f"HumanEval lock is missing: {lock_path}")
    rows: list[dict[str, Any]] = []
    for expected_index, line in enumerate(lock_path.read_text(encoding="utf-8").splitlines()):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise InputStageError(f"HumanEval lock contains invalid JSON at index {expected_index}") from error
        if not isinstance(row, dict):
            raise InputStageError(f"HumanEval lock row {expected_index} must be an object")
        if row.get("index") != expected_index:
            raise InputStageError("HumanEval lock indices must be contiguous and canonical")
        task_id = row.get("task_id")
        prompt = row.get("prompt")
        canonical_solution = row.get("canonical_solution")
        test = row.get("test")
        entry_point = row.get("entry_point")
        if not isinstance(task_id, str) or not task_id:
            raise InputStageError(f"HumanEval lock row {expected_index} has no task_id")
        if not isinstance(prompt, str) or not prompt:
            raise InputStageError(f"HumanEval lock row {expected_index} has no prompt")
        if not isinstance(canonical_solution, str):
            raise InputStageError(f"HumanEval lock row {expected_index} has no canonical_solution")
        if not isinstance(test, str) or not test:
            raise InputStageError(f"HumanEval lock row {expected_index} has no test")
        if not isinstance(entry_point, str) or not entry_point:
            raise InputStageError(f"HumanEval lock row {expected_index} has no entry_point")
        rows.append(
            {
                "index": expected_index,
                "task_id": task_id,
                "prompt": prompt,
                "canonical_solution": canonical_solution,
                "test": test,
                "entry_point": entry_point,
            }
        )
    if len(rows) != config.humaneval_expected_examples:
        raise InputStageError(
            "HumanEval lock does not contain the configured example count: "
            f"{len(rows)} versus {config.humaneval_expected_examples}"
        )
    return rows


def validate_humaneval_lock(root: Path, config: H100INT4Config) -> dict[str, Any]:
    """Verify the pinned HumanEval JSONL and its companion manifest without network access."""
    root = Path(root).resolve()
    lock_path, manifest_path = _humaneval_paths(root, config)
    manifest = _load_json_mapping(manifest_path, "HumanEval manifest")
    _exact(manifest.get("schema_version"), 1, "HumanEval manifest.schema_version")
    _exact(manifest.get("repository"), config.humaneval_repository, "HumanEval manifest.repository")
    _exact(manifest.get("revision"), config.humaneval_revision, "HumanEval manifest.revision")
    _exact(manifest.get("config"), HUMANEVAL_CONFIG, "HumanEval manifest.config")
    _exact(manifest.get("split"), HUMANEVAL_SPLIT, "HumanEval manifest.split")
    _exact(manifest.get("examples"), config.humaneval_expected_examples, "HumanEval manifest.examples")
    expected_relative = str(lock_path.relative_to(root))
    _exact(manifest.get("lock_relative_path"), expected_relative, "HumanEval manifest.lock_relative_path")
    lock_sha256 = sha256_file(lock_path)
    _exact(manifest.get("sha256"), lock_sha256, "HumanEval manifest.sha256")
    rows = _validate_humaneval_rows(lock_path, config)
    return {
        "repository": config.humaneval_repository,
        "revision": config.humaneval_revision,
        "config": HUMANEVAL_CONFIG,
        "split": HUMANEVAL_SPLIT,
        "examples": len(rows),
        "lock_path": str(lock_path),
        "lock_relative_path": expected_relative,
        "sha256": lock_sha256,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "rows": rows,
    }


def _stage_humaneval_lock(root: Path, config: H100INT4Config) -> dict[str, Any]:
    lock_path, manifest_path = _humaneval_paths(root, config)
    if lock_path.is_file() and manifest_path.is_file():
        try:
            return validate_humaneval_lock(root, config)
        except InputStageError:
            pass
    if lock_path.is_file():
        rows = _validate_humaneval_rows(lock_path, config)
        manifest = {
            "schema_version": 1,
            "repository": config.humaneval_repository,
            "revision": config.humaneval_revision,
            "config": HUMANEVAL_CONFIG,
            "split": HUMANEVAL_SPLIT,
            "examples": len(rows),
            "lock_relative_path": str(lock_path.relative_to(root)),
            "sha256": sha256_file(lock_path),
        }
        atomic_write_json(manifest_path, manifest)
        return validate_humaneval_lock(root, config)
    if manifest_path.exists():
        raise InputStageError("refusing to overwrite an incomplete HumanEval staging directory")
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise InputStageError("input staging requires the pinned datasets extra") from error
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    dataset = load_dataset(
        config.humaneval_repository,
        HUMANEVAL_CONFIG,
        revision=config.humaneval_revision,
        split=HUMANEVAL_SPLIT,
        cache_dir=str(root / "hf" / "datasets"),
    )
    if len(dataset) != config.humaneval_expected_examples:
        raise InputStageError(
            "downloaded HumanEval split does not contain the configured example count"
        )
    rows: list[str] = []
    for index, row in enumerate(dataset):
        task_id = row.get("task_id")
        prompt = row.get("prompt")
        canonical_solution = row.get("canonical_solution", "")
        test = row.get("test")
        entry_point = row.get("entry_point")
        if not isinstance(task_id, str) or not task_id:
            raise InputStageError(f"downloaded HumanEval row {index} has no task_id")
        if not isinstance(prompt, str) or not prompt:
            raise InputStageError(f"downloaded HumanEval row {index} has no prompt")
        if not isinstance(test, str) or not test:
            raise InputStageError(f"downloaded HumanEval row {index} has no test")
        if not isinstance(entry_point, str) or not entry_point:
            raise InputStageError(f"downloaded HumanEval row {index} has no entry_point")
        rows.append(
            json.dumps(
                {
                    "index": index,
                    "task_id": task_id,
                    "prompt": prompt,
                    "canonical_solution": canonical_solution,
                    "test": test,
                    "entry_point": entry_point,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    atomic_write_text(lock_path, "\n".join(rows) + "\n")
    manifest = {
        "schema_version": 1,
        "repository": config.humaneval_repository,
        "revision": config.humaneval_revision,
        "config": HUMANEVAL_CONFIG,
        "split": HUMANEVAL_SPLIT,
        "examples": len(rows),
        "lock_relative_path": str(lock_path.relative_to(root)),
        "sha256": sha256_file(lock_path),
    }
    atomic_write_json(manifest_path, manifest)
    return validate_humaneval_lock(root, config)


def _inputs_manifest_payload(
    root: Path,
    config: H100INT4Config,
    gsm8k: Mapping[str, Any],
    humaneval: Mapping[str, Any],
) -> dict[str, Any]:
    v1_config = _validate_model_alignment(config)
    model_manifest = root / "hf" / MODEL_STAGE_MANIFEST
    if not model_manifest.is_file():
        raise InputStageError("model stage did not produce its expected manifest")
    model_payload = _load_json_mapping(model_manifest, "model-stage manifest")
    _exact(
        model_payload.get("model_repository"),
        config.execution_repository,
        "model-stage manifest.repository",
    )
    _exact(
        model_payload.get("model_revision"),
        config.execution_revision,
        "model-stage manifest.revision",
    )
    return {
        "schema_version": 1,
        "experiment": "h100_fp8_int4",
        "config_contract_sha256": config_contract_sha256(config),
        "v1_config_sha256": sha256_file(V1_CONFIG_PATH),
        "model": {
            "repository": config.execution_repository,
            "revision": config.execution_revision,
            "stage_manifest_relative_path": str(model_manifest.relative_to(root)),
            "stage_manifest_sha256": sha256_file(model_manifest),
            "snapshot_relative_path": model_payload.get("snapshot_relative_path"),
            "total_bytes": model_payload.get("total_bytes"),
        },
        "gsm8k": {
            "repository": config.gsm8k_repository,
            "revision": config.gsm8k_revision,
            "config": GSM8K_CONFIG,
            "split": GSM8K_SPLIT,
            "examples": config.gsm8k_expected_examples,
            "lock_relative_path": gsm8k["lock_relative_path"],
            "lock_sha256": gsm8k["sha256"],
            "manifest_relative_path": str(Path(gsm8k["manifest_path"]).relative_to(root)),
            "manifest_sha256": gsm8k["manifest_sha256"],
        },
        "humaneval": {
            "repository": config.humaneval_repository,
            "revision": config.humaneval_revision,
            "config": HUMANEVAL_CONFIG,
            "split": HUMANEVAL_SPLIT,
            "examples": config.humaneval_expected_examples,
            "lock_relative_path": humaneval["lock_relative_path"],
            "lock_sha256": humaneval["sha256"],
            "manifest_relative_path": str(Path(humaneval["manifest_path"]).relative_to(root)),
            "manifest_sha256": humaneval["manifest_sha256"],
        },
        "model_stage_config_repository": v1_config.model_repository,
        "model_stage_config_revision": v1_config.model_revision,
    }


def stage_h100_inputs(config_path: Path, persistent_root: Path) -> Path:
    """Stage the pinned model, GSM8K, and HumanEval inputs on an explicitly chosen volume.

    This function intentionally never calls the RunPod control plane. It is
    safe to invoke only where downloading the inputs is explicitly authorized.
    """
    if os.environ.get("DGKV_INPUT_STAGING_AUTHORIZED") != "1":
        raise InputStageError(
            "input staging can download data and requires DGKV_INPUT_STAGING_AUTHORIZED=1"
        )
    if os.environ.get("DGKV_H100_EXPERIMENT_IMAGE") == "1":
        raise InputStageError("input staging is prohibited in the H100 experiment image")
    try:
        import torch
    except ImportError:  # pragma: no cover - the staging image normally has torch
        torch = None
    if torch is not None and torch.cuda.is_available():
        raise InputStageError("input staging is prohibited on a GPU/H100 runtime")
    config = load_h100_int4_config(Path(config_path))
    root = validate_persistent_root(Path(persistent_root))
    _validate_model_alignment(config)
    stage_model_snapshot(V1_CONFIG_PATH, root)
    gsm8k = _stage_gsm8k_lock(root, config)
    humaneval = _stage_humaneval_lock(root, config)
    destination = root / INPUTS_MANIFEST
    atomic_write_json(destination, _inputs_manifest_payload(root, config, gsm8k, humaneval))
    return destination


INPUT_RESEAL_AUTHORIZED_ENV = "DGKV_INPUT_RESEAL_AUTHORIZED"


def reseal_inputs_manifest(config_path: Path, persistent_root: Path) -> Path:
    """Rebind the already-staged inputs to a changed configuration contract.

    ``inputs_manifest.json`` binds the staged bytes to the exact configuration
    that will consume them, so any edit to the pinned config invalidates it,
    including edits that do not touch the inputs at all — the activation dtype,
    for instance.  Staging is prohibited in the H100 image and on any GPU
    runtime, and the network volume is mounted only there, so re-staging is not
    an option for that case.

    This re-verifies every staged byte offline, exactly as stage 00 does, and
    rewrites the manifest only when the configuration identity is the single
    field that differs.  A different model, dataset, lock, or v1 contract is
    refused: that is a re-stage, not a reseal.
    """
    if os.environ.get(INPUT_RESEAL_AUTHORIZED_ENV) != "1":
        raise InputStageError(
            f"rebinding the inputs manifest requires {INPUT_RESEAL_AUTHORIZED_ENV}=1"
        )
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise InputStageError("HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE must both be 1")
    config = load_h100_int4_config(Path(config_path))
    root = validate_persistent_root(Path(persistent_root))
    v1_config = _validate_model_alignment(config)
    try:
        validate_offline_model_stage(root / "artifacts", v1_config)
    except V1TestBenchmarkError as error:
        raise InputStageError(str(error)) from error
    gsm8k = validate_gsm8k_lock(root, config)
    humaneval = validate_humaneval_lock(root, config)
    destination = root / INPUTS_MANIFEST
    payload = _inputs_manifest_payload(root, config, gsm8k, humaneval)
    if destination.is_file():
        previous = _load_json_mapping(destination, "inputs manifest")
        changed = sorted(
            key
            for key in set(previous) | set(payload)
            if previous.get(key) != payload.get(key)
        )
        if changed != ["config_contract_sha256"]:
            raise InputStageError(
                "resealing may only rebind the configuration contract; "
                f"these fields differ instead: {changed}"
            )
    atomic_write_json(destination, payload)
    return destination


def _runtime_root() -> Path:
    raw = os.environ.get("DGKV_PERSISTENT_ROOT", "")
    if not raw:
        raise InputStageError("DGKV_PERSISTENT_ROOT must identify the mounted network volume")
    return validate_persistent_root(Path(raw))


def _runtime_hf_home(root: Path) -> Path:
    raw = os.environ.get("HF_HOME", "")
    if not raw:
        raise InputStageError("HF_HOME must be set below DGKV_PERSISTENT_ROOT")
    hf_home = _validate_persistent_child(Path(raw), root, "HF_HOME")
    expected = root / "hf"
    if hf_home != expected:
        raise InputStageError("HF_HOME must equal DGKV_PERSISTENT_ROOT/hf for staged H100 inputs")
    if not hf_home.is_dir():
        raise InputStageError("HF_HOME must be an existing staged directory")
    expected_cache = hf_home / "hub"
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        raw_cache = os.environ.get(name)
        if not raw_cache:
            continue
        cache_path = _validate_persistent_child(Path(raw_cache), root, name)
        if cache_path != expected_cache:
            raise InputStageError(f"{name} must equal DGKV_PERSISTENT_ROOT/hf/hub")
    return hf_home


def _validate_inputs_manifest(
    root: Path,
    config: H100INT4Config,
    gsm8k: Mapping[str, Any],
    humaneval: Mapping[str, Any],
) -> dict[str, Any]:
    path = root / INPUTS_MANIFEST
    manifest = _load_json_mapping(path, "inputs manifest")
    _exact(manifest.get("schema_version"), 1, "inputs manifest.schema_version")
    _exact(manifest.get("experiment"), "h100_fp8_int4", "inputs manifest.experiment")
    _exact(
        manifest.get("config_contract_sha256"),
        config_contract_sha256(config),
        "inputs manifest.config_contract_sha256",
    )
    _exact(
        manifest.get("v1_config_sha256"),
        sha256_file(V1_CONFIG_PATH),
        "inputs manifest.v1_config_sha256",
    )
    model = manifest.get("model")
    if not isinstance(model, Mapping):
        raise InputStageError("inputs manifest.model must be an object")
    _exact(model.get("repository"), config.execution_repository, "inputs manifest.model.repository")
    _exact(model.get("revision"), config.execution_revision, "inputs manifest.model.revision")
    model_manifest = root / "hf" / MODEL_STAGE_MANIFEST
    _exact(
        model.get("stage_manifest_relative_path"),
        str(model_manifest.relative_to(root)),
        "inputs manifest.model.stage_manifest_relative_path",
    )
    _exact(
        model.get("stage_manifest_sha256"),
        sha256_file(model_manifest),
        "inputs manifest.model.stage_manifest_sha256",
    )
    gsm_manifest = manifest.get("gsm8k")
    if not isinstance(gsm_manifest, Mapping):
        raise InputStageError("inputs manifest.gsm8k must be an object")
    for field, expected in (
        ("repository", config.gsm8k_repository),
        ("revision", config.gsm8k_revision),
        ("config", GSM8K_CONFIG),
        ("split", GSM8K_SPLIT),
        ("examples", config.gsm8k_expected_examples),
        ("lock_relative_path", gsm8k["lock_relative_path"]),
        ("lock_sha256", gsm8k["sha256"]),
        ("manifest_relative_path", str(Path(gsm8k["manifest_path"]).relative_to(root))),
        ("manifest_sha256", gsm8k["manifest_sha256"]),
    ):
        _exact(gsm_manifest.get(field), expected, f"inputs manifest.gsm8k.{field}")
    he_manifest = manifest.get("humaneval")
    if not isinstance(he_manifest, Mapping):
        raise InputStageError("inputs manifest.humaneval must be an object")
    for field, expected in (
        ("repository", config.humaneval_repository),
        ("revision", config.humaneval_revision),
        ("config", HUMANEVAL_CONFIG),
        ("split", HUMANEVAL_SPLIT),
        ("examples", config.humaneval_expected_examples),
        ("lock_relative_path", humaneval["lock_relative_path"]),
        ("lock_sha256", humaneval["sha256"]),
        ("manifest_relative_path", str(Path(humaneval["manifest_path"]).relative_to(root))),
        ("manifest_sha256", humaneval["manifest_sha256"]),
    ):
        _exact(he_manifest.get(field), expected, f"inputs manifest.humaneval.{field}")
    return {"path": str(path), "sha256": sha256_file(path), "payload": manifest}


def model_stage_fingerprint(root: Path, v1_config: Any) -> dict[str, Any]:
    """Return size and modification time of every staged model file.

    The full SHA-256 of the ~27 GB model runs once in stage 00 and again in
    the aggregate seal.  Every stage in between compares this stat-only
    fingerprint, which catches any rewrite of the staged files without paying
    one or two complete re-hashes per stage.
    """
    hf_home = root / "hf"
    manifest_path = hf_home / MODEL_STAGE_MANIFEST
    manifest = _load_json_mapping(manifest_path, "model-stage manifest")
    snapshot = hf_home / _snapshot_relative_path(v1_config)
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise InputStageError("model-stage manifest.files must be a non-empty list")
    stats: list[dict[str, Any]] = []
    for entry in files:
        if not isinstance(entry, Mapping):
            raise InputStageError("model-stage manifest contains a non-object file entry")
        relative = Path(str(entry.get("path", "")))
        if not _is_safe_hf_snapshot_file(snapshot, relative):
            raise InputStageError("offline model-stage file is missing or escapes its snapshot")
        status = (snapshot / relative).stat()
        if status.st_size != int(entry.get("size_bytes", -1)):
            raise InputStageError(f"offline model-stage size mismatch: {relative}")
        stats.append(
            {
                # Named for the `_relative_path` convention the orchestrator's
                # result-reference walker relies on: a bare ``path`` key means
                # a file on the persistent volume that must exist, and these
                # are names inside the model snapshot, not artifact references.
                "file_relative_path": str(relative),
                "size_bytes": int(status.st_size),
                "mtime_ns": int(status.st_mtime_ns),
            }
        )
    return {
        "stage_manifest_sha256": sha256_file(manifest_path),
        "files": sorted(stats, key=lambda item: item["file_relative_path"]),
    }


def _fingerprinted_model_stage(
    root: Path,
    v1_config: Any,
    expected_fingerprint: Mapping[str, Any],
) -> dict[str, Any]:
    fingerprint = model_stage_fingerprint(root, v1_config)
    if fingerprint != dict(expected_fingerprint):
        raise InputStageError(
            "staged model files changed since stage 00 hashed them (size, mtime, or manifest)"
        )
    hf_home = root / "hf"
    free_bytes = shutil.disk_usage(root).free
    if free_bytes < MIN_VOLUME_FREE_BYTES:
        raise InputStageError("persistent volume has less than 25 GiB free after model staging")
    manifest_path = hf_home / MODEL_STAGE_MANIFEST
    return {
        "persistent_root": str(root),
        "hf_home": str(hf_home),
        "stage_manifest": str(manifest_path),
        "stage_manifest_sha256": fingerprint["stage_manifest_sha256"],
        "snapshot": str(hf_home / _snapshot_relative_path(v1_config)),
        "model_bytes": sum(int(item["size_bytes"]) for item in fingerprint["files"]),
        "free_bytes": free_bytes,
        "content_verified": False,
        "fingerprint": fingerprint,
    }


def offline_model_stage_summary(config: H100INT4Config) -> dict[str, Any]:
    """Describe the staged model for engine provenance without hashing it.

    Callers run after ``_validate_data_stage_snapshot`` proved the model files
    still match stage 00, so this only re-reads the manifest and file sizes.
    """
    root = _runtime_root()
    _runtime_hf_home(root)
    v1_config = _validate_model_alignment(config)
    fingerprint = model_stage_fingerprint(root, v1_config)
    return _fingerprinted_model_stage(root, v1_config, fingerprint)


def validate_offline_h100_inputs(
    config: H100INT4Config,
    output_root: Path,
    *,
    model_fingerprint: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate every H100 input while network access is explicitly disabled.

    Without ``model_fingerprint`` the model is fully hashed and a fingerprint
    is returned for later stages; with one, the model is checked by stat only.
    Locks and manifests are always fully hashed; they are small.
    """
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise InputStageError("HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE must both be 1")
    root = _runtime_root()
    _runtime_hf_home(root)
    v1_config = _validate_model_alignment(config)
    if model_fingerprint is None:
        try:
            model = validate_offline_model_stage(Path(output_root), v1_config)
        except V1TestBenchmarkError as error:
            raise InputStageError(str(error)) from error
        model = {
            **model,
            "content_verified": True,
            "fingerprint": model_stage_fingerprint(root, v1_config),
        }
    else:
        model = _fingerprinted_model_stage(root, v1_config, model_fingerprint)
    gsm8k = validate_gsm8k_lock(root, config)
    humaneval = validate_humaneval_lock(root, config)
    inputs = _validate_inputs_manifest(root, config, gsm8k, humaneval)
    return {
        "persistent_root": str(root),
        "inputs_manifest": inputs["path"],
        "inputs_manifest_sha256": inputs["sha256"],
        "model": model,
        "gsm8k": {
            key: value
            for key, value in gsm8k.items()
            if key not in {"rows", "lock_path", "manifest_path"}
        },
        "humaneval": {
            key: value
            for key, value in humaneval.items()
            if key not in {"rows", "lock_path", "manifest_path"}
        },
    }


def load_offline_gsm8k_rows(config: H100INT4Config) -> tuple[list[dict[str, str | int]], dict[str, Any]]:
    """Load a checksum-verified GSM8K lock for the resumable quality stage."""
    root = _runtime_root()
    gsm8k = validate_gsm8k_lock(root, config)
    return list(gsm8k["rows"]), gsm8k


def load_offline_humaneval_rows(config: H100INT4Config) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load a checksum-verified HumanEval lock for the resumable quality stage."""
    root = _runtime_root()
    humaneval = validate_humaneval_lock(root, config)
    return list(humaneval["rows"]), humaneval


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--persistent-root", required=True)
    parser.add_argument(
        "--reseal",
        action="store_true",
        help=(
            "rebind already-staged inputs to a changed configuration contract "
            "without downloading anything; needs "
            f"{INPUT_RESEAL_AUTHORIZED_ENV}=1"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.reseal:
        print(reseal_inputs_manifest(Path(args.config), Path(args.persistent_root)))
        return
    print(stage_h100_inputs(Path(args.config), Path(args.persistent_root)))


if __name__ == "__main__":
    main()
