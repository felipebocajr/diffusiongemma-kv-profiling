"""Offline tests for rebinding a staged inputs manifest to a changed config.

``inputs_manifest.json`` binds the staged bytes to the configuration that will
consume them, so editing the pinned config invalidates it even when the config
change cannot touch the inputs — the activation dtype, for instance.  Staging
is prohibited in the H100 image and on any GPU runtime, and the network volume
is mounted only there, so re-staging is not available for that case.

``reseal_inputs_manifest`` re-verifies every staged byte offline and rewrites
the manifest only when the configuration identity is the single field that
differs.  Anything else is a re-stage, and must be refused.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dgkv.capture_io import atomic_write_json, sha256_file
from dgkv.int4_runtime.config import load_h100_int4_config
from dgkv.int4_runtime.input_stage import (
    INPUTS_MANIFEST,
    InputStageError,
    config_contract_sha256,
    reseal_inputs_manifest,
    validate_gsm8k_lock,
    validate_humaneval_lock,
)

ROOT = Path(__file__).parents[1]
CONFIG_PATH = ROOT / "configs" / "h100_fp8_int4.yaml"


@pytest.fixture
def staged_root(staged_volume: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A staged volume whose manifest binds a superseded config contract."""
    root = staged_volume
    config = load_h100_int4_config(CONFIG_PATH)
    monkeypatch.setenv("DGKV_INPUT_RESEAL_AUTHORIZED", "1")

    from dgkv.int4_runtime.input_stage import _inputs_manifest_payload

    gsm8k = validate_gsm8k_lock(root, config)
    humaneval = validate_humaneval_lock(root, config)
    payload = _inputs_manifest_payload(root, config, gsm8k, humaneval)
    payload["config_contract_sha256"] = "0" * 64
    atomic_write_json(root / INPUTS_MANIFEST, payload)
    return root


def _manifest(root: Path) -> dict[str, Any]:
    return json.loads((root / INPUTS_MANIFEST).read_text(encoding="utf-8"))


def test_reseal_rebinds_only_the_configuration_contract(staged_root: Path) -> None:
    before = _manifest(staged_root)

    reseal_inputs_manifest(CONFIG_PATH, staged_root)

    after = _manifest(staged_root)
    expected = config_contract_sha256(load_h100_int4_config(CONFIG_PATH))
    assert after["config_contract_sha256"] == expected
    assert before["config_contract_sha256"] != expected
    assert {key: value for key, value in after.items() if key != "config_contract_sha256"} == {
        key: value for key, value in before.items() if key != "config_contract_sha256"
    }


def test_reseal_requires_explicit_authorization(
    staged_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DGKV_INPUT_RESEAL_AUTHORIZED")

    with pytest.raises(InputStageError, match="DGKV_INPUT_RESEAL_AUTHORIZED"):
        reseal_inputs_manifest(CONFIG_PATH, staged_root)


def test_reseal_requires_the_offline_environment(
    staged_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")

    with pytest.raises(InputStageError, match="OFFLINE"):
        reseal_inputs_manifest(CONFIG_PATH, staged_root)


def test_reseal_refuses_when_a_staged_input_changed(staged_root: Path) -> None:
    """A dataset edit is a re-stage, not a reseal, and must not be papered over."""
    lock = next((staged_root / "datasets" / "gsm8k").rglob("test.jsonl"))
    manifest_path = lock.parent / "manifest.json"
    lock.write_text(lock.read_text(encoding="utf-8").replace("q0", "q?"), encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sha256"] = sha256_file(lock)
    atomic_write_json(manifest_path, manifest)

    with pytest.raises(InputStageError, match="may only rebind the configuration contract"):
        reseal_inputs_manifest(CONFIG_PATH, staged_root)


def test_reseal_refuses_a_corrupted_model_snapshot(staged_root: Path) -> None:
    weights = next((staged_root / "hf").rglob("model.safetensors"))
    # Same length as the staged bytes, so this reaches the checksum rather
    # than stopping at the cheaper size check.
    weights.write_bytes(b"tampered-fp8-weigh")

    with pytest.raises(InputStageError, match="checksum mismatch"):
        reseal_inputs_manifest(CONFIG_PATH, staged_root)
