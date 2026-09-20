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

from dgkv.capture_io import atomic_write_json, atomic_write_text, sha256_file
from dgkv.int4_runtime.config import load_h100_int4_config
from dgkv.int4_runtime.input_stage import (
    GSM8K_CONFIG,
    GSM8K_SPLIT,
    HUMANEVAL_CONFIG,
    HUMANEVAL_SPLIT,
    INPUTS_MANIFEST,
    InputStageError,
    config_contract_sha256,
    reseal_inputs_manifest,
    validate_gsm8k_lock,
    validate_humaneval_lock,
)
from dgkv.v1_test_benchmark import (
    MODEL_STAGE_MANIFEST,
    build_model_stage_manifest,
    load_v1_test_config,
)

ROOT = Path(__file__).parents[1]
CONFIG_PATH = ROOT / "configs" / "h100_fp8_int4.yaml"
V1_CONFIG_PATH = ROOT / "configs" / "h100_fp8_v1_test.yaml"


def _stage_model(root: Path) -> None:
    v1_config = load_v1_test_config(V1_CONFIG_PATH)
    hf_home = root / "hf"
    repository = v1_config.model_repository.replace("/", "--")
    snapshot = hf_home / "hub" / f"models--{repository}" / "snapshots" / v1_config.model_revision
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"pinned-fp8-weights")
    (root / "artifacts").mkdir(exist_ok=True)
    atomic_write_json(
        hf_home / MODEL_STAGE_MANIFEST, build_model_stage_manifest(hf_home, v1_config, snapshot)
    )


def _stage_datasets(root: Path, config: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    gsm8k_lock = root / "datasets" / "gsm8k" / config.gsm8k_revision / "test.jsonl"
    atomic_write_text(
        gsm8k_lock,
        "\n".join(
            json.dumps({"index": index, "question": f"q{index}", "answer": f"#### {index}"})
            for index in range(config.gsm8k_expected_examples)
        )
        + "\n",
    )
    atomic_write_json(
        gsm8k_lock.parent / "manifest.json",
        {
            "schema_version": 1,
            "repository": config.gsm8k_repository,
            "revision": config.gsm8k_revision,
            "config": GSM8K_CONFIG,
            "split": GSM8K_SPLIT,
            "examples": config.gsm8k_expected_examples,
            "lock_relative_path": str(gsm8k_lock.relative_to(root)),
            "sha256": sha256_file(gsm8k_lock),
        },
    )
    humaneval_lock = root / "datasets" / "humaneval" / config.humaneval_revision / "test.jsonl"
    atomic_write_text(
        humaneval_lock,
        "\n".join(
            json.dumps(
                {
                    "index": index,
                    "task_id": f"HumanEval/{index}",
                    "prompt": f"def f_{index}():\n",
                    "canonical_solution": "    return 42\n",
                    "test": f"assert f_{index}() == 42",
                    "entry_point": f"f_{index}",
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            for index in range(config.humaneval_expected_examples)
        )
        + "\n",
    )
    atomic_write_json(
        humaneval_lock.parent / "manifest.json",
        {
            "schema_version": 1,
            "repository": config.humaneval_repository,
            "revision": config.humaneval_revision,
            "config": HUMANEVAL_CONFIG,
            "split": HUMANEVAL_SPLIT,
            "examples": config.humaneval_expected_examples,
            "lock_relative_path": str(humaneval_lock.relative_to(root)),
            "sha256": sha256_file(humaneval_lock),
        },
    )
    return validate_gsm8k_lock(root, config), validate_humaneval_lock(root, config)


@pytest.fixture
def staged_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fully staged volume whose manifest binds a superseded config contract."""
    root = tmp_path / "dgkv-data"
    root.mkdir()
    config = load_h100_int4_config(CONFIG_PATH)
    _stage_model(root)
    gsm8k, humaneval = _stage_datasets(root, config)
    monkeypatch.setattr("dgkv.int4_runtime.input_stage._mount_record", lambda _: (root, "ext4"))
    monkeypatch.setattr("dgkv.v1_test_benchmark.MIN_VOLUME_FREE_BYTES", 1)
    monkeypatch.setenv("DGKV_PERSISTENT_ROOT", str(root))
    monkeypatch.setenv("HF_HOME", str(root / "hf"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("DGKV_INPUT_RESEAL_AUTHORIZED", "1")

    from dgkv.int4_runtime.input_stage import _inputs_manifest_payload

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
