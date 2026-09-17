"""Offline tests for the explicit H100 input-staging boundary."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import dgkv.int4_runtime.input_stage as input_stage
from dgkv.capture_io import atomic_write_text, sha256_file
from dgkv.int4_runtime.config import load_h100_int4_config
from dgkv.int4_runtime.input_stage import (
    GSM8K_CONFIG,
    GSM8K_SPLIT,
    HUMANEVAL_CONFIG,
    HUMANEVAL_SPLIT,
    InputStageError,
    _runtime_hf_home,
    config_contract_sha256,
    validate_gsm8k_lock,
    validate_humaneval_lock,
    validate_persistent_root,
)
from dgkv.v1_test_benchmark import V1TestBenchmarkError
from dgkv.v1_test_model_stage import stage_model_snapshot

ROOT = Path(__file__).parents[1]
CONFIG_PATH = ROOT / "configs" / "h100_fp8_int4.yaml"


def test_staging_rejects_ephemeral_persistent_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "dgkv.int4_runtime.input_stage._mount_record",
        lambda _: (Path("/workspace/dgkv-data"), "overlay"),
    )

    with pytest.raises(InputStageError, match="ephemeral filesystem"):
        validate_persistent_root(tmp_path)


def test_staging_rejects_a_subdirectory_of_the_root_mount_even_when_it_looks_persistent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "dgkv.int4_runtime.input_stage._mount_record", lambda _: (Path("/"), "ext4")
    )

    with pytest.raises(InputStageError, match="dedicated.*mount"):
        validate_persistent_root(tmp_path)


def test_staging_requires_explicit_authorization_before_any_input_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        input_stage,
        "stage_model_snapshot",
        lambda *_: pytest.fail("staging must be authorized before model download"),
    )
    monkeypatch.setattr(
        input_stage,
        "_stage_gsm8k_lock",
        lambda *_: pytest.fail("staging must be authorized before dataset download"),
    )
    monkeypatch.setattr(
        input_stage,
        "_stage_humaneval_lock",
        lambda *_: pytest.fail("staging must be authorized before dataset download"),
    )

    with pytest.raises(InputStageError, match="DGKV_INPUT_STAGING_AUTHORIZED=1"):
        input_stage.stage_h100_inputs(CONFIG_PATH, tmp_path)


def test_direct_model_staging_is_rejected_inside_the_h100_experiment_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lower-level model stager cannot bypass the H100 offline boundary."""
    monkeypatch.setenv("DGKV_H100_EXPERIMENT_IMAGE", "1")
    monkeypatch.setenv("DGKV_INPUT_STAGING_AUTHORIZED", "1")

    with pytest.raises(V1TestBenchmarkError, match="prohibited in the H100 experiment image"):
        stage_model_snapshot(tmp_path / "not-read.yaml", tmp_path)


def test_direct_model_staging_requires_authorization_before_loading_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DGKV_H100_EXPERIMENT_IMAGE", raising=False)
    monkeypatch.delenv("DGKV_INPUT_STAGING_AUTHORIZED", raising=False)

    with pytest.raises(V1TestBenchmarkError, match="DGKV_INPUT_STAGING_AUTHORIZED=1"):
        stage_model_snapshot(tmp_path / "not-read.yaml", tmp_path)


def test_direct_model_staging_rejects_cuda_before_loading_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    monkeypatch.delenv("DGKV_H100_EXPERIMENT_IMAGE", raising=False)
    monkeypatch.setenv("DGKV_INPUT_STAGING_AUTHORIZED", "1")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with pytest.raises(V1TestBenchmarkError, match="prohibited on a GPU/H100 runtime"):
        stage_model_snapshot(tmp_path / "not-read.yaml", tmp_path)


def test_staging_rejects_cuda_hosts_before_any_input_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("DGKV_INPUT_STAGING_AUTHORIZED", "1")
    monkeypatch.setattr(input_stage, "validate_persistent_root", lambda root: Path(root))
    monkeypatch.setattr(
        input_stage,
        "stage_model_snapshot",
        lambda *_: pytest.fail("a CUDA host must be rejected before model staging"),
    )
    monkeypatch.setattr(
        input_stage,
        "_stage_gsm8k_lock",
        lambda *_: pytest.fail("a CUDA host must be rejected before dataset staging"),
    )
    monkeypatch.setattr(
        input_stage,
        "_stage_humaneval_lock",
        lambda *_: pytest.fail("a CUDA host must be rejected before dataset staging"),
    )

    with pytest.raises(InputStageError, match="prohibited on a GPU/H100 runtime"):
        input_stage.stage_h100_inputs(CONFIG_PATH, tmp_path)


def test_runtime_hf_home_rejects_an_ephemeral_nested_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "persistent"
    hf_home = root / "hf"
    hf_home.mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.setattr(
        "dgkv.int4_runtime.input_stage._mount_record",
        lambda path: (
            (hf_home, "tmpfs")
            if Path(path).resolve() == hf_home.resolve()
            else (root, "ext4")
        ),
    )

    with pytest.raises(InputStageError, match="HF_HOME is on an ephemeral filesystem"):
        _runtime_hf_home(root)


def test_resolved_config_hash_changes_with_experiment_contract() -> None:
    config = load_h100_int4_config(CONFIG_PATH)

    assert config_contract_sha256(config) != config_contract_sha256(replace(config, seed=43))


def test_gsm8k_lock_requires_pinned_identity_checksum_and_order(tmp_path: Path) -> None:
    config = load_h100_int4_config(CONFIG_PATH)
    lock = tmp_path / "datasets" / "gsm8k" / config.gsm8k_revision / "test.jsonl"
    rows = [
        json.dumps({"index": index, "question": f"q{index}", "answer": f"#### {index}"})
        for index in range(config.gsm8k_expected_examples)
    ]
    atomic_write_text(lock, "\n".join(rows) + "\n")
    manifest = {
        "schema_version": 1,
        "repository": config.gsm8k_repository,
        "revision": config.gsm8k_revision,
        "config": GSM8K_CONFIG,
        "split": GSM8K_SPLIT,
        "examples": config.gsm8k_expected_examples,
        "lock_relative_path": str(lock.relative_to(tmp_path)),
        "sha256": sha256_file(lock),
    }
    (lock.parent / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    verified = validate_gsm8k_lock(tmp_path, config)

    assert verified["examples"] == 1319
    assert verified["sha256"] == manifest["sha256"]


def test_humaneval_lock_requires_pinned_identity_checksum_and_order(tmp_path: Path) -> None:
    config = load_h100_int4_config(CONFIG_PATH)
    lock = tmp_path / "datasets" / "humaneval" / config.humaneval_revision / "test.jsonl"
    rows = [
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
    ]
    atomic_write_text(lock, "\n".join(rows) + "\n")
    manifest = {
        "schema_version": 1,
        "repository": config.humaneval_repository,
        "revision": config.humaneval_revision,
        "config": HUMANEVAL_CONFIG,
        "split": HUMANEVAL_SPLIT,
        "examples": config.humaneval_expected_examples,
        "lock_relative_path": str(lock.relative_to(tmp_path)),
        "sha256": sha256_file(lock),
    }
    (lock.parent / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    verified = validate_humaneval_lock(tmp_path, config)

    assert verified["examples"] == 164
    assert verified["sha256"] == manifest["sha256"]
