"""Shared pytest configuration and fixtures.

``--strict-markers`` is enabled in ``pyproject.toml``, so every custom marker
must be registered here before it can be used.

``staged_volume`` builds the layout the H100 image expects on its network
volume — a pinned model snapshot plus both dataset locks — so tests can drive
the real offline input validation without a pod.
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


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "patched_vllm: requires a patched vLLM checkout via DGKV_PATCHED_VLLM_ROOT",
    )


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
def staged_volume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A network volume staged exactly as the H100 image expects to find it."""
    root = tmp_path / "dgkv-data"
    root.mkdir()
    config = load_h100_int4_config(CONFIG_PATH)
    _stage_model(root)
    _stage_datasets(root, config)
    monkeypatch.setattr("dgkv.int4_runtime.input_stage._mount_record", lambda _: (root, "ext4"))
    # `input_stage` imports the constant by value, so both references must
    # move or the stat-only path still demands 25 GiB free under /tmp.
    monkeypatch.setattr("dgkv.v1_test_benchmark.MIN_VOLUME_FREE_BYTES", 1)
    monkeypatch.setattr("dgkv.int4_runtime.input_stage.MIN_VOLUME_FREE_BYTES", 1)
    monkeypatch.setenv("DGKV_PERSISTENT_ROOT", str(root))
    monkeypatch.setenv("HF_HOME", str(root / "hf"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    return root
