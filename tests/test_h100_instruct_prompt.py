from __future__ import annotations

import hashlib
import json
from pathlib import Path

from dgkv.int4_runtime.config import load_h100_int4_config
from dgkv.int4_runtime.experiment_worker import _load_locked_prompt
from dgkv.v1_test_benchmark import load_prompt_lock, load_v1_test_config

ROOT = Path(__file__).parents[1]
INSTRUCT_PROMPT = ROOT / "prompts" / "pg19_instruct_4096_redhat_fp8.json"
RAW_PG19_PROMPT = ROOT / "prompts" / "pg19_test_4096_redhat_fp8.json"
H100_INT4_CONFIG = ROOT / "configs" / "h100_fp8_int4.yaml"
V1_TEST_CONFIG = ROOT / "configs" / "h100_fp8_v1_test.yaml"

EXPECTED_SHA256 = "3e9de31cdc4c58792f6a4ea3fd687e80a3afb4c19675e31dd7fbc041303a73b7"


def test_instruct_prompt_lock_structure_and_length() -> None:
    assert INSTRUCT_PROMPT.is_file(), f"Missing {INSTRUCT_PROMPT}"
    payload = json.loads(INSTRUCT_PROMPT.read_text(encoding="utf-8"))

    assert payload["schema_version"] == 1
    assert payload["input_tokens"] == 4096
    token_ids = payload["token_ids"]
    assert len(token_ids) == 4096

    # Verify SHA-256 integrity
    serialized = ",".join(str(item) for item in token_ids).encode("ascii")
    computed_sha256 = hashlib.sha256(serialized).hexdigest()
    assert computed_sha256 == EXPECTED_SHA256
    assert payload["token_ids_sha256"] == EXPECTED_SHA256


def test_instruct_prompt_contains_turn_delimiters() -> None:
    payload = json.loads(INSTRUCT_PROMPT.read_text(encoding="utf-8"))
    token_ids = payload["token_ids"]

    # Must start with <bos> (2), <|turn> (105), 'user' (2364)
    assert token_ids[0] == 2
    assert token_ids[1] == 105
    assert token_ids[2] == 2364

    # Must end with <turn|>\n<|turn>model\n -> [106, 107, 105, 4368, 107]
    assert token_ids[-5:] == [106, 107, 105, 4368, 107]


def test_instruct_prompt_loads_via_v1_benchmark_loader() -> None:
    v1_config = load_v1_test_config(V1_TEST_CONFIG)
    payload = load_prompt_lock(INSTRUCT_PROMPT, v1_config)

    assert payload["input_tokens"] == 4096
    assert len(payload["token_ids"]) == 4096
    assert payload["token_ids_sha256"] == EXPECTED_SHA256


def test_instruct_prompt_loads_via_int4_experiment_worker() -> None:
    int4_config = load_h100_int4_config(H100_INT4_CONFIG)
    token_ids, v1_config = _load_locked_prompt(int4_config)

    assert len(token_ids) == 4096
    serialized = ",".join(str(item) for item in token_ids).encode("ascii")
    assert hashlib.sha256(serialized).hexdigest() == EXPECTED_SHA256


def test_baseline_raw_pg19_prompt_is_preserved_intact() -> None:
    assert RAW_PG19_PROMPT.is_file()
    payload = json.loads(RAW_PG19_PROMPT.read_text(encoding="utf-8"))
    assert payload["token_ids_sha256"] == (
        "792c5483ffd3ff1518cc582ae75cfe6f2e9aba1acac223fbfa0fe9d0afe9d8b1"
    )
