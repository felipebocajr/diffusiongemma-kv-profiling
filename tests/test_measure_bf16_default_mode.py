"""The default-mode measurement changes nothing but the eager policy."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from dgkv.int4_runtime.config import load_h100_int4_config

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "measure_bf16_default_mode", ROOT / "scripts" / "measure_bf16_default_mode.py"
)
measure = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(measure)


def test_subsets_are_every_fourth_example() -> None:
    gsm8k = measure.subset_indices(1319)
    humaneval = measure.subset_indices(164)
    assert gsm8k == list(range(0, 1319, 4)) and len(gsm8k) == 330
    assert humaneval == list(range(0, 164, 4)) and len(humaneval) == 41


def test_the_wrapper_lifts_only_the_eager_policy() -> None:
    config = load_h100_int4_config(ROOT / "configs" / "h100_fp8_int4.yaml")
    formal = config.engine_kwargs("KV_BF16")
    received = {}
    measure.default_mode_llm(lambda **kwargs: received.update(kwargs))(**formal)
    assert received == {**formal, "enforce_eager": False}


def test_the_wrapper_refuses_arguments_that_are_not_the_formal_ones() -> None:
    with pytest.raises(RuntimeError, match="formal engine arguments"):
        measure.default_mode_llm(lambda **kwargs: None)(model="m")


@pytest.mark.parametrize("mode", ["INT4_CANVAS256", "INT4_DEQUANT_BF16_VALIDATE"])
def test_int4_modes_are_refused(mode: str) -> None:
    with pytest.raises(SystemExit):
        measure.main(["--script-commit", "abc", "--mode", mode, "--output", "/nonexistent"])


def test_a_forced_moe_backend_is_the_only_other_change() -> None:
    config = load_h100_int4_config(ROOT / "configs" / "h100_fp8_int4.yaml")
    formal = config.engine_kwargs("KV_BF16")
    received = {}
    measure.default_mode_llm(lambda **kwargs: received.update(kwargs), "triton")(**formal)
    assert received == {**formal, "enforce_eager": False, "moe_backend": "triton"}


def test_unknown_executions_are_refused() -> None:
    with pytest.raises(SystemExit):
        measure.main(["--script-commit", "abc", "--executions", "default,bogus", "--output", "/nonexistent"])
