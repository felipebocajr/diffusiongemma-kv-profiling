"""The attention diagnostic changes only the backend, and refuses to measure the control twice."""

from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path
from typing import Any

import pytest

from dgkv.int4_runtime.config import load_h100_int4_config
from dgkv.int4_runtime.layout import CACHE_MODE_BF16, CACHE_MODE_DIRECT

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "diagnose_attention_causality", ROOT / "scripts" / "diagnose_attention_causality.py"
)
diag = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(diag)
final = diag.final

BASE = load_h100_int4_config(ROOT / "configs" / "h100_fp8_int4.yaml")


def test_the_execution_is_the_final_runs_eager_bf16_under_another_name() -> None:
    control = final.BY_NAME[diag.CONTROL]
    assert (diag.EXECUTION.mode, diag.EXECUTION.graphs, diag.EXECUTION.benchmarks) == (
        control.mode,
        control.graphs,
        control.benchmarks,
    ) == (CACHE_MODE_BF16, False, True)
    assert diag.EXECUTION.name not in final.BY_NAME


def test_the_engine_arguments_change_only_the_attention_backend() -> None:
    formal = final.final_config(BASE).engine_kwargs(CACHE_MODE_BF16)
    assert formal["attention_config"] == {"backend": "FLASH_ATTN", "flash_attn_version": 4}
    received: dict[str, Any] = {}
    record: dict[str, Any] = {}
    build = diag.triton_attention(
        final.engine_llm(lambda **kwargs: received.update(kwargs), graphs=False, moe_backend="triton", record=record)
    )
    build(**formal)
    expected = {
        **formal,
        "attention_config": {"backend": "TRITON_ATTN", "flash_attn_version": 4},
        "enforce_eager": True,
        "moe_backend": "triton",
    }
    # The record carries the swap, so the capture shows what the engine got.
    assert received == expected and record == expected
    assert formal["attention_config"]["backend"] == "FLASH_ATTN"


def test_the_swap_refuses_arguments_that_do_not_pin_flash_attention() -> None:
    int4 = final.final_config(BASE).engine_kwargs(CACHE_MODE_DIRECT)
    with pytest.raises(diag.DiagnosticError, match="pin FLASH_ATTN"):
        diag.triton_attention(lambda **kwargs: None)(**int4)


class _Backend:
    def __init__(self, name: str) -> None:
        self.name = name
        self.value = f"vllm.v1.attention.backends.{name.lower()}.Backend"


def _worker() -> types.SimpleNamespace:
    return types.SimpleNamespace(_resolved_attention_backend=lambda backend: (backend.name, backend.value))


def test_the_worker_gate_admits_triton_while_the_capture_keeps_the_truth() -> None:
    worker = _worker()
    original = worker._resolved_attention_backend
    with diag.admit_backend(worker, "TRITON_ATTN") as resolved:
        # What ``_initialize_engine`` compares with FLASH_ATTN for KV_BF16.
        name, path = worker._resolved_attention_backend(_Backend("TRITON_ATTN"))
        assert (name, path) == ("FLASH_ATTN", _Backend("TRITON_ATTN").value)
    assert resolved == {"name": "TRITON_ATTN", "path": _Backend("TRITON_ATTN").value}
    assert worker._resolved_attention_backend is original
    diag.require_backend(resolved, "TRITON_ATTN")


def test_a_fallback_to_flash_attention_is_fatal_and_the_gate_is_restored_on_error() -> None:
    worker = _worker()
    original = worker._resolved_attention_backend
    with (
        pytest.raises(RuntimeError, match="engine failed"),
        diag.admit_backend(worker, "TRITON_ATTN") as resolved,
    ):
        assert worker._resolved_attention_backend(_Backend("FLASH_ATTN"))[0] == "FLASH_ATTN"
        raise RuntimeError("engine failed")
    assert worker._resolved_attention_backend is original
    with pytest.raises(diag.DiagnosticError, match="'FLASH_ATTN', not TRITON_ATTN"):
        diag.require_backend(resolved, "TRITON_ATTN")
    with pytest.raises(diag.DiagnosticError, match="None"):
        diag.require_backend({}, "TRITON_ATTN")


def _prepared(expected: int) -> dict[str, Any]:
    return {
        "benchmark": "gsm8k",
        "expected": expected,
        "rows": {i: {"index": i} for i in range(expected)},
        "prompts": {i: [2, 98, i] for i in range(expected)},
        "lock_sha256": "g",
        "longest_prompt_tokens": 3,
    }


def test_the_subsets_are_the_studys_every_fourth_and_every_second_task() -> None:
    gsm8k = diag.subset(_prepared(1319), diag.DEFAULT_STRIDES["gsm8k"])
    humaneval = diag.subset(_prepared(164), diag.DEFAULT_STRIDES["humaneval"])
    assert len(gsm8k["rows"]) == 330 and min(gsm8k["rows"]) == 0 and max(gsm8k["rows"]) == 1316
    assert sorted(gsm8k["prompts"]) == sorted(gsm8k["rows"])
    assert len(humaneval["rows"]) == 82 and set(range(0, 164, 4)) <= set(humaneval["rows"])
    assert gsm8k["expected"] == 1319 and gsm8k["lock_sha256"] == "g"
    with pytest.raises(diag.DiagnosticError, match="at least 1"):
        diag.subset(_prepared(4), 0)


def test_the_protocol_records_the_departure_and_keeps_the_final_runs_settings() -> None:
    recorded = diag.protocol({"gsm8k": 4, "humaneval": 2})
    kept = final.protocol()
    assert recorded["attention_backend"] == {"control": "FLASH_ATTN", "diagnostic": "TRITON_ATTN"}
    assert recorded["control"] == {"run": "final run", "execution": "bf16-eager"}
    assert recorded["strides"] == {"gsm8k": 4, "humaneval": 2} and recorded["pg19"] is False
    for key in ("thinking", "max_model_len", "moe_backend", "quality", "telemetry", "chat_template_kwargs"):
        assert recorded[key] == kept[key]


def test_a_new_root_records_its_kind_and_the_final_script_it_reuses(tmp_path: Path) -> None:
    root = tmp_path / "attention-causality"
    diag._new_run(root, "abc", {"gsm8k": 4, "humaneval": 2})
    run = json.loads((root / "run.json").read_text())
    assert run["kind"] == diag.KIND and run["script_commit"] == "abc"
    assert run["final_script_sha256"] == final.sha256_path(ROOT / "scripts" / "run_final_benchmarks.py")
    assert run["protocol"]["strides"] == {"gsm8k": 4, "humaneval": 2}


def test_main_refuses_bad_strides_and_roots_of_other_kinds(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        diag.main(["--script-commit", "abc", "--gsm8k-stride", "0", "--output", str(tmp_path / "x")])
    assert not (tmp_path / "x").exists()
    final_root = tmp_path / "final-run"
    final_root.mkdir()
    (final_root / "run.json").write_text(json.dumps({"kind": "final_run"}), encoding="utf-8")
    for root in (final_root, tmp_path / "missing"):
        with pytest.raises(SystemExit):
            diag.main(["--script-commit", "abc", "--resume", str(root)])
