"""The FA4 causal gate covers both caches' calls and fails a kernel that ignores the flag.

The FA4 calls run only on the H100.  Everything the gate decides with runs
here: the case matrix, the argument rule, the oracle, the verdict, the paged
layout, and the image check.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dgkv.int4_runtime import causal_gate as gate
from dgkv.int4_runtime.config import load_h100_int4_config
from dgkv.int4_runtime.layout import (
    SLIDING_WINDOW,
    current_attention_mask,
    diffusion_gemma_layer_geometry,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_h100_int4_config(ROOT / "configs" / "h100_fp8_int4.yaml")


def test_the_mask_rule_puts_the_flag_where_fa4_reads_it() -> None:
    # A global layer needs FA4's causal mode, whose mask reads the flag; the
    # windowless non-causal mode never does.
    assert current_attention_mask(None) == (True, [-1, -1])
    # A sliding layer keeps the symmetric window denoise steps need.
    assert current_attention_mask(SLIDING_WINDOW) == (False, [SLIDING_WINDOW - 1, SLIDING_WINDOW - 1])


def test_the_cases_cover_both_layer_kinds_both_flags_and_both_callers() -> None:
    cases = gate.causal_gate_cases()
    assert len(cases) == 28 and len(set(cases)) == 28
    kinds = {diffusion_gemma_layer_geometry(case.layer_index).sliding_window for case in cases}
    assert kinds == {None, SLIDING_WINDOW}
    assert {case.causal for case in cases} == {True, False}
    current = [case for case in cases if case.form == "current"]
    assert {(case.prefix_tokens, case.num_splits) for case in current} == {(0, gate.EAGER_NUM_SPLITS)}
    paged = [case for case in cases if case.form == "paged"]
    assert {case.prefix_tokens for case in paged} == set(gate.PAGED_PREFIXES)
    assert {case.num_splits for case in paged} == {gate.EAGER_NUM_SPLITS, gate.GRAPH_NUM_SPLITS}
    # The longest paged case spans many KV tiles and outruns the sliding window.
    assert max(case.key_tokens for case in paged) > SLIDING_WINDOW
    assert CONFIG.block_size == gate.PAGE_SIZE


def _case(layer: int, causal: bool, form: str = "current", prefix: int = 0) -> gate.CausalCase:
    return gate.CausalCase(layer, form, prefix, causal, gate.EAGER_NUM_SPLITS)


def test_the_oracle_hides_later_keys_only_from_a_causal_pass() -> None:
    case = _case(14, True)
    inputs = gate.case_inputs(case, np.random.default_rng(0))
    causal, _ = gate.oracle(case, inputs, causal=True)
    bidirectional, _ = gate.oracle(case, inputs, causal=False)
    changed = {name: values.copy() for name, values in inputs.items()}
    changed["key"][200:] += 3.0
    changed["value"][200:] -= 5.0
    causal_after, _ = gate.oracle(case, changed, causal=True)
    bidirectional_after, _ = gate.oracle(case, changed, causal=False)
    # Rows before 200 cannot see keys 200 onward when causal, and can when not.
    np.testing.assert_array_equal(causal_after[:200], causal[:200])
    assert not np.allclose(bidirectional_after[:200], bidirectional[:200])


@pytest.mark.parametrize("layer", [14, 29])
def test_a_kernel_that_ignores_the_flag_fails_and_one_that_honors_it_passes(layer: int) -> None:
    case = _case(layer, True)
    inputs = gate.case_inputs(case, np.random.default_rng(1))
    expected, _ = gate.oracle(case, inputs, causal=True)
    flipped, _ = gate.oracle(case, inputs, causal=False)
    honored = gate.judge(
        expected + 1e-3, expected, flipped, rtol=CONFIG.direct_attention_rtol, atol=CONFIG.direct_attention_atol
    )
    assert honored["passed"] and honored["violations"] == 0 and honored["flipped_flag_violations"] > 0
    # The pinned image: bidirectional attention whatever the flag says.
    ignored = gate.judge(
        flipped, expected, flipped, rtol=CONFIG.direct_attention_rtol, atol=CONFIG.direct_attention_atol
    )
    assert not ignored["passed"] and ignored["violations"] > 0


def test_a_case_the_flag_cannot_change_proves_nothing() -> None:
    values = np.ones((4, 2, 8), dtype=np.float32)
    verdict = gate.judge(values, values, values, rtol=0.02, atol=0.02)
    assert verdict["violations"] == 0 and verdict["flipped_flag_violations"] == 0
    assert not verdict["passed"]


def test_a_nonfinite_output_fails() -> None:
    expected = np.zeros((2, 1, 4), dtype=np.float32)
    flipped = np.ones_like(expected)
    actual = expected.copy()
    actual[0, 0, 0] = np.nan
    assert not gate.judge(actual, expected, flipped, rtol=0.02, atol=0.02)["passed"]


def test_the_paged_layout_scatters_pages_like_a_real_cache() -> None:
    table, physical = gate.paged_block_table(2000 + gate.CANVAS_TOKENS, np.random.default_rng(2))
    pages = -(-2256 // gate.PAGE_SIZE)
    assert table.shape == (1, pages) and table.dtype == np.int32 and physical == pages + 3
    assert len(set(table[0].tolist())) == pages and table.max() < physical
    assert table[0].tolist() != sorted(table[0].tolist())


def _package(tmp_path: Path, skip: str | None = None) -> Path:
    for fix, relative, fragment in gate.IMAGE_FIXES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = path.read_text() if path.is_file() else ""
        path.write_text(existing + ("" if fix == skip else fragment + "\n"))
    return tmp_path


def test_the_image_check_names_each_missing_fix(tmp_path: Path) -> None:
    assert gate.image_evidence(_package(tmp_path / "fixed"))["passed"]
    evidence = gate.image_evidence(_package(tmp_path / "old", skip="flash-attention#154"))
    assert not evidence["passed"]
    assert [item["fix"] for item in evidence["fixes"] if not item["present"]] == ["flash-attention#154"]


def test_every_image_fragment_is_in_the_committed_overlays() -> None:
    overlays = (ROOT / "patches" / "vllm" / "0006-dgkv-fa4-causal-and-stability.patch").read_text()
    overlays += (ROOT / "patches" / "flash-attention" / "0001-fa4-dynamic-causal-local-window.patch").read_text()
    added = "\n".join(line[1:] for line in overlays.splitlines() if line.startswith("+") and not line.startswith("+++"))
    for _, _, fragment in gate.IMAGE_FIXES:
        assert fragment in added


def test_the_verdict_needs_every_case_and_the_image(tmp_path: Path) -> None:
    image = {"passed": True, "fixes": []}
    cases = [
        {"passed": True, "max_tolerance_ratio": 0.5, "flipped_flag_violations": 100}
        for _ in gate.causal_gate_cases()
    ]
    prefix = {"passed": True}
    tolerances = {"rtol": 0.02, "atol": 0.02, "lse_max": 0.05}
    result = gate.summarize(image, prefix, cases, **tolerances)
    assert result["passed"] and result["failed_cases"] == 0 and result["min_flipped_flag_violations"] == 100
    cases[3] = {**cases[3], "passed": False}
    assert not gate.summarize(image, prefix, cases, **tolerances)["passed"]
    cases[3] = {**cases[3], "passed": True}
    assert not gate.summarize({"passed": False, "fixes": []}, prefix, cases, **tolerances)["passed"]
    assert not gate.summarize(image, {"passed": False}, cases, **tolerances)["passed"]
    with pytest.raises(gate.CausalGateError, match="case results"):
        gate.summarize(image, prefix, cases[:-1], **tolerances)


def test_the_prefix_read_must_run_in_every_layer_with_an_int32_flag() -> None:
    ran = [{"layer_index": layer, "window": [-1, -1]} for layer in gate.CAUSAL_GATE_LAYERS]
    assert gate.prefix_priming_verdict("torch.int32", ran)["passed"]
    # The first fixed image: a bool prefix flag beside the int32 canvas flag.
    assert not gate.prefix_priming_verdict("torch.bool", ran)["passed"]
    assert not gate.prefix_priming_verdict("torch.int32", ran[:1])["passed"]
    refused = [ran[0], {**ran[1], "error": "ValueError: Mismatched Tensor on argument #10"}]
    assert not gate.prefix_priming_verdict("torch.int32", refused)["passed"]


def test_the_prefix_workspace_flag_is_int32() -> None:
    import types

    from dgkv.int4_runtime.prefix_attention import allocate_prefix_workspace

    torch = types.SimpleNamespace(
        int32="torch.int32",
        bool="torch.bool",
        zeros=lambda size, dtype, device: types.SimpleNamespace(size=size, dtype=dtype),
    )
    workspace = allocate_prefix_workspace(torch, "cuda", "torch.bfloat16")
    assert workspace.prefix_causal.dtype == gate.FLAG_DTYPE


def _fake_gpu(monkeypatch: pytest.MonkeyPatch, package: Path, capability: tuple[int, int] = (9, 0)) -> None:
    import sys
    import types

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda: capability,
        get_device_name=lambda index: "NVIDIA H100 80GB HBM3",
    )
    vllm = types.ModuleType("vllm")
    vllm.__file__ = str(package / "__init__.py")
    fa_utils = types.ModuleType("vllm.v1.attention.backends.fa_utils")
    fa_utils.flash_attn_varlen_func = object()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.fa_utils", fa_utils)
    monkeypatch.setattr(
        gate, "_prime_prefix_path", lambda torch, flash, rng: {"flag_dtype": "torch.int32", "passed": True}
    )


def test_a_call_the_kernel_refuses_fails_its_case_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_gpu(monkeypatch, _package(tmp_path))
    refused = gate.causal_gate_cases()[5]

    def run_case(torch, flash, case, rng, config):
        if case == refused:
            raise RuntimeError("page_size must be divisible by tile_n")
        return {"passed": True, "max_tolerance_ratio": 0.3, "flipped_flag_violations": 50}

    monkeypatch.setattr(gate, "_run_case", run_case)
    result = gate.run_causal_gate(CONFIG)
    assert not result["passed"] and result["failed_cases"] == 1
    failed = next(case for case in result["cases"] if not case["passed"])
    assert failed["error"] == "RuntimeError: page_size must be divisible by tile_n"
    assert failed["layer_index"] == refused.layer_index and failed["form"] == refused.form
    assert result["gpu"] == "NVIDIA H100 80GB HBM3" and result["image"]["passed"]

    monkeypatch.setattr(gate, "_run_case", lambda *args: {"passed": True, "max_tolerance_ratio": 0.3,
                                                          "flipped_flag_violations": 50})
    assert gate.run_causal_gate(CONFIG)["passed"]


def test_the_gate_refuses_a_gpu_without_fa4_dynamic_causal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_gpu(monkeypatch, _package(tmp_path), capability=(8, 0))
    with pytest.raises(gate.CausalGateError, match="sm_90"):
        gate.run_causal_gate(CONFIG)


def test_the_prefix_read_runs_before_every_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine compiles the prefix read's kernels first; a case after it sees them."""
    _fake_gpu(monkeypatch, _package(tmp_path))
    calls: list[str] = []

    def prime(torch, flash, rng):
        calls.append("prefix")
        return {"flag_dtype": "torch.bool", "passed": False}

    def run_case(torch, flash, case, rng, config):
        calls.append("case")
        return {"passed": True, "max_tolerance_ratio": 0.3, "flipped_flag_violations": 50}

    monkeypatch.setattr(gate, "_prime_prefix_path", prime)
    monkeypatch.setattr(gate, "_run_case", run_case)
    result = gate.run_causal_gate(CONFIG)
    assert calls[0] == "prefix" and calls.count("prefix") == 1
    assert calls.count("case") == len(gate.causal_gate_cases())
    assert not result["passed"] and result["failed_cases"] == 0
    assert result["prefix_priming"]["flag_dtype"] == "torch.bool"
