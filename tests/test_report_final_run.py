"""The final report computes Table 4 over committed canvases and refuses gaps."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("report_final_run", ROOT / "scripts" / "report_final_run.py")
report = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)

SIZES = {"gsm8k": 3, "humaneval": 2}


def _telemetry(
    request_id: str,
    steps: list[int],
    tokens: list[int],
    *,
    discarded: int = 0,
    wall: float = 1.0,
    prefill: float = 0.1,
) -> dict[str, Any]:
    """A profiled telemetry record: prefill, each canvas's steps and commit, then discarded steps."""
    events: list[dict[str, Any]] = [{"phase": "prefill", "canvas_index": 0, "step_in_canvas": 0, "finalized_tokens": 0}]
    for canvas, (count, committed) in enumerate(zip(steps, tokens, strict=True), start=1):
        events += [
            {"phase": "denoise", "canvas_index": canvas, "step_in_canvas": step, "finalized_tokens": 0}
            for step in range(1, count + 1)
        ]
        events.append(
            {"phase": "causal_append", "canvas_index": canvas, "step_in_canvas": count, "finalized_tokens": committed}
        )
    events += [
        {"phase": "denoise", "canvas_index": len(steps) + 1, "step_in_canvas": step, "finalized_tokens": 0}
        for step in range(1, discarded + 1)
    ]
    return {
        "request_id": request_id,
        "finalized_tokens": sum(tokens),
        "denoising_forwards": sum(steps) + discarded,
        "causal_encoder_forwards": len(steps),
        "request_wall_seconds": wall,
        "prefill_wall_seconds": prefill + 0.5,
        "prefill_cuda_seconds": prefill,
        "steps": events,
    }


def test_tpf_counts_only_committed_canvases() -> None:
    # The request the 2026-09-23 study recorded: 6 then 3 steps, 256 then 7 tokens,
    # and one discarded step after the EOS canvas.
    metrics = report.request_metrics(_telemetry("0", [6, 3], [256, 7], discarded=1, wall=0.3, prefill=0.01))
    assert metrics["forwards"] == 6 + 3 + 2 - 1
    assert metrics["tpf"] == pytest.approx(263 / 10)
    assert metrics["dns"] == pytest.approx((6 * 256 + 3 * 7) / 263)
    assert metrics["discarded_steps"] == 1
    assert metrics["e2e_seconds"] == pytest.approx(0.29)
    # Forward time spreads the clock over every forward that ran, discarded included.
    assert metrics["t_fwd"] == pytest.approx(0.29 / (10 + 2))


def test_requests_without_steps_or_with_inconsistent_commits_are_refused() -> None:
    record = _telemetry("0", [6], [256])
    with pytest.raises(report.ReportError, match="DGKV_V1_TELEMETRY_PROFILE"):
        report.request_metrics({**record, "steps": []})
    with pytest.raises(report.ReportError, match="do not sum"):
        report.request_metrics({**record, "finalized_tokens": 250})
    with pytest.raises(report.ReportError, match="commit steps"):
        report.request_metrics({**record, "causal_encoder_forwards": 2})


def _pg19(attempt: int, repeat: int, wall: float, tokens: int = 2048, discarded: int = 0) -> dict[str, Any]:
    canvases = tokens // 256
    return {
        "attempt": attempt,
        "repeat": repeat,
        "warmup": repeat == 0,
        "finalized_output_tokens": tokens,
        "telemetry": _telemetry(
            f"{repeat}", [30] * canvases, [256] * canvases, discarded=discarded, wall=wall, prefill=0.2
        ),
    }


def _pg19_attempt(attempt: int, t_fwd: float, discarded: int = 0) -> list[dict[str, Any]]:
    forwards = 30 * 8 + 8
    # The warmup is slower and must not count.
    return [_pg19(attempt, 0, 0.2 + 3 * t_fwd * forwards, discarded=discarded)] + [
        _pg19(attempt, repeat, 0.2 + t_fwd * forwards * (1 + 0.001 * repeat), discarded=discarded)
        for repeat in range(1, 6)
    ]


def test_pg19_uses_the_latest_complete_attempt_and_only_timed_repeats() -> None:
    records = _pg19_attempt(1, 0.020) + _pg19_attempt(2, 0.030)[:3]
    summary = report.pg19_summary(records, 2048)
    assert summary["attempt"] == 1 and summary["runs"] == 5
    assert summary["t_fwd"] == pytest.approx(0.020 * 1.003)
    assert summary["discarded_steps"] == 0
    with pytest.raises(report.ReportError, match="all 6"):
        report.pg19_summary(_pg19_attempt(2, 0.030)[:3], 2048)
    with pytest.raises(report.ReportError, match="not 2048"):
        report.pg19_summary([_pg19(1, repeat, 1.0, tokens=1024) for repeat in range(6)], 2048)


def _example(index: int, correct: bool, *, violation: str | None = None, state: str = "closed") -> dict[str, Any]:
    return {
        "index": index,
        "exact_match": correct,
        "int4_contract_violation": violation,
        "termination_kind": "eos",
        "thinking": {"state": state, "thinking_tokens": 600, "answer_tokens": 150},
        "telemetry": _telemetry(str(index), [20, 10, 4], [256, 256, 238], discarded=1, wall=2.0, prefill=0.05),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


_FIXES = ("vllm#46659", "vllm#51994", "vllm#51994", "vllm b136cc2", "flash-attention#154")


def _attention_gate(
    root: Path, *, passed: bool = True, missing: tuple[str, ...] = (), prefix_flag: str | None = "torch.int32"
) -> None:
    """The evidence ``causal_gate.run_causal_gate`` writes, reduced to what the report reads."""
    directory = root / "attention-gate"
    directory.mkdir(exist_ok=True)
    # A failed gate fails one case; the rest pass.
    cases = [
        {"passed": passed or index > 0, "max_tolerance_ratio": 0.4, "flipped_flag_violations": 900}
        for index in range(28)
    ]
    fixes = [{"fix": fix, "present": fix not in missing} for fix in _FIXES]
    (directory / "attention_gate_attempt_01.json").write_text(
        json.dumps({
            "passed": passed and not missing,
            "failed_cases": sum(not case["passed"] for case in cases),
            "cases": cases,
            "max_tolerance_ratio": 0.4,
            "min_flipped_flag_violations": 900,
            "image": {"fixes": fixes, "passed": not missing},
            **(
                {"prefix_priming": {"flag_dtype": prefix_flag, "passed": prefix_flag == "torch.int32"}}
                if prefix_flag
                else {}
            ),
        }),
        encoding="utf-8",
    )
    (directory / "complete").write_text("{}")


def _build(tmp_path: Path, *, moe: str = "TRITON", default_eager: bool = False, pre_fix: bool = False) -> Path:
    root = tmp_path / "final-run-test"
    root.mkdir()
    protocol: dict[str, Any] = {"max_model_len": 9216}
    if not pre_fix:
        protocol["attention"] = {"fixes": [{"id": fix} for fix in _FIXES], "gate": "attention-gate"}
        _attention_gate(root)
    (root / "run.json").write_text(
        json.dumps({"script_commit": "abc", "image_reference": "img", "gpu": {"name": "H100"},
                    "protocol": protocol}),
        encoding="utf-8",
    )
    gate = root / "int4-validate"
    gate.mkdir()
    (gate / "complete").write_text("{}")
    (gate / "reader_parity_summary_attempt_01.json").write_text(
        json.dumps({"passed": True, "prefix_comparisons": 1234, "layers_compared": list(range(30)),
                    "output_max_tolerance_ratio": 0.8, "lse_max_abs_error": 0.001,
                    "legacy_reader": {"output_max_tolerance_ratio": 0.9}}),
        encoding="utf-8",
    )
    _write_jsonl(gate / "pg19.jsonl", [{"attempt": 1, "repeat": 0, "warmup": False, "finalized_output_tokens": 5120}])
    t_fwd = {"bf16-default": 0.016, "bf16-eager": 0.040, "int4-eager": 0.057}
    for name, seconds in t_fwd.items():
        directory = root / name
        graphs = name == "bf16-default"
        _write_jsonl(directory / "pg19.jsonl", _pg19_attempt(1, seconds))
        (directory / "complete").write_text("{}")
        (directory / "capture_attempt_01.json").write_text(
            json.dumps({
                "engine_init_seconds": 60.0,
                "compilation": {
                    "enforce_eager": default_eager if graphs else True,
                    "cudagraph_mode": "CUDAGraphMode.FULL_AND_PIECEWISE" if graphs else "CUDAGraphMode.NONE",
                },
                "runtime": {"model_repository": "RedHatAI/m", "model_revision": "3b3dae4697", "model_dtype": "torch.bfloat16",
                            "vllm_version": "0.24.0", "flash_attn_version": 4},
            }),
            encoding="utf-8",
        )
        (directory / "child_attempt_01.log").write_text(f"INFO [fp8.py:296] Using {moe} Fp8 MoE backend out of ...\n")
        # INT4 misses one GSM8K answer BF16 eager gets right.
        _write_jsonl(directory / "gsm8k.jsonl", [_example(i, not (name == "int4-eager" and i == 0)) for i in range(3)])
        _write_jsonl(directory / "humaneval.jsonl", [_example(i, True) for i in range(2)])
    return root


def _formal(tmp_path: Path) -> Path:
    formal = tmp_path / "formal"
    (formal / "results").mkdir(parents=True)
    with (formal / "results" / "memory.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["token_capacity", "mode", "total_bytes"])
        writer.writerows([[1024, "KV_BF16", 230686720], [1024, "INT4_CANVAS256", 58581069]])
    return formal


def test_the_analysis_matches_the_hand_computed_table(tmp_path: Path) -> None:
    analysis = report.analyze(_build(tmp_path), _formal(tmp_path), expected=SIZES)
    request = report.request_metrics(_example(0, True)["telemetry"])
    for name, seconds in (("bf16-default", 0.016), ("bf16-eager", 0.040), ("int4-eager", 0.057)):
        execution = analysis["executions"][name]
        assert execution["pg19"]["t_fwd"] == pytest.approx(seconds * 1.003)
        gsm8k = execution["benchmarks"]["gsm8k"]
        assert gsm8k["tpf"] == pytest.approx(750 / (34 + 3 - 1))
        assert gsm8k["tps"] == pytest.approx(gsm8k["tpf"] / execution["pg19"]["t_fwd"])
        assert gsm8k["e2e_seconds"] == pytest.approx(1.95)
        assert gsm8k["e2e_total_seconds"] == pytest.approx(3 * 1.95)
        assert gsm8k["dns"] == pytest.approx(request["dns"])
        assert gsm8k["discarded_steps"] == 3
    assert analysis["executions"]["int4-eager"]["benchmarks"]["gsm8k"]["accuracy"] == pytest.approx(2 / 3)
    first = analysis["pairs"][0]
    assert (first["baseline"], first["candidate"], first["benchmark"]) == ("bf16-eager", "int4-eager", "gsm8k")
    assert first["all"]["baseline_only_correct"] == 1 and first["all"]["accuracy_difference"] == pytest.approx(-1 / 3)
    assert len(analysis["pairs"]) == 4
    assert analysis["t_fwd_ratios"]["int4-eager/bf16-eager"] == pytest.approx(0.057 / 0.040)
    assert analysis["memory"] == [{"tokens": 1024, "bf16_bytes": 230686720, "int4_bytes": 58581069}]
    assert analysis["gate"]["prefix_comparisons"] == 1234
    assert report.sanity(analysis) == []


def test_the_markdown_has_every_section_and_the_report_row(tmp_path: Path) -> None:
    text = report.render(report.analyze(_build(tmp_path), _formal(tmp_path), expected=SIZES))
    for heading in ("## Protocol", "## Results (Table 4 layout", "## Forward time and throughput",
                    "## Paired comparisons", "## Benchmark wall time", "## Thinking", "## Validity",
                    "## Memory", "## Checks"):
        assert heading in text
    assert "| Report, Think | GSM8K | 96.3% | 23.2 | 1,866.2 |" in text
    assert "All checks passed." in text
    # Outdated metrics are gone.
    assert "observed" not in text.lower() and "host window" not in text.lower()


def test_a_missing_or_duplicated_example_is_refused(tmp_path: Path) -> None:
    root = _build(tmp_path)
    _write_jsonl(root / "bf16-eager" / "gsm8k.jsonl", [_example(0, True), _example(2, True)])
    with pytest.raises(report.ReportError, match="covers 2 of 3"):
        report.analyze(root, expected=SIZES)
    _write_jsonl(root / "bf16-eager" / "gsm8k.jsonl", [_example(0, True), _example(0, True), _example(1, True)])
    with pytest.raises(report.ReportError, match="twice"):
        report.analyze(root, expected=SIZES)


def test_no_int4_result_stands_without_a_passed_gate(tmp_path: Path) -> None:
    root = _build(tmp_path)
    (root / "int4-validate" / "reader_parity_summary_attempt_01.json").write_text(json.dumps({"passed": False}))
    with pytest.raises(report.ReportError, match="parity did not pass"):
        report.analyze(root, expected=SIZES)
    (root / "int4-validate" / "complete").unlink()
    with pytest.raises(report.ReportError, match="gate did not complete"):
        report.analyze(root, expected=SIZES)


def test_no_number_stands_without_a_passed_attention_gate(tmp_path: Path) -> None:
    root = _build(tmp_path)
    _attention_gate(root, missing=("flash-attention#154",))
    with pytest.raises(report.ReportError, match="did not pass"):
        report.analyze(root, expected=SIZES)
    _attention_gate(root, passed=False)
    with pytest.raises(report.ReportError, match="did not pass"):
        report.analyze(root, expected=SIZES)
    # The first fixed image's gate: every case passed alone, the prefix read never ran.
    _attention_gate(root, prefix_flag=None)
    with pytest.raises(report.ReportError, match="INT4 prefix read first"):
        report.analyze(root, expected=SIZES)
    (root / "attention-gate" / "complete").unlink()
    with pytest.raises(report.ReportError, match="attention gate did not complete"):
        report.analyze(root, expected=SIZES)


def test_the_gate_and_the_fixes_are_reported(tmp_path: Path) -> None:
    analysis = report.analyze(_build(tmp_path), expected=SIZES)
    assert analysis["attention_gate"]["cases"] == 28 and not analysis["pre_fix"]
    assert analysis["attention_gate"]["prefix_flag_dtype"] == "torch.int32"
    assert analysis["attention_gate"]["fixes"] == sorted(set(_FIXES))
    text = report.render(analysis)
    assert "per-request causal flag honored" in text and "Attention gate: FA4 matched" in text
    assert "Pre-fix run" not in text


def test_the_pre_fix_run_renders_only_under_its_label(tmp_path: Path) -> None:
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    root = _build(tmp_path / "old", pre_fix=True)
    with pytest.raises(report.ReportError, match="--pre-fix"):
        report.analyze(root, expected=SIZES)
    analysis = report.analyze(root, expected=SIZES, pre_fix=True)
    text = report.render(analysis)
    assert "> **Pre-fix run.**" in text and "ignoring the per-request causal flag" in text
    assert analysis["attention_gate"] is None and "Attention gate:" not in text
    with pytest.raises(report.ReportError, match="carries the attention fixes"):
        report.analyze(_build(tmp_path / "new"), expected=SIZES, pre_fix=True)


def test_graphs_that_freeze_the_causal_flag_are_caught(tmp_path: Path) -> None:
    root = _build(tmp_path)
    # A default-mode canvas taking the steps of an ignored flag.
    frozen = [
        {**_example(i, True), "telemetry": _telemetry(str(i), [50, 25, 10], [256, 256, 238], discarded=1)}
        for i in range(3)
    ]
    _write_jsonl(root / "bf16-default" / "gsm8k.jsonl", frozen)
    notes = report.sanity(report.analyze(root, expected=SIZES))
    assert any(note.startswith("FAIL GSM8K: default-mode DNS") and "live causal flag" in note for note in notes)
    # About 9% more steps: worth a warning, far from a frozen flag's 150%.
    close = [
        {**_example(i, True), "telemetry": _telemetry(str(i), [22, 11, 4], [256, 256, 238], discarded=1)}
        for i in range(3)
    ]
    _write_jsonl(root / "bf16-default" / "gsm8k.jsonl", close)
    notes = report.sanity(report.analyze(root, expected=SIZES))
    assert not any(note.startswith("FAIL GSM8K: default-mode") for note in notes)
    assert any(note.startswith("WARN GSM8K: default-mode DNS") for note in notes)


def test_an_incomplete_execution_is_refused(tmp_path: Path) -> None:
    root = _build(tmp_path)
    (root / "int4-eager" / "complete").unlink()
    with pytest.raises(report.ReportError, match="int4-eager did not complete"):
        report.analyze(root, expected=SIZES)


def test_the_checks_catch_the_wrong_moe_kernel_or_graph_policy(tmp_path: Path) -> None:
    notes = report.sanity(report.analyze(_build(tmp_path, moe="VLLM_CUTLASS", default_eager=True), expected=SIZES))
    assert sum("not TRITON" in note for note in notes) == 3
    assert any(note.startswith("FAIL `KV_BF16`, default mode: enforce_eager") for note in notes)


def test_int4_violations_add_contract_valid_statistics(tmp_path: Path) -> None:
    root = _build(tmp_path)
    rows = [_example(0, False, violation="invalidated"), _example(1, True), _example(2, True)]
    _write_jsonl(root / "int4-eager" / "gsm8k.jsonl", rows)
    analysis = report.analyze(root, expected=SIZES)
    summary = analysis["executions"]["int4-eager"]["benchmarks"]["gsm8k"]
    assert summary["violations"] == 1 and summary["valid_accuracy"] == 1.0
    assert analysis["pairs"][0]["contract_valid"]["examples"] == 2


def test_one_lookahead_step_per_pg19_generation_is_expected_and_more_is_flagged(tmp_path: Path) -> None:
    # The final run showed it: a generation stopped by the token limit also
    # runs one discarded step past its last canvas.
    root = _build(tmp_path)
    _write_jsonl(root / "bf16-eager" / "pg19.jsonl", _pg19_attempt(1, 0.038, discarded=1))
    analysis = report.analyze(root, expected=SIZES)
    assert analysis["executions"]["bf16-eager"]["pg19"]["discarded_steps"] == 5
    assert not [note for note in report.sanity(analysis) if "PG-19 ran" in note]
    _write_jsonl(root / "bf16-eager" / "pg19.jsonl", _pg19_attempt(1, 0.038, discarded=2))
    notes = report.sanity(report.analyze(root, expected=SIZES))
    assert any("PG-19 ran 10 discarded steps in 5 generations" in note for note in notes)


def test_unfinished_answers_are_flagged(tmp_path: Path) -> None:
    root = _build(tmp_path)
    _write_jsonl(root / "bf16-eager" / "humaneval.jsonl",
                 [_example(0, False, state="unterminated"), _example(1, True)])
    notes = report.sanity(report.analyze(root, expected=SIZES))
    assert any("HumanEval: 1 answers unfinished" in note for note in notes)


def test_main_writes_markdown_and_csvs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _build(tmp_path)
    monkeypatch.setattr(report, "BENCHMARKS", (("gsm8k", "GSM8K", 3), ("humaneval", "HumanEval", 2)))
    markdown = tmp_path / "report.md"
    code = report.main([str(root), "--markdown", str(markdown), "--csv-dir", str(tmp_path / "results")])
    assert code == 0 and markdown.read_text().startswith("# Final results")
    with (tmp_path / "results" / "final_benchmarks.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["execution"], row["benchmark"]) for row in rows][:2] == [("bf16-default", "gsm8k"), ("bf16-default", "humaneval")]
    assert float(rows[0]["t_fwd_ms"]) == pytest.approx(16.048)
    assert (tmp_path / "results" / "t_fwd.csv").read_text().startswith("execution,attempt,runs,t_fwd_ms")
    with pytest.raises(SystemExit) as refused:
        report.main([str(tmp_path / "missing")])
    assert refused.value.code == 1
