"""The attention report pairs examples, checks what each side ran, and measures the gap."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "report_attention_diagnostic", ROOT / "scripts" / "report_attention_diagnostic.py"
)
report = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)


def _telemetry(steps: list[int], tokens: list[int]) -> dict[str, Any]:
    events: list[dict[str, Any]] = [{"phase": "prefill", "canvas_index": 0, "step_in_canvas": 0, "finalized_tokens": 0}]
    for canvas, (count, committed) in enumerate(zip(steps, tokens, strict=True), start=1):
        events += [
            {"phase": "denoise", "canvas_index": canvas, "step_in_canvas": step, "finalized_tokens": 0}
            for step in range(1, count + 1)
        ]
        events.append(
            {"phase": "causal_append", "canvas_index": canvas, "step_in_canvas": count, "finalized_tokens": committed}
        )
    return {
        "request_id": "0",
        "finalized_tokens": sum(tokens),
        "denoising_forwards": sum(steps),
        "causal_encoder_forwards": len(steps),
        "request_wall_seconds": 1.0,
        "prefill_wall_seconds": 0.2,
        "prefill_cuda_seconds": 0.1,
        "steps": events,
    }


def _record(index: int, steps: list[int], tokens: list[int], correct: bool = True) -> dict[str, Any]:
    return {
        "index": index,
        "exact_match": correct,
        "thinking": {"state": "closed"},
        "telemetry": _telemetry(steps, tokens),
    }


def _side(directory: Path, backend: str, records: dict[str, list[dict[str, Any]]], moe: str = "TRITON") -> None:
    directory.mkdir(parents=True)
    capture = {"runtime": {"attention_backend": backend}, "compilation": {"enforce_eager": True}}
    (directory / "capture_attempt_01.json").write_text(json.dumps(capture), encoding="utf-8")
    (directory / "child_attempt_01.log").write_text(
        f"INFO Using AttentionBackendEnum.{backend} backend.\nINFO Using {moe} Fp8 MoE backend\n", encoding="utf-8"
    )
    for slug, rows in records.items():
        (directory / f"{slug}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _roots(tmp_path: Path, diagnostic_backend: str = "TRITON_ATTN") -> tuple[Path, Path]:
    diagnostic = tmp_path / "attention-causality"
    _side(
        diagnostic / report.DIAGNOSTIC,
        diagnostic_backend,
        {
            # Triton: the full canvases converge in half the steps.
            "gsm8k": [_record(0, [10, 5], [256, 40]), _record(4, [12], [256], correct=False)],
            "humaneval": [_record(0, [8, 4], [256, 20])],
        },
    )
    (diagnostic / "run.json").write_text(
        json.dumps({"kind": report.KIND, "protocol": {"strides": {"gsm8k": 4, "humaneval": 2}}}), encoding="utf-8"
    )
    final = tmp_path / "final-run"
    _side(
        final / report.CONTROL,
        "FLASH_ATTN",
        {
            "gsm8k": [
                _record(0, [20, 10], [256, 40]),
                _record(1, [30], [256]),
                _record(4, [24], [256]),
            ],
            "humaneval": [_record(0, [16, 8], [256, 20]), _record(1, [16], [256])],
        },
    )
    return diagnostic, final


def test_the_same_examples_are_paired_and_the_gap_to_the_report_is_measured(tmp_path: Path) -> None:
    diagnostic, final = _roots(tmp_path)
    analysis = report.analyze(diagnostic, final)
    gsm8k = analysis["benchmarks"]["gsm8k"]
    # Example 1 is only in the control; it is not in the stride and not paired.
    assert (gsm8k["paired"], gsm8k["recorded"], gsm8k["planned"]) == (2, 2, 330)
    control_dns = ((20 * 256 + 10 * 40) / 296 + 24) / 2
    triton_dns = ((10 * 256 + 5 * 40) / 296 + 12) / 2
    assert gsm8k["control"]["dns"] == pytest.approx(control_dns)
    assert gsm8k["diagnostic"]["dns"] == pytest.approx(triton_dns)
    assert gsm8k["dns_change"]["mean"] == pytest.approx(triton_dns - control_dns)
    assert gsm8k["dns_gap_closed"] == pytest.approx((control_dns - triton_dns) / (control_dns - 9.1))
    assert gsm8k["control"]["first_full_canvas_steps"] == 22 and gsm8k["diagnostic"]["first_full_canvas_steps"] == 11
    assert gsm8k["control"]["full_canvas_steps"] == 22 and gsm8k["diagnostic"]["full_canvas_steps"] == 11
    assert gsm8k["accuracy_change"]["accuracy_difference"] == pytest.approx(-0.5)
    tpf = gsm8k["tpf_change"]
    assert tpf["ci95"][0] <= tpf["mean"] <= tpf["ci95"][1] and tpf["mean"] > 0
    text = report.render(analysis)
    assert "Triton, thinking (diagnostic)" in text and "Report, Think (Table 4)" in text
    assert "GSM8K recorded 2 of 330 planned examples" in text


def test_a_diagnostic_that_did_not_run_triton_is_refused(tmp_path: Path) -> None:
    diagnostic, final = _roots(tmp_path, diagnostic_backend="FLASH_ATTN")
    with pytest.raises(report.ReportError, match="the diagnostic ran attention FLASH_ATTN"):
        report.analyze(diagnostic, final)


def test_each_side_must_log_the_backend_and_moe_kernel_it_claims(tmp_path: Path) -> None:
    diagnostic, final = _roots(tmp_path)
    log = final / report.CONTROL / "child_attempt_01.log"
    log.write_text(log.read_text() + "INFO Using AttentionBackendEnum.TRITON_ATTN backend.\n")
    with pytest.raises(report.ReportError, match="the control ran attention FLASH_ATTN"):
        report.analyze(diagnostic, final)
    diagnostic, final = _roots(tmp_path / "moe")
    log = diagnostic / report.DIAGNOSTIC / "child_attempt_01.log"
    log.write_text(log.read_text().replace("TRITON Fp8", "VLLM_CUTLASS Fp8"))
    with pytest.raises(report.ReportError, match="MoE kernels"):
        report.analyze(diagnostic, final)


def test_examples_outside_the_stride_or_recorded_twice_are_refused(tmp_path: Path) -> None:
    diagnostic, final = _roots(tmp_path)
    path = diagnostic / report.DIAGNOSTIC / "gsm8k.jsonl"
    path.write_text(path.read_text() + json.dumps(_record(3, [9], [256])) + "\n")
    with pytest.raises(report.ReportError, match="outside the recorded stride 4"):
        report.analyze(diagnostic, final)
    path.write_text(json.dumps(_record(0, [9], [256])) + "\n" + json.dumps(_record(0, [9], [256])) + "\n")
    with pytest.raises(report.ReportError, match="recorded twice"):
        report.analyze(diagnostic, final)


def test_the_study_adds_the_same_examples_without_thinking(tmp_path: Path) -> None:
    diagnostic, final = _roots(tmp_path)
    study = tmp_path / "study"
    (study / report.STUDY).mkdir(parents=True)
    for slug, rows in {"gsm8k": [_record(0, [6], [200]), _record(8, [5], [100])], "humaneval": []}.items():
        (study / report.STUDY / f"{slug}_per_example.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    with pytest.raises(report.ReportError, match="recorded no examples"):
        report.analyze(diagnostic, final, study)
    (study / report.STUDY / "humaneval_per_example.jsonl").write_text(json.dumps(_record(0, [4], [90])) + "\n")
    analysis = report.analyze(diagnostic, final, study)
    assert analysis["benchmarks"]["gsm8k"]["no_thinking"]["examples"] == 1
    assert "FA4, no thinking (study)" in report.render(analysis)


def test_main_reports_errors_without_a_traceback(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    diagnostic, final = _roots(tmp_path, diagnostic_backend="FLASH_ATTN")
    assert report.main([str(diagnostic), "--final-root", str(final)]) == 1
    assert "error: the diagnostic ran attention FLASH_ATTN" in capsys.readouterr().err
    diagnostic, final = _roots(tmp_path / "ok")
    out = tmp_path / "out.md"
    assert report.main([str(diagnostic), "--final-root", str(final), "--markdown", str(out)]) == 0
    assert out.read_text().startswith("# Attention-causality diagnostic")
