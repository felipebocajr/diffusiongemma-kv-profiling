"""The default-mode report times forwards from the request clock and pairs subsets."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORMAL_ROOT = ROOT / "artifacts/h100-fp8-int4/formal/2026-09-22_formal-run_PASSED"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = _load("report_bf16_default_mode")
h100_report = _load("report_h100_run")


def _telemetry(request_id: str, tokens: int, denoise: int, canvases: int, **extra) -> dict:
    return {
        "request_id": request_id,
        "finalized_tokens": tokens,
        "denoising_forwards": denoise,
        "causal_encoder_forwards": canvases,
        "request_wall_seconds": 1.0,
        "prefill_wall_seconds": 0.1,
        "denoise_wall_seconds": 0.5,
        **extra,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_forward_time_spreads_the_request_clock_less_prefill() -> None:
    metrics = report.request_metrics(_telemetry("0", 300, 8, 2))
    assert metrics["t_fwd_e2e"] == pytest.approx((1.0 - 0.1) / 10)
    assert metrics["tpf"] == pytest.approx(300 / 9)
    assert metrics["host_window"] == pytest.approx(0.5 / 8)
    assert "t_fwd_gpu" not in metrics


def test_cuda_events_time_the_prefill_and_the_gpu_step_when_recorded() -> None:
    steps = [
        {"phase": "prefill", "cuda_seconds": 0.2},
        {"phase": "denoise", "cuda_seconds": 0.010},
        {"phase": "denoise", "cuda_seconds": 0.030},
        {"phase": "denoise", "cuda_seconds": 0.012},
    ]
    metrics = report.request_metrics(
        _telemetry("0", 300, 8, 2, prefill_cuda_seconds=0.2, steps=steps)
    )
    assert metrics["t_fwd_e2e"] == pytest.approx((1.0 - 0.2) / 10)
    assert metrics["t_fwd_gpu"] == pytest.approx(0.012)


def test_formal_rows_match_suffixed_ids_and_the_run_report_tpf(tmp_path: Path) -> None:
    stage = tmp_path / "25-quality-gsm8k-kv_bf16"
    stage.mkdir()
    _write_jsonl(
        stage / "per_example.jsonl",
        [
            {"index": i, "telemetry_request_id": i, "exact_match": i == 0,
             "generated_token_ids_sha256": f"h{i}"}
            for i in (0, 1)
        ],
    )
    _write_jsonl(
        stage / "quality_telemetry_attempt_01.jsonl",
        [_telemetry("0-a9efaf16", 100, 10, 1), _telemetry("1-0c11d2e3", 300, 10, 2)],
    )
    rows = report.formal_benchmark(stage)
    summary = report.summarize([rows[0], rows[1]])
    pooled, per_request = h100_report._benchmark_tpf(stage)
    assert summary["tpf"] == pytest.approx(per_request)
    assert summary["tpf_pooled"] == pytest.approx(pooled)
    assert summary["accuracy"] == 0.5


def test_an_example_without_telemetry_withholds_the_benchmark(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    _write_jsonl(
        stage / "per_example.jsonl",
        [{"index": i, "telemetry_request_id": i, "exact_match": True,
          "generated_token_ids_sha256": "h"} for i in (0, 1)],
    )
    _write_jsonl(stage / "quality_telemetry_attempt_01.jsonl", [_telemetry("0-x", 100, 10, 1)])
    assert report.formal_benchmark(stage) is None


def test_a_measurement_must_cover_exactly_the_subset() -> None:
    row = {"correct": True, "token_sha256": "h", **report.request_metrics(_telemetry("0", 100, 10, 1))}
    formal = {index: row for index in range(8)}
    with pytest.raises(report.ReportError, match="subset"):
        report.paired_benchmark(formal, {0: row}, 8)
    paired = report.paired_benchmark(formal, {0: row, 4: row}, 8)
    assert paired["eager"]["examples"] == 2 and paired["identical_outputs"] == 2


needs_formal = pytest.mark.skipif(
    not FORMAL_ROOT.is_dir(), reason="the formal run's artifacts are only local"
)


@needs_formal
def test_the_formal_subsets_reproduce_the_planned_baseline() -> None:
    expected = {"gsm8k": (1319, 17.71, 0.9636, 39.3), "humaneval": (164, 23.19, 0.9512, 39.7)}
    for slug, _, stage in report.BENCHMARKS:
        examples, tpf, accuracy, t_fwd_ms = expected[slug]
        rows = report.formal_benchmark(FORMAL_ROOT / "processes" / stage)
        summary = report.summarize([rows[index] for index in report.subset(examples)])
        assert summary["tpf"] == pytest.approx(tpf, abs=0.005)
        assert summary["accuracy"] == pytest.approx(accuracy, abs=0.00005)
        assert 1000 * summary["t_fwd_e2e"] == pytest.approx(t_fwd_ms, abs=0.05)
    assert 1000 * report.formal_pg19(FORMAL_ROOT)["t_fwd_e2e"] == pytest.approx(39.9, abs=0.05)


@needs_formal
def test_replaying_the_formal_run_as_the_measurement_reports_no_difference(tmp_path: Path) -> None:
    """End to end: a measurement identical to the formal run changes nothing."""
    default = tmp_path / "KV_BF16-default"
    default.mkdir()
    (tmp_path / "run.json").write_text(json.dumps(
        {"script_commit": "abc", "image_reference": "img", "gpu": {"uuid": "GPU-x"}, "exits": {"default": 0}}
    ))
    (default / "capture.json").write_text(json.dumps(
        {"compilation": {"mode": "VLLM_COMPILE"}, "engine_init_seconds": 1.0}
    ))
    generations = [
        {"warmup": False, **json.loads(path.read_text())["generation"]}
        for path in sorted((FORMAL_ROOT / "processes").glob("*-throughput-*-kv_bf16/result.json"))
    ]
    _write_jsonl(default / "pg19_generations.jsonl", generations)
    for slug, _, stage in report.BENCHMARKS:
        stage_dir = FORMAL_ROOT / "processes" / stage
        telemetry = {
            str(record["request_id"]).rsplit("-", 1)[0]: record
            for record in report._read_jsonl(stage_dir / "quality_telemetry_attempt_01.jsonl")
        }
        _write_jsonl(default / f"{slug}_per_example.jsonl", [
            {**example, "telemetry": telemetry[str(example["telemetry_request_id"])]}
            for example in report._read_jsonl(stage_dir / "per_example.jsonl")
            if example["index"] % report.SUBSET_STRIDE == 0
        ])
    analysis = report.analyze(tmp_path, FORMAL_ROOT)
    for slug, _, _ in report.BENCHMARKS:
        bench = analysis["benchmarks"][slug]
        assert bench["identical_outputs"] == bench["eager"]["examples"]
        assert bench["paired"]["accuracy_difference"] == 0
    assert report.report_method(analysis, "default")["tps"] == pytest.approx(
        report.report_method(analysis, "eager")["tps"]
    )
    text = report.render(analysis)
    assert "Default mode over eager: **1.00×**" in text
    assert "FAIL: no eager control" in text
