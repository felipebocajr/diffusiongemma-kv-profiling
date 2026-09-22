"""The report's benchmark TPF matches quality telemetry to its examples."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "report_h100_run", Path(__file__).resolve().parents[1] / "scripts" / "report_h100_run.py"
)
report = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _stage(tmp_path: Path, telemetry: list[dict], examples: list[int]) -> Path:
    stage = tmp_path / "25-quality-gsm8k-kv_bf16"
    stage.mkdir()
    _write_jsonl(stage / "per_example.jsonl", [{"telemetry_request_id": i} for i in examples])
    _write_jsonl(stage / "quality_telemetry_attempt_01.jsonl", telemetry)
    return stage


def _record(request_id: str, tokens: int, denoise: int, canvases: int) -> dict:
    return {
        "request_id": request_id,
        "finalized_tokens": tokens,
        "denoising_forwards": denoise,
        "causal_encoder_forwards": canvases,
    }


def test_pooled_and_per_request_tpf_match_suffixed_request_ids(tmp_path: Path) -> None:
    # 100 tokens over 10 forwards, and 300 over 10 + 2 - 1 = 11.
    stage = _stage(
        tmp_path,
        [_record("0-a9efaf16", 100, 10, 1), _record("1-0c11d2e3", 300, 10, 2)],
        [0, 1],
    )
    pooled, per_request = report._benchmark_tpf(stage)
    assert pooled == pytest.approx(400 / 21)
    assert per_request == pytest.approx((10 + 300 / 11) / 2)


def test_a_request_without_telemetry_withholds_the_benchmark(tmp_path: Path) -> None:
    stage = _stage(tmp_path, [_record("0-a9efaf16", 100, 10, 1)], [0, 1])
    assert report._benchmark_tpf(stage) is None
