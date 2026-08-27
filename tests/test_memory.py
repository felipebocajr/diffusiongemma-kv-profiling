from __future__ import annotations

import json

import pytest

from dgkv.constants import KV_BYTES_PER_TOKEN_F16
from dgkv.memory import (
    MemoryReportError,
    load_memory_report,
    memory_composition_frame,
    plot_memory_composition,
    write_memory_composition,
)
from tests.helpers import memory_report


def test_memory_report_and_csv_account_only_for_weights_and_kv_cache(tmp_path) -> None:
    report_path = tmp_path / "memory_runtime.json"
    report_path.write_text(json.dumps(memory_report()), encoding="utf-8")
    report = load_memory_report(report_path)
    frame, csv_path = write_memory_composition(report_path, tmp_path / "outputs")

    assert csv_path.is_file()
    assert len(frame) == 8
    assert set(frame["component"]) == {"Weights", "KV cache"}
    assert frame.groupby("context_label")["percent"].sum().round(8).eq(100.0).all()
    assert int(report["contexts"][0]["kv_cache_bytes"]) == 1_024 * KV_BYTES_PER_TOKEN_F16


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda data: data.update({"weights_source": "file_size"}), "llama_model_size"),
        (
            lambda data: data["contexts"][0].update({"kv_cache_dtype": "Q8_0"}),
            "unquantized F16",
        ),
        (
            lambda data: data["contexts"][0].update({"kv_cache_bytes": 1}),
            "expected actual tensor total",
        ),
    ],
)
def test_memory_report_rejects_nonruntime_or_quantized_accounting(
    tmp_path, mutator, message
) -> None:
    report = memory_report()
    mutator(report)
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(MemoryReportError, match=message):
        load_memory_report(path)


def test_memory_donut_writes_four_component_limited_panels(tmp_path) -> None:
    report_path = tmp_path / "memory_runtime.json"
    report_path.write_text(json.dumps(memory_report()), encoding="utf-8")
    destination = plot_memory_composition(report_path, tmp_path / "outputs")
    assert destination.is_file() and destination.stat().st_size > 0

    frame = memory_composition_frame(load_memory_report(report_path))
    assert frame["context_label"].tolist()[::2] == ["1K", "16K", "64K", "128K"]
