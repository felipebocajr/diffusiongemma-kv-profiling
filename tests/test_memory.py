from __future__ import annotations

import json
from pathlib import Path

import pytest

from dgkv.constants import KV_BYTES_PER_TOKEN_F16
from dgkv.memory import (
    MemoryReportError,
    load_int4_memory_report,
    load_memory_report,
    memory_composition_frame,
    plot_int4_memory_comparison,
    plot_memory_composition,
    write_int4_memory_comparison,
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


def _int4_report() -> dict[str, object]:
    contexts = []
    for label, tokens in (("1K", 1024), ("16K", 16384), ("64K", 65536), ("128K", 131072)):
        groups = (tokens + 255) // 256
        payload = tokens * KV_BYTES_PER_TOKEN_F16 // 4
        scale_each = groups * KV_BYTES_PER_TOKEN_F16 // 2
        metadata = groups * 5 * 4
        contexts.append(
            {
                "label": label,
                "context_tokens": tokens,
                "payload_int4_bytes": payload,
                "k_scales_bytes": scale_each,
                "v_scales_bytes": scale_each,
                "metadata_bytes": metadata,
                "kv_cache_bytes": payload + 2 * scale_each + metadata,
                "model_state_bytes": 26863004912 + payload + 2 * scale_each + metadata,
                "kv_cache_source": "ggml_nbytes",
                "kv_cache_dtype": "INT4_CANVAS256",
                "group_size": 256,
                "group_capacity": groups,
            }
        )
    return {
        "schema_version": 2,
        "cache_mode": "int4_canvas256",
        "weights_bytes": 26863004912,
        "weights_source": "llama_model_size",
        "contexts": contexts,
    }


def test_int4_memory_report_requires_exact_real_component_sum(tmp_path) -> None:
    path = tmp_path / "int4.json"
    report = _int4_report()
    path.write_text(json.dumps(report), encoding="utf-8")
    assert load_int4_memory_report(path)["contexts"][-1]["context_tokens"] == 131072

    report["contexts"][0]["kv_cache_bytes"] += 1
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(MemoryReportError, match="sum exactly"):
        load_int4_memory_report(path)


def test_int4_memory_report_requires_exact_model_state_sum(tmp_path) -> None:
    path = tmp_path / "int4.json"
    report = _int4_report()
    report["contexts"][0]["model_state_bytes"] += 1
    path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(MemoryReportError, match="weights plus KV total"):
        load_int4_memory_report(path)


def test_int4_comparison_uses_checksum_pinned_f16_baseline(tmp_path) -> None:
    project_root = Path(__file__).parents[1]
    baseline = project_root / "references" / "memory_runtime_f16_20260827.json"
    int4_path = tmp_path / "int4.json"
    int4_path.write_text(json.dumps(_int4_report()), encoding="utf-8")

    frame, csv_path = write_int4_memory_comparison(int4_path, baseline, tmp_path / "outputs")
    figure = plot_int4_memory_comparison(int4_path, baseline, tmp_path / "outputs")

    assert csv_path.is_file() and figure.is_file()
    assert len(frame) == 4
    assert frame["int4_kv_bytes"].lt(frame["f16_kv_bytes"]).all()
    assert frame["int4_model_state_bytes"].eq(
        frame["weights_bytes"] + frame["int4_kv_bytes"]
    ).all()
    assert frame["f16_model_state_bytes"].eq(
        frame["weights_bytes"] + frame["f16_kv_bytes"]
    ).all()
    assert frame["reduction_percent"].between(0, 100).all()
