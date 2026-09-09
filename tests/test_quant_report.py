from __future__ import annotations

import json

import numpy as np
import pytest

from dgkv.constants import THROUGHPUT_MEASUREMENT_ORDER
from dgkv.quant_report import QuantReportError, load_protocol_runs, write_quant_report


def _write_run(root, index: int, kind: str, mode: str, *, generated: int = 1024) -> None:
    run_id = f"{index:02d}_{kind}_{mode}"
    directory = root / "runs" / run_id
    directory.mkdir(parents=True)
    data = {
        "schema_version": 1,
        "run_id": run_id,
        "run_kind": kind,
        "cache_mode": mode,
        "group_size": 256,
        "committed_tokens": generated + 256,
        "committed_groups": 5 if mode == "int4_canvas256" else 0,
        "cache_geometry": [
            {"layer_index": layer, "kv_heads": 1, "channels": 2} for layer in range(30)
        ],
        "generated_tokens": generated,
        "generated_token_ids": list(range(generated)),
        "generated_text": "deterministic output",
        "timings_seconds": {
            "prefill": 1.0,
            "refinement_and_commits": 4.0 if mode == "standard_f16" else 5.0,
            "quantization": 0.0 if mode == "standard_f16" else 0.5,
            "total": 5.0 if mode == "standard_f16" else 6.0,
        },
    }
    (directory / "run_summary.json").write_text(json.dumps(data), encoding="utf-8")


def _write_protocol(root) -> None:
    _write_run(root, 0, "warmup", "standard_f16")
    _write_run(root, 1, "warmup", "int4_canvas256")
    for offset, mode in enumerate(THROUGHPUT_MEASUREMENT_ORDER, start=2):
        _write_run(root, offset, "measurement", mode)
    for run_id in ("00_warmup_standard_f16", "01_warmup_int4_canvas256"):
        attention = root / "runs" / run_id / "attention"
        attention.mkdir()
        for layer in (14, 29):
            for metric in ("qkt", "attention_probabilities", "attention_output"):
                np.save(attention / f"dgkv_{metric}_l{layer}.npy", np.ones((2, 3), dtype=np.float32))
    int4 = root / "runs" / "01_warmup_int4_canvas256"
    error_lines = [
        "group_id,start_offset,valid_length,layer_index,kv_head,tensor,mse,mae,max_abs_error"
    ]
    scale_lines = [
        "group_id,start_offset,valid_length,layer_index,kv_head,tensor,channel,scale"
    ]
    for group in range(5):
        start = group * 256
        for layer in range(30):
            for tensor in ("K", "V"):
                error_lines.append(
                    f"{group},{start},256,{layer},0,{tensor},0.01,0.1,0.2"
                )
                for channel in range(2):
                    scale_lines.append(
                        f"{group},{start},256,{layer},0,{tensor},{channel},0.25"
                    )
    (int4 / "quant_error.csv").write_text("\n".join(error_lines) + "\n", encoding="utf-8")
    (int4 / "scale_stats.csv").write_text("\n".join(scale_lines) + "\n", encoding="utf-8")


def test_quant_report_validates_protocol_and_writes_cpu_only_outputs(tmp_path) -> None:
    _write_protocol(tmp_path)
    runs = load_protocol_runs(tmp_path)
    paths = write_quant_report(tmp_path, tmp_path / "rendered")

    assert len(runs) == 8
    assert all(path.is_file() for path in paths)
    quality = json.loads(paths[0].read_text(encoding="utf-8"))
    assert quality["first_divergence_token_index"] is None
    assert quality["token_agreement"] == 1.0


def test_quant_report_rejects_short_measurement(tmp_path) -> None:
    _write_protocol(tmp_path)
    short = next((tmp_path / "runs").glob("02_*/run_summary.json"))
    data = json.loads(short.read_text(encoding="utf-8"))
    data["generated_tokens"] = 100
    data["generated_token_ids"] = list(range(100))
    short.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(QuantReportError, match="fewer than 1024"):
        load_protocol_runs(tmp_path)


def test_quant_report_rejects_wrong_measurement_order(tmp_path) -> None:
    _write_protocol(tmp_path)
    path = next((tmp_path / "runs").glob("02_*/run_summary.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["cache_mode"] = "int4_canvas256"
    data["committed_groups"] = 5
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(QuantReportError, match="measurement order"):
        load_protocol_runs(tmp_path)
