from __future__ import annotations

from pathlib import Path

import pytest

from dgkv.int4_runtime.config import load_h100_int4_config
from dgkv.int4_runtime.experiment_worker import (
    ExperimentWorkerError,
    _quality_humaneval_identity,
    _quality_identity,
    _validate_main_generation_result,
    _write_profile_report,
)
from dgkv.int4_runtime.layout import CACHE_MODE_BF16, CACHE_MODE_DIRECT
from dgkv.int4_runtime.profile_report import (
    INT4_DETAIL_COMPONENTS,
    ProfileReportError,
    build_profile_tables,
    summarize_profile_components,
)
from dgkv.int4_runtime.profiling import profile_component

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "h100_fp8_int4.yaml"


def _steps() -> list[dict[str, int | str | float]]:
    return [
        {
            "step_index": 0,
            "phase": "prefill",
            "canvas_index": 0,
            "step_in_canvas": 0,
            "query_tokens": 4096,
            "finalized_tokens": 0,
            "prefix_tokens_before": 0,
            "prefix_tokens_after": 4096,
            "cuda_seconds": 0.010,
        },
        {
            "step_index": 1,
            "phase": "denoise",
            "canvas_index": 1,
            "step_in_canvas": 1,
            "query_tokens": 256,
            "finalized_tokens": 0,
            "prefix_tokens_before": 4096,
            "prefix_tokens_after": 4096,
            "cuda_seconds": 0.020,
        },
        {
            "step_index": 2,
            "phase": "causal_append",
            "canvas_index": 1,
            "step_in_canvas": 1,
            "query_tokens": 256,
            "finalized_tokens": 256,
            "prefix_tokens_before": 4096,
            "prefix_tokens_after": 4352,
            "cuda_seconds": 0.015,
        },
        {
            "step_index": 3,
            "phase": "denoise",
            "canvas_index": 2,
            "step_in_canvas": 1,
            "query_tokens": 256,
            "finalized_tokens": 0,
            "prefix_tokens_before": 4352,
            "prefix_tokens_after": 4352,
            "cuda_seconds": 0.021,
        },
        {
            "step_index": 4,
            "phase": "causal_append",
            "canvas_index": 2,
            "step_in_canvas": 1,
            "query_tokens": 256,
            "finalized_tokens": 256,
            "prefix_tokens_before": 4352,
            "prefix_tokens_after": 4608,
            "cuda_seconds": 0.016,
        },
    ]


def _components(mode: str) -> list[dict[str, int | str | float]]:
    records: list[dict[str, int | str | float]] = []
    for step in range(len(_steps())):
        for layer in range(30):
            records.append(
                {
                    "step_index": step,
                    "layer_index": layer,
                    "component": "kv_attention_total",
                    "cuda_seconds": 0.003 / 30,
                }
            )
            if mode == CACHE_MODE_DIRECT:
                for component in INT4_DETAIL_COMPONENTS:
                    records.append(
                        {
                            "step_index": step,
                            "layer_index": layer,
                            "component": component,
                            "cuda_seconds": 0.0003 / 30,
                        }
                    )
    return records


def _telemetry(mode: str) -> dict[str, object]:
    return {
        "schema_version": 2,
        "profile_cuda": True,
        "prefill_forwards": 1,
        "denoising_forwards": 2,
        "causal_encoder_forwards": 2,
        "finalized_tokens": 512,
        "prefill_cuda_seconds": 0.010,
        "denoise_cuda_seconds": 0.041,
        "causal_append_cuda_seconds": 0.031,
        "steps": _steps(),
        "component_profile": _components(mode),
    }


@pytest.mark.parametrize("mode", [CACHE_MODE_BF16, CACHE_MODE_DIRECT])
def test_schema_two_profile_builds_step_and_component_tables(
    mode: str, tmp_path: Path
) -> None:
    legacy, steps, components = build_profile_tables(
        process_id=f"profile-{mode}",
        mode=mode,
        telemetry_path=tmp_path / "telemetry.jsonl",
        telemetry=_telemetry(mode),
    )

    assert legacy["mode"] == mode
    assert len(steps) == 5
    assert sum(int(row["finalized_tokens"]) for row in steps) == 512
    names = {str(row["component"]) for row in components}
    assert {"kv_attention_total", "step_other"}.issubset(names)
    if mode == CACHE_MODE_DIRECT:
        assert "masked_writer_launch" in names
        assert "scale_quantize_pack_store" in names
        assert "int4_writer_kernel" not in names
    else:
        assert "scale_quantize_pack_store" not in names
        assert "masked_writer_launch" not in names
    summary = summarize_profile_components(components)
    assert summary
    assert all(float(row["mean_cuda_ms"]) >= 0 for row in summary)


def test_profile_validation_rejects_negative_or_non_monotonic_steps(tmp_path: Path) -> None:
    telemetry = _telemetry(CACHE_MODE_BF16)
    telemetry["steps"][1]["prefix_tokens_before"] = 4095  # type: ignore[index]
    with pytest.raises(ProfileReportError, match="monotonic"):
        build_profile_tables(
            process_id="profile-f16",
            mode=CACHE_MODE_BF16,
            telemetry_path=tmp_path / "telemetry.jsonl",
            telemetry=telemetry,
        )


def test_main_and_quality_sampling_provenance_are_separate() -> None:
    config = load_h100_int4_config(CONFIG)
    result = {
        "runtime": {
            "enforce_eager": True,
            "cuda_graph_replay": False,
            "sampling": {
                "min_tokens": 512,
                "max_tokens": 1024,
                "ignore_eos": False,
                "stop_token_ids": [1, 106, 50],
            },
        },
        "generation": {"finalized_output_tokens": 512},
    }
    assert (
        _validate_main_generation_result(result, label="main", config=config)
        == result["generation"]
    )
    result["generation"]["finalized_output_tokens"] = 511
    with pytest.raises(ExperimentWorkerError, match="outside"):
        _validate_main_generation_result(result, label="main", config=config)

    initialized = {
        "runtime": {
            "image_reference": "ghcr.io/example@sha256:" + "0" * 64,
            "source_commit": "0" * 40,
        }
    }
    gsm = {"sha256": "1" * 64, "manifest_sha256": "2" * 64}
    humaneval = {"sha256": "3" * 64, "manifest_sha256": "4" * 64}
    gsm_identity = _quality_identity(config, CACHE_MODE_BF16, initialized, gsm, examples=1319)
    he_identity = _quality_humaneval_identity(
        config, CACHE_MODE_BF16, initialized, humaneval, examples=164
    )
    assert gsm_identity["sampling"]["min_tokens"] == 0
    assert he_identity["sampling"]["min_tokens"] == 0
    # Quality prompts use the instruction-tuned model's own chat template.
    assert gsm_identity["prompt"]["format"] == he_identity["prompt"]["format"] == (
        "chat_template_user_turn"
    )


def test_profile_report_stage_writes_csvs_and_plots_before_quality(tmp_path: Path) -> None:
    config = load_h100_int4_config(CONFIG)
    entries = []
    for index, mode in enumerate((CACHE_MODE_BF16, CACHE_MODE_DIRECT), start=1):
        telemetry_path = tmp_path / f"{mode}.jsonl"
        telemetry_path.write_text("{}\n", encoding="utf-8")
        spec = {"process_id": f"profile-{index}", "stage": "profile", "mode": mode}
        result = {
            "profile_cuda": True,
            "mode": mode,
            "telemetry_path": str(telemetry_path),
            "runtime": {
                "enforce_eager": True,
                "cuda_graph_replay": False,
                "sampling": {
                    "min_tokens": 512,
                    "max_tokens": 1024,
                    "ignore_eos": False,
                    "stop_token_ids": [1, 106, 50],
                },
            },
            "generation": {
                "finalized_output_tokens": 512,
                "telemetry": _telemetry(mode),
            },
        }
        entries.append((spec, result, tmp_path / f"result-{index}.json"))

    report = _write_profile_report(config, tmp_path, entries)

    assert report["stage"] == "profile-report"
    for field in (
        "profile_csv",
        "profile_steps_csv",
        "profile_components_csv",
        "profile_summary_csv",
        "profile_denoise_by_prefix_plot",
        "profile_causal_append_plot",
        "profile_end_to_end_plot",
    ):
        assert Path(str(report[field])).is_file()
        assert len(str(report[f"{field}_sha256"])) == 64


def test_profile_component_ignores_engine_warmups_without_an_active_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DGKV_PROFILE_COMPONENTS", "1")
    with profile_component("kv_attention_total", 0):
        pass


def test_a_csv_reads_back_exactly_as_written(tmp_path: Path) -> None:
    """Aggregation compares the profile report against its own telemetry.

    `csv.DictWriter` terminates rows with CRLF, and `Path.read_text` opens in
    universal-newline mode, which rewrites CRLF to LF on the way in. The
    comparison therefore always failed, and stage 29 of the smoke run of
    2026-09-20 rejected a profile report that was byte-identical to the
    telemetry it came from. Every formal run would have died the same way, at
    the last stage, after hours of GPU time.
    """
    from dgkv.int4_runtime.experiment_worker import _csv_content, _read_csv_text, _write_csv

    rows = [{"layer": 0, "seconds": 0.5}, {"layer": 1, "seconds": 0.25}]
    fields = ["layer", "seconds"]
    path = tmp_path / "profile.csv"
    _write_csv(path, rows, fields)

    written = _csv_content(rows, fields)
    assert "\r\n" in written, "csv.DictWriter is expected to emit CRLF"
    assert _read_csv_text(path) == written
    # The trap itself, so nobody reintroduces it.
    assert path.read_text(encoding="utf-8") != written
