"""CPU-only validation and rendering for baseline-versus-INT4 experiment runs."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping
from io import StringIO
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import pandas as pd

from .capture_io import atomic_write_json, atomic_write_npz, atomic_write_text
from .constants import CACHE_MODES, THROUGHPUT_MEASUREMENT_ORDER


class QuantReportError(ValueError):
    """Raised when GPU output does not prove the fixed comparison protocol."""


def _load_run(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise QuantReportError(f"unsupported run summary schema: {path}")
    mode = str(data.get("cache_mode"))
    if mode not in CACHE_MODES:
        raise QuantReportError(f"unknown cache mode {mode!r}: {path}")
    if data.get("group_size") != 256:
        raise QuantReportError(f"run does not prove group_size=256: {path}")
    tokens = data.get("generated_token_ids")
    if not isinstance(tokens, list) or not all(isinstance(value, int) for value in tokens):
        raise QuantReportError(f"generated_token_ids must be an integer list: {path}")
    generated = int(data.get("generated_tokens", -1))
    if generated != len(tokens):
        raise QuantReportError(f"generated token count does not match token IDs: {path}")
    committed_tokens = int(data.get("committed_tokens", -1))
    committed_groups = int(data.get("committed_groups", -1))
    if committed_tokens <= generated or committed_groups < 0:
        raise QuantReportError(f"invalid committed cache boundary: {path}")
    geometry = data.get("cache_geometry")
    if not isinstance(geometry, list) or len(geometry) != 30:
        raise QuantReportError(f"cache geometry must describe all 30 layers: {path}")
    for layer, record in enumerate(geometry):
        if not isinstance(record, Mapping) or int(record.get("layer_index", -1)) != layer:
            raise QuantReportError(f"cache geometry layer order is invalid: {path}")
        channels = int(record.get("channels", 0))
        if int(record.get("kv_heads", 0)) <= 0 or channels <= 0 or channels % 2:
            raise QuantReportError(f"cache geometry dimensions must be positive and even: {path}")
    if mode == "int4_canvas256" and committed_groups <= 0:
        raise QuantReportError(f"INT4 run does not report committed groups: {path}")
    timings = data.get("timings_seconds")
    required = {"prefill", "refinement_and_commits", "quantization", "total"}
    if not isinstance(timings, Mapping) or not required.issubset(timings):
        raise QuantReportError(f"run summary is missing timing fields: {path}")
    for name in required:
        if float(timings[name]) < 0:
            raise QuantReportError(f"negative timing {name}: {path}")
    if float(timings["total"]) <= 0 or float(timings["refinement_and_commits"]) <= 0:
        raise QuantReportError(f"measured durations must be positive: {path}")
    data["source_path"] = str(path)
    return data


def load_protocol_runs(input_root: Path) -> list[dict[str, Any]]:
    paths = sorted(Path(input_root).glob("runs/*/run_summary.json"))
    runs = [_load_run(path) for path in paths]
    if len(runs) != 8:
        raise QuantReportError("protocol requires exactly two warmups and six measured runs")
    warmups = runs[:2]
    if [(run.get("run_kind"), run["cache_mode"]) for run in warmups] != [
        ("warmup", "standard_f16"),
        ("warmup", "int4_canvas256"),
    ]:
        raise QuantReportError("warmups must be STANDARD_F16 followed by INT4_CANVAS256")
    measured = runs[2:]
    if any(run.get("run_kind") != "measurement" for run in measured):
        raise QuantReportError("the final six runs must be measurements")
    if tuple(run["cache_mode"] for run in measured) != THROUGHPUT_MEASUREMENT_ORDER:
        raise QuantReportError("measurement order must be F16, INT4, INT4, F16, F16, INT4")
    if any(int(run["generated_tokens"]) < 1024 for run in measured):
        raise QuantReportError("measured runs with fewer than 1024 generated tokens are invalid")
    if any(run["cache_geometry"] != runs[0]["cache_geometry"] for run in runs[1:]):
        raise QuantReportError("cache geometry changed between protocol runs")
    if len({int(run["committed_tokens"]) for run in runs}) != 1:
        raise QuantReportError("committed token boundary changed between protocol runs")
    return runs


def _sha256_json(value: object) -> str:
    encoded = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _first_divergence(left: list[int], right: list[int]) -> int | None:
    for index, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return index
    return min(len(left), len(right)) if len(left) != len(right) else None


def build_quality_summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    measured = runs[2:]
    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in measured:
        by_mode[run["cache_mode"]].append(run)
    for mode in CACHE_MODES:
        hashes = {_sha256_json(run["generated_token_ids"]) for run in by_mode[mode]}
        if len(hashes) != 1:
            raise QuantReportError(f"deterministic repetitions disagree within {mode}")
    baseline = by_mode["standard_f16"][0]
    int4 = by_mode["int4_canvas256"][0]
    baseline_tokens = baseline["generated_token_ids"]
    int4_tokens = int4["generated_token_ids"]
    compared = min(len(baseline_tokens), len(int4_tokens))
    matches = sum(a == b for a, b in zip(baseline_tokens, int4_tokens, strict=False))
    baseline_text = str(baseline.get("generated_text", ""))
    int4_text = str(int4.get("generated_text", ""))
    return {
        "schema_version": 1,
        "baseline_mode": "standard_f16",
        "proposed_mode": "int4_canvas256",
        "first_divergence_token_index": _first_divergence(baseline_tokens, int4_tokens),
        "token_agreement": matches / compared if compared else 0.0,
        "baseline_generated_tokens": len(baseline_tokens),
        "int4_generated_tokens": len(int4_tokens),
        "baseline_token_sha256": _sha256_json(baseline_tokens),
        "int4_token_sha256": _sha256_json(int4_tokens),
        "baseline_text_sha256": hashlib.sha256(baseline_text.encode("utf-8")).hexdigest(),
        "int4_text_sha256": hashlib.sha256(int4_text.encode("utf-8")).hexdigest(),
        "text_identical": baseline_text == int4_text,
    }


def throughput_frame(runs: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for run in runs[2:]:
        timings = run["timings_seconds"]
        generated = int(run["generated_tokens"])
        generation_tps = generated / float(timings["refinement_and_commits"])
        end_to_end_tps = generated / float(timings["total"])
        for metric, value in (
            ("generation_tokens_per_second", generation_tps),
            ("end_to_end_tokens_per_second", end_to_end_tps),
        ):
            rows.append(
                {
                    "cache_mode": run["cache_mode"],
                    "run_id": run["run_id"],
                    "metric": metric,
                    "value": value,
                }
            )
    return pd.DataFrame(rows)


def throughput_summary_frame(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (mode, metric), group in frame.groupby(["cache_mode", "metric"], sort=True):
        values = [float(value) for value in group["value"]]
        rows.append(
            {
                "cache_mode": mode,
                "metric": metric,
                "repetitions": len(values),
                "median": median(values),
                "minimum": min(values),
                "maximum": max(values),
            }
        )
    return pd.DataFrame(rows)


def _write_attention_impact(runs: list[dict[str, Any]], results: Path) -> tuple[Path, Path]:
    baseline_dir = Path(runs[0]["source_path"]).parent / "attention"
    int4_dir = Path(runs[1]["source_path"]).parent / "attention"
    names = [
        f"dgkv_{metric}_l{layer}.npy"
        for layer in (14, 29)
        for metric in ("qkt", "attention_probabilities", "attention_output")
    ]
    rows = []
    arrays: dict[str, np.ndarray] = {}
    for name in names:
        baseline_path = baseline_dir / name
        int4_path = int4_dir / name
        if not baseline_path.is_file() or not int4_path.is_file():
            raise QuantReportError(f"missing warmup attention probe {name}")
        baseline = np.load(baseline_path, allow_pickle=False)
        int4 = np.load(int4_path, allow_pickle=False)
        if baseline.shape != int4.shape or baseline.size == 0:
            raise QuantReportError(f"attention probe shape mismatch for {name}")
        difference = int4.astype(np.float64) - baseline.astype(np.float64)
        absolute = np.abs(difference)
        rows.append(
            {
                "probe": name.removesuffix(".npy"),
                "elements": baseline.size,
                "mse": float(np.mean(difference * difference)),
                "mae": float(np.mean(absolute)),
                "max_abs_error": float(np.max(absolute)),
            }
        )
        key = name.removesuffix(".npy")
        arrays[f"standard_f16__{key}"] = baseline
        arrays[f"int4_canvas256__{key}"] = int4
    destination = results / "attention_impact.csv"
    buffer = StringIO()
    pd.DataFrame(rows).to_csv(buffer, index=False)
    atomic_write_text(destination, buffer.getvalue())
    npz_destination = results / "attention_probes.npz"
    atomic_write_npz(npz_destination, arrays)
    return destination, npz_destination


def _plot_throughput(summary: pd.DataFrame, output_root: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    metrics = ("generation_tokens_per_second", "end_to_end_tokens_per_second")
    modes = ("standard_f16", "int4_canvas256")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, metric in zip(axes, metrics, strict=True):
        selected = summary[summary["metric"] == metric].set_index("cache_mode")
        medians = [float(selected.loc[mode, "median"]) for mode in modes]
        lower = [
            float(selected.loc[mode, "median"] - selected.loc[mode, "minimum"])
            for mode in modes
        ]
        upper = [
            float(selected.loc[mode, "maximum"] - selected.loc[mode, "median"])
            for mode in modes
        ]
        axis.bar(modes, medians, yerr=[lower, upper], capsize=5, color=("#4C78A8", "#F58518"))
        axis.set_title(metric.replace("_", " "))
        axis.set_ylabel("tokens/s")
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("DiffusionGemma persistent KV throughput")
    destination = Path(output_root) / "figures" / "throughput_comparison.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return destination


def _write_text_summary(
    quality: Mapping[str, Any], summary: pd.DataFrame, results: Path
) -> Path:
    lines = [
        "DiffusionGemma STANDARD_F16 vs INT4_CANVAS256",
        f"token agreement: {float(quality['token_agreement']):.6f}",
        f"first divergence token index: {quality['first_divergence_token_index']}",
        f"text identical: {quality['text_identical']}",
        "",
        "Throughput (three measured repetitions after excluded warmups):",
    ]
    for record in summary.itertuples(index=False):
        lines.append(
            f"{record.cache_mode} {record.metric}: median={record.median:.6f}, "
            f"min={record.minimum:.6f}, max={record.maximum:.6f} tokens/s"
        )
    lines.extend(
        [
            "",
            "Generation timing includes refinement and online commits.",
            "End-to-end timing includes prefill and generation; model load and artifact I/O are excluded.",
        ]
    )
    destination = results / "experiment_summary.txt"
    atomic_write_text(destination, "\n".join(lines) + "\n")
    return destination


def _write_quantizer_tables(runs: list[dict[str, Any]], results: Path) -> list[Path]:
    int4_warmup = Path(runs[1]["source_path"]).parent
    error_path = int4_warmup / "quant_error.csv"
    scale_path = int4_warmup / "scale_stats.csv"
    if not error_path.is_file() or not scale_path.is_file():
        raise QuantReportError("INT4 correctness warmup is missing error or scale statistics")
    errors = pd.read_csv(error_path)
    scales = pd.read_csv(scale_path)
    error_columns = {
        "group_id",
        "start_offset",
        "valid_length",
        "layer_index",
        "kv_head",
        "tensor",
        "mse",
        "mae",
        "max_abs_error",
    }
    scale_columns = {
        "group_id",
        "start_offset",
        "valid_length",
        "layer_index",
        "kv_head",
        "tensor",
        "channel",
        "scale",
    }
    if set(errors.columns) != error_columns or set(scales.columns) != scale_columns:
        raise QuantReportError("quantizer CSV columns do not match the versioned contract")
    if set(errors["layer_index"]) != set(range(30)) or set(scales["layer_index"]) != set(
        range(30)
    ):
        raise QuantReportError("quantizer statistics must cover all 30 layers")
    if not errors["valid_length"].between(1, 256).all() or not scales[
        "valid_length"
    ].between(1, 256).all():
        raise QuantReportError("quantizer statistics contain an invalid group length")
    numeric_error = errors[["mse", "mae", "max_abs_error"]].to_numpy(dtype=float)
    numeric_scales = scales[["scale"]].to_numpy(dtype=float)
    if not np.isfinite(numeric_error).all() or not np.isfinite(numeric_scales).all():
        raise QuantReportError("quantizer statistics contain NaN or Inf")
    if (numeric_error < 0).any() or (numeric_scales < 0).any():
        raise QuantReportError("quantizer errors and scales must be non-negative")

    group_count = int(runs[1]["committed_groups"])
    committed_tokens = int(runs[1]["committed_tokens"])
    group_metadata = errors[["group_id", "start_offset", "valid_length"]].drop_duplicates()
    if len(group_metadata) != group_count:
        raise QuantReportError("quantizer statistics do not contain one record per committed group")
    group_metadata = group_metadata.sort_values("group_id")
    if group_metadata["group_id"].tolist() != list(range(group_count)):
        raise QuantReportError("quantizer group IDs must be contiguous from zero")
    expected_start = 0
    for record in group_metadata.itertuples(index=False):
        if int(record.start_offset) != expected_start:
            raise QuantReportError("quantizer groups must be contiguous and immutable")
        expected_start += int(record.valid_length)
    if expected_start != committed_tokens:
        raise QuantReportError("quantizer groups do not cover the committed cache boundary")
    scale_metadata = scales[["group_id", "start_offset", "valid_length"]].drop_duplicates()
    if not scale_metadata.sort_values("group_id").reset_index(drop=True).equals(
        group_metadata.reset_index(drop=True)
    ):
        raise QuantReportError("scale metadata must match quantization-error group metadata")

    geometry = {
        int(record["layer_index"]): (int(record["kv_heads"]), int(record["channels"]))
        for record in runs[1]["cache_geometry"]
    }
    expected_keys = {
        (group, layer, head, tensor)
        for group in range(group_count)
        for layer, (heads, _) in geometry.items()
        for head in range(heads)
        for tensor in ("K", "V")
    }
    error_keys = list(
        errors[["group_id", "layer_index", "kv_head", "tensor"]].itertuples(
            index=False, name=None
        )
    )
    if len(error_keys) != len(expected_keys) or set(error_keys) != expected_keys:
        raise QuantReportError("quantization errors must cover every group, layer, head, and K/V")

    scale_groups = scales.groupby(
        ["group_id", "layer_index", "kv_head", "tensor"], sort=False
    )
    if set(scale_groups.groups) != expected_keys:
        raise QuantReportError("scales must cover every quantization-error record")
    for key, rows in scale_groups:
        channels = geometry[int(key[1])][1]
        observed_channels = sorted(int(value) for value in rows["channel"].tolist())
        if observed_channels != list(range(channels)):
            raise QuantReportError("scale rows must cover every channel exactly once")
    error_destination = results / "quantization_error.csv"
    scale_destination = results / "scale_statistics.csv"
    error_buffer = StringIO()
    errors.to_csv(error_buffer, index=False)
    atomic_write_text(error_destination, error_buffer.getvalue())
    scale_buffer = StringIO()
    scales.to_csv(scale_buffer, index=False)
    atomic_write_text(scale_destination, scale_buffer.getvalue())
    return [error_destination, scale_destination]


def write_quant_report(input_root: Path, output_root: Path) -> list[Path]:
    """Validate the fixed protocol and render reports without loading a model or GPU."""
    runs = load_protocol_runs(input_root)
    output_root = Path(output_root)
    results = output_root / "results"
    results.mkdir(parents=True, exist_ok=True)
    quality_path = results / "quality_comparison.json"
    quality = build_quality_summary(runs)
    atomic_write_json(quality_path, quality)

    detail = throughput_frame(runs)
    summary = throughput_summary_frame(detail)
    detail_path = results / "throughput_runs.csv"
    summary_path = results / "throughput_summary.csv"
    detail_buffer = StringIO()
    detail.to_csv(detail_buffer, index=False)
    atomic_write_text(detail_path, detail_buffer.getvalue())
    summary_buffer = StringIO()
    summary.to_csv(summary_buffer, index=False)
    atomic_write_text(summary_path, summary_buffer.getvalue())

    timing_rows = []
    for run in runs[2:]:
        timing_rows.append({"cache_mode": run["cache_mode"], "run_id": run["run_id"], **run["timings_seconds"]})
    timing_path = results / "timings.csv"
    timing_buffer = StringIO()
    pd.DataFrame(timing_rows).to_csv(timing_buffer, index=False)
    atomic_write_text(timing_path, timing_buffer.getvalue())
    attention_path, attention_npz_path = _write_attention_impact(runs, results)
    quantizer_paths = _write_quantizer_tables(runs, results)
    throughput_figure = _plot_throughput(summary, output_root)
    text_summary = _write_text_summary(quality, summary, results)
    return [
        quality_path,
        detail_path,
        summary_path,
        timing_path,
        attention_path,
        attention_npz_path,
        *quantizer_paths,
        throughput_figure,
        text_summary,
    ]
