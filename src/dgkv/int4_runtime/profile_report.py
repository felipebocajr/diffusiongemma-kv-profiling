"""Validation, tabulation, and plots for schema-2 CUDA Event profiles."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dgkv.int4_runtime.layout import CACHE_MODE_BF16, CACHE_MODE_DIRECT

PROFILE_PHASES = ("prefill", "denoise", "causal_append")
RAW_COMPONENTS = frozenset(
    {
        "kv_attention_total",
        "current_rope",
        "current_fa4",
        "packed_prefix_attention",
        "attention_merge",
        "int4_writer_kernel",
    }
)
INT4_DETAIL_COMPONENTS = frozenset(RAW_COMPONENTS - {"kv_attention_total"})


class ProfileReportError(ValueError):
    """Raised when diagnostic telemetry cannot support a profile claim."""


def _nonnegative(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ProfileReportError(f"{label} must be a finite non-negative number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ProfileReportError(f"{label} must be a finite non-negative number") from error
    if not math.isfinite(number) or number < 0:
        raise ProfileReportError(f"{label} must be a finite non-negative number")
    return number


def _integer(value: object, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ProfileReportError(f"{label} must be an integer >= {minimum}")
    return value


def _close(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=2e-4, abs_tol=2e-6)


def build_profile_tables(
    *,
    process_id: str,
    mode: str,
    telemetry_path: Path,
    telemetry: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate one request and return legacy, step, and component rows."""
    if mode not in (CACHE_MODE_BF16, CACHE_MODE_DIRECT):
        raise ProfileReportError(f"unsupported profile mode: {mode}")
    if telemetry.get("schema_version") != 2:
        raise ProfileReportError("diagnostic profile requires telemetry schema 2")
    if telemetry.get("profile_cuda") is not True:
        raise ProfileReportError("diagnostic profile requires CUDA Event telemetry")
    raw_steps = telemetry.get("steps")
    raw_components = telemetry.get("component_profile")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ProfileReportError("schema-2 telemetry has no step records")
    if not isinstance(raw_components, list):
        raise ProfileReportError("schema-2 telemetry has no component records")

    expected_count = sum(
        _integer(telemetry.get(field), field)
        for field in ("prefill_forwards", "denoising_forwards", "causal_encoder_forwards")
    )
    if len(raw_steps) != expected_count:
        raise ProfileReportError(
            f"step record count {len(raw_steps)} differs from forward count {expected_count}"
        )

    step_rows: list[dict[str, Any]] = []
    prior_prefix = 0
    finalized_total = 0
    phase_seconds: dict[str, float] = defaultdict(float)
    for expected_index, raw in enumerate(raw_steps):
        if not isinstance(raw, Mapping):
            raise ProfileReportError(f"step {expected_index} must be an object")
        step_index = _integer(raw.get("step_index"), f"step {expected_index}.step_index")
        if step_index != expected_index:
            raise ProfileReportError("step indices must be contiguous and zero-based")
        phase = raw.get("phase")
        if phase not in PROFILE_PHASES:
            raise ProfileReportError(f"step {step_index} has an invalid phase")
        canvas_index = _integer(raw.get("canvas_index"), f"step {step_index}.canvas_index")
        step_in_canvas = _integer(
            raw.get("step_in_canvas"), f"step {step_index}.step_in_canvas"
        )
        query_tokens = _integer(
            raw.get("query_tokens"), f"step {step_index}.query_tokens", minimum=1
        )
        finalized_tokens = _integer(
            raw.get("finalized_tokens"), f"step {step_index}.finalized_tokens"
        )
        prefix_before = _integer(
            raw.get("prefix_tokens_before"), f"step {step_index}.prefix_tokens_before"
        )
        prefix_after = _integer(
            raw.get("prefix_tokens_after"), f"step {step_index}.prefix_tokens_after"
        )
        if prefix_before != prior_prefix or prefix_after < prefix_before:
            raise ProfileReportError("step prefixes must be monotonic and contiguous")
        if phase == "causal_append":
            if prefix_after - prefix_before != finalized_tokens or finalized_tokens <= 0:
                raise ProfileReportError("causal append must advance by its finalized token count")
            finalized_total += finalized_tokens
        elif finalized_tokens != 0:
            raise ProfileReportError(f"{phase} step cannot finalize output tokens")
        cuda_seconds = _nonnegative(raw.get("cuda_seconds"), f"step {step_index}.cuda_seconds")
        phase_seconds[str(phase)] += cuda_seconds
        prior_prefix = prefix_after
        step_rows.append(
            {
                "process_id": process_id,
                "mode": mode,
                "step_index": step_index,
                "phase": phase,
                "canvas_index": canvas_index,
                "step_in_canvas": step_in_canvas,
                "query_tokens": query_tokens,
                "finalized_tokens": finalized_tokens,
                "prefix_tokens_before": prefix_before,
                "prefix_tokens_after": prefix_after,
                "cuda_ms": cuda_seconds * 1000.0,
            }
        )
    if finalized_total != _integer(telemetry.get("finalized_tokens"), "finalized_tokens"):
        raise ProfileReportError("step finalized-token sum differs from request telemetry")
    phase_field = {
        "prefill": "prefill_cuda_seconds",
        "denoise": "denoise_cuda_seconds",
        "causal_append": "causal_append_cuda_seconds",
    }
    for phase, field in phase_field.items():
        expected = _nonnegative(telemetry.get(field), field)
        if not _close(phase_seconds[phase], expected):
            raise ProfileReportError(f"{phase} step CUDA sum differs from {field}")

    by_step_component: dict[tuple[int, str], float] = defaultdict(float)
    counts: dict[tuple[int, str], int] = defaultdict(int)
    for record_index, raw in enumerate(raw_components):
        if not isinstance(raw, Mapping):
            raise ProfileReportError(f"component record {record_index} must be an object")
        step_index = _integer(raw.get("step_index"), f"component {record_index}.step_index")
        if step_index >= len(step_rows):
            raise ProfileReportError("component record references an unknown step")
        layer_index = _integer(
            raw.get("layer_index"), f"component {record_index}.layer_index"
        )
        if layer_index >= 30:
            raise ProfileReportError("component record references an invalid layer")
        component = raw.get("component")
        if component not in RAW_COMPONENTS:
            raise ProfileReportError(f"unknown profile component: {component!r}")
        if mode == CACHE_MODE_BF16 and component in INT4_DETAIL_COMPONENTS:
            raise ProfileReportError("KV_BF16 telemetry contains an INT4-only component")
        seconds = _nonnegative(
            raw.get("cuda_seconds"), f"component {record_index}.cuda_seconds"
        )
        key = (step_index, str(component))
        by_step_component[key] += seconds
        counts[key] += 1

    component_rows: list[dict[str, Any]] = []
    for step in step_rows:
        step_index = int(step["step_index"])
        outer = by_step_component.get((step_index, "kv_attention_total"))
        if outer is None or counts[(step_index, "kv_attention_total")] != 30:
            raise ProfileReportError("every profiled step must contain 30 attention totals")
        step_seconds = float(step["cuda_ms"]) / 1000.0
        tolerance = max(5e-5, step_seconds * 0.02)
        if outer > step_seconds + tolerance:
            raise ProfileReportError("attention total exceeds the enclosing step")
        rows_for_step = [("kv_attention_total", outer)]
        if mode == CACHE_MODE_DIRECT:
            child_total = 0.0
            for component in sorted(INT4_DETAIL_COMPONENTS):
                key = (step_index, component)
                if counts[key] != 30:
                    raise ProfileReportError(
                        f"INT4 step {step_index} must contain 30 {component} records"
                    )
                seconds = by_step_component[key]
                child_total += seconds
                display = component
                if component == "int4_writer_kernel":
                    display = (
                        "masked_writer_launch"
                        if step["phase"] == "denoise"
                        else "scale_quantize_pack_store"
                    )
                rows_for_step.append((display, seconds))
            if child_total > outer + max(5e-5, outer * 0.02):
                raise ProfileReportError("INT4 detail components exceed attention total")
        rows_for_step.append(("step_other", max(0.0, step_seconds - outer)))
        for component, seconds in rows_for_step:
            component_rows.append(
                {
                    **{key: step[key] for key in step if key != "cuda_ms"},
                    "component": component,
                    "cuda_ms": seconds * 1000.0,
                }
            )

    legacy = {
        "process_id": process_id,
        "mode": mode,
        "telemetry_path": str(telemetry_path),
        **{field: telemetry[field] for field in phase_field.values()},
    }
    return legacy, step_rows, component_rows


def summarize_profile_components(
    component_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str, int, str], list[float]] = defaultdict(list)
    for row in component_rows:
        key = (
            str(row["mode"]),
            str(row["phase"]),
            int(row["prefix_tokens_before"]),
            str(row["component"]),
        )
        buckets[key].append(float(row["cuda_ms"]))
    result = []
    for (mode, phase, prefix, component), values in sorted(buckets.items()):
        result.append(
            {
                "mode": mode,
                "phase": phase,
                "prefix_tokens_before": prefix,
                "component": component,
                "step_count": len(values),
                "total_cuda_ms": sum(values),
                "mean_cuda_ms": statistics.fmean(values),
                "median_cuda_ms": statistics.median(values),
            }
        )
    return result


def write_profile_plots(
    *,
    output_dir: Path,
    step_rows: Sequence[Mapping[str, Any]],
    component_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Path]:
    """Render deterministic diagnostic PNGs from already validated tables."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "denoise_by_prefix": output_dir / "profile_denoise_by_prefix.png",
        "causal_append": output_dir / "profile_causal_append.png",
        "end_to_end": output_dir / "profile_end_to_end.png",
    }

    fig, ax = plt.subplots(figsize=(8, 4.5))
    denoise: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for row in component_rows:
        if row["phase"] == "denoise":
            denoise[
                (
                    str(row["mode"]),
                    str(row["component"]),
                    int(row["prefix_tokens_before"]),
                )
            ].append(float(row["cuda_ms"]))
    for mode in (CACHE_MODE_BF16, CACHE_MODE_DIRECT):
        components = sorted(
            component
            for bucket_mode, component, _ in denoise
            if bucket_mode == mode
        )
        for component in dict.fromkeys(components):
            points = sorted(
                (prefix, statistics.fmean(values))
                for (bucket_mode, bucket_component, prefix), values in denoise.items()
                if bucket_mode == mode and bucket_component == component
            )
            ax.plot(
                [p[0] for p in points],
                [p[1] for p in points],
                marker="o",
                label=f"{mode}: {component}",
            )
    ax.set(xlabel="Committed prefix tokens", ylabel="Mean CUDA time / denoise step (ms)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(paths["denoise_by_prefix"], dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    append_totals: dict[tuple[str, str], float] = defaultdict(float)
    for row in component_rows:
        if row["phase"] == "causal_append":
            append_totals[(str(row["mode"]), str(row["component"]))] += float(
                row["cuda_ms"]
            )
    labels = [f"{mode}\n{component}" for mode, component in sorted(append_totals)]
    ax.bar(
        labels,
        [append_totals[key] for key in sorted(append_totals)],
    )
    ax.set(ylabel="Causal-append component CUDA time (ms)")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(paths["causal_append"], dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    phase_totals: dict[tuple[str, str], float] = defaultdict(float)
    for row in step_rows:
        phase_totals[(str(row["mode"]), str(row["phase"]))] += float(row["cuda_ms"])
    modes = [CACHE_MODE_BF16, CACHE_MODE_DIRECT]
    bottom = [0.0, 0.0]
    for phase in PROFILE_PHASES:
        values = [phase_totals[(mode, phase)] for mode in modes]
        ax.bar(modes, values, bottom=bottom, label=phase)
        bottom = [left + value for left, value in zip(bottom, values, strict=True)]
    ax.set(ylabel="Total request CUDA time (ms)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(paths["end_to_end"], dpi=160)
    plt.close(fig)
    return paths
