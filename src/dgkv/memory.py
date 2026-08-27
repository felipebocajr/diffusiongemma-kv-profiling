"""Read native tensor-byte reports and render the requested memory composition."""

from __future__ import annotations

import json
from collections.abc import Mapping
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd

from .capture_io import atomic_write_text
from .constants import KV_BYTES_PER_TOKEN_F16, MEMORY_CONTEXTS


class MemoryReportError(ValueError):
    """Raised when a native report cannot prove the requested two-component accounting."""


def _as_nonnegative_int(value: object, field: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise MemoryReportError(f"{field} must be an integer") from error
    if result < 0:
        raise MemoryReportError(f"{field} cannot be negative")
    return result


def load_memory_report(path: Path) -> dict[str, Any]:
    """Load a report emitted by `dgkv-memory` and validate its accounting boundary."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise MemoryReportError("unsupported memory report schema")
    weights = _as_nonnegative_int(data.get("weights_bytes"), "weights_bytes")
    if data.get("weights_source") != "llama_model_size":
        raise MemoryReportError("weights must come from llama_model_size")
    contexts = data.get("contexts")
    if not isinstance(contexts, list) or len(contexts) != len(MEMORY_CONTEXTS):
        raise MemoryReportError("memory report must contain all four contexts")
    observed: set[str] = set()
    for context in contexts:
        if not isinstance(context, Mapping):
            raise MemoryReportError("context record must be an object")
        label = str(context.get("label"))
        tokens = _as_nonnegative_int(context.get("context_tokens"), "context_tokens")
        kv_bytes = _as_nonnegative_int(context.get("kv_cache_bytes"), "kv_cache_bytes")
        if label not in MEMORY_CONTEXTS or tokens != MEMORY_CONTEXTS[label]:
            raise MemoryReportError(f"invalid memory context {label!r}")
        if context.get("kv_cache_source") != "ggml_nbytes":
            raise MemoryReportError("KV cache must be measured with ggml_nbytes")
        if str(context.get("kv_cache_dtype")).upper() != "F16":
            raise MemoryReportError("KV cache must be unquantized F16")
        expected = tokens * KV_BYTES_PER_TOKEN_F16
        if kv_bytes != expected:
            raise MemoryReportError(
                f"{label} reports {kv_bytes} KV bytes; expected actual tensor total {expected}"
            )
        observed.add(label)
    if observed != set(MEMORY_CONTEXTS):
        raise MemoryReportError("memory report context labels are incomplete or duplicated")
    data["weights_bytes"] = weights
    return data


def gib(byte_count: int) -> float:
    return byte_count / (1024**3)


def _wedge_formatter(gibs: list[float]):
    current_index = 0

    def format_wedge(percent: float) -> str:
        nonlocal current_index
        value = f"{gibs[current_index]:.2f} GiB\n{percent:.1f}%"
        current_index += 1
        return value

    return format_wedge


def memory_composition_frame(report: Mapping[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    weights = int(report["weights_bytes"])
    for context in report["contexts"]:
        kv_cache = int(context["kv_cache_bytes"])
        total = weights + kv_cache
        for component, bytes_ in (("Weights", weights), ("KV cache", kv_cache)):
            rows.append(
                {
                    "context_label": context["label"],
                    "context_tokens": int(context["context_tokens"]),
                    "component": component,
                    "bytes": bytes_,
                    "gib": gib(bytes_),
                    "percent": (bytes_ / total * 100.0) if total else 0.0,
                }
            )
    return pd.DataFrame(rows)


def write_memory_composition(report_path: Path, output_root: Path) -> tuple[pd.DataFrame, Path]:
    report = load_memory_report(report_path)
    frame = memory_composition_frame(report)
    destination = Path(output_root) / "results" / "memory_composition.csv"
    buffer = StringIO()
    frame.to_csv(buffer, index=False)
    atomic_write_text(destination, buffer.getvalue())
    return frame, destination


def plot_memory_composition(report_path: Path, output_root: Path) -> Path:
    """Create one horizontal four-donut figure with only the requested component labels."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    report = load_memory_report(report_path)
    weights = int(report["weights_bytes"])
    figure, axes = plt.subplots(1, 4, figsize=(20, 5))
    for axis, context in zip(axes, report["contexts"], strict=True):
        kv_cache = int(context["kv_cache_bytes"])
        values = [weights, kv_cache]
        gibs = [gib(value) for value in values]
        axis.pie(
            values,
            labels=["Weights", "KV cache"],
            autopct=_wedge_formatter(gibs),
            startangle=90,
            wedgeprops={"width": 0.45, "edgecolor": "white"},
        )
        axis.set_title(f"{context['label']} tokens")
        axis.axis("equal")
    figure.suptitle("Model-state memory composition: quantized weights + unquantized KV cache")
    destination = Path(output_root) / "figures" / "model_state_memory_composition.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return destination
