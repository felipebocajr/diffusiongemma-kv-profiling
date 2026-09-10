"""Read native tensor-byte reports and render the requested memory composition."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd

from .capture_io import atomic_write_text
from .constants import (
    F16_BASELINE_SHA256,
    INT4_GROUP_METADATA_BYTES,
    INT4_TOKEN_METADATA_BYTES,
    INT4_UNPACK_METADATA_BYTES,
    KV_BYTES_PER_TOKEN_F16,
    MEMORY_CONTEXTS,
    QUANT_GROUP_SIZE,
)


class MemoryReportError(ValueError):
    """Raised when a native report cannot prove the requested tensor accounting."""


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


def verify_f16_baseline(path: Path) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != F16_BASELINE_SHA256:
        raise MemoryReportError(
            f"F16 baseline SHA-256 mismatch: expected {F16_BASELINE_SHA256}, got {actual}"
        )
    return load_memory_report(path)


def load_int4_memory_report(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 2 or data.get("cache_mode") != "int4_canvas256":
        raise MemoryReportError("expected an INT4_CANVAS256 schema-v2 memory report")
    if data.get("weights_source") != "llama_model_size":
        raise MemoryReportError("weights must come from llama_model_size")
    weights = _as_nonnegative_int(data.get("weights_bytes"), "weights_bytes")
    contexts = data.get("contexts")
    if not isinstance(contexts, list) or len(contexts) != len(MEMORY_CONTEXTS):
        raise MemoryReportError("INT4 memory report must contain all four contexts")
    observed: set[str] = set()
    for context in contexts:
        if not isinstance(context, Mapping):
            raise MemoryReportError("context record must be an object")
        label = str(context.get("label"))
        tokens = _as_nonnegative_int(context.get("context_tokens"), "context_tokens")
        if label not in MEMORY_CONTEXTS or tokens != MEMORY_CONTEXTS[label]:
            raise MemoryReportError(f"invalid memory context {label!r}")
        if context.get("kv_cache_source") != "ggml_nbytes":
            raise MemoryReportError("every INT4 cache component must come from ggml_nbytes")
        if context.get("kv_cache_dtype") != "INT4_CANVAS256":
            raise MemoryReportError("KV cache must use INT4_CANVAS256")
        if int(context.get("group_size", -1)) != QUANT_GROUP_SIZE:
            raise MemoryReportError("INT4 group size must be exactly 256")
        groups = (tokens + QUANT_GROUP_SIZE - 1) // QUANT_GROUP_SIZE
        if int(context.get("group_capacity", -1)) != groups:
            raise MemoryReportError(f"{label} has invalid group capacity")
        payload = _as_nonnegative_int(context.get("payload_int4_bytes"), "payload_int4_bytes")
        k_scales = _as_nonnegative_int(context.get("k_scales_bytes"), "k_scales_bytes")
        v_scales = _as_nonnegative_int(context.get("v_scales_bytes"), "v_scales_bytes")
        metadata = _as_nonnegative_int(context.get("metadata_bytes"), "metadata_bytes")
        total = _as_nonnegative_int(context.get("kv_cache_bytes"), "kv_cache_bytes")
        model_state = _as_nonnegative_int(context.get("model_state_bytes"), "model_state_bytes")
        if total != payload + k_scales + v_scales + metadata:
            raise MemoryReportError(f"{label} INT4 components do not sum exactly to KV total")
        expected_payload = tokens * KV_BYTES_PER_TOKEN_F16 // 4
        expected_scale_each = groups * KV_BYTES_PER_TOKEN_F16 // 2
        if payload != expected_payload:
            raise MemoryReportError(f"{label} packed payload is not two values per byte")
        if k_scales != expected_scale_each or v_scales != expected_scale_each:
            raise MemoryReportError(f"{label} per-channel K/V scale allocation is invalid")
        expected_metadata = (
            groups * INT4_GROUP_METADATA_BYTES
            + tokens * INT4_TOKEN_METADATA_BYTES
            + INT4_UNPACK_METADATA_BYTES
        )
        if metadata != expected_metadata:
            raise MemoryReportError(f"{label} INT4 read-path metadata allocation is invalid")
        if model_state != weights + total:
            raise MemoryReportError(f"{label} model state must equal weights plus INT4 KV")
        observed.add(label)
    if observed != set(MEMORY_CONTEXTS):
        raise MemoryReportError("INT4 context labels are incomplete or duplicated")
    data["weights_bytes"] = weights
    return data


def write_int4_memory_comparison(
    int4_report_path: Path,
    f16_report_path: Path,
    output_root: Path,
) -> tuple[pd.DataFrame, Path]:
    int4 = load_int4_memory_report(int4_report_path)
    f16 = verify_f16_baseline(f16_report_path)
    if int4["weights_bytes"] != f16["weights_bytes"]:
        raise MemoryReportError("INT4 and archived F16 reports must use identical model weights")
    f16_by_label = {record["label"]: record for record in f16["contexts"]}
    rows = []
    for record in int4["contexts"]:
        f16_bytes = int(f16_by_label[record["label"]]["kv_cache_bytes"])
        int4_bytes = int(record["kv_cache_bytes"])
        saved = f16_bytes - int4_bytes
        f16_model_state = int(f16["weights_bytes"]) + f16_bytes
        int4_model_state = int(int4["weights_bytes"]) + int4_bytes
        rows.append(
            {
                "context_label": record["label"],
                "context_tokens": int(record["context_tokens"]),
                "weights_bytes": int(int4["weights_bytes"]),
                "f16_kv_bytes": f16_bytes,
                "int4_payload_bytes": int(record["payload_int4_bytes"]),
                "int4_k_scales_bytes": int(record["k_scales_bytes"]),
                "int4_v_scales_bytes": int(record["v_scales_bytes"]),
                "int4_metadata_bytes": int(record["metadata_bytes"]),
                "int4_kv_bytes": int4_bytes,
                "f16_model_state_bytes": f16_model_state,
                "int4_model_state_bytes": int4_model_state,
                "saved_bytes": saved,
                "saved_gib": gib(saved),
                "reduction_percent": saved / f16_bytes * 100.0,
                "model_state_reduction_percent": saved / f16_model_state * 100.0,
            }
        )
    frame = pd.DataFrame(rows)
    destination = Path(output_root) / "results" / "memory_int4_vs_f16.csv"
    buffer = StringIO()
    frame.to_csv(buffer, index=False)
    atomic_write_text(destination, buffer.getvalue())
    return frame, destination


def plot_int4_memory_comparison(
    int4_report_path: Path,
    f16_report_path: Path,
    output_root: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    frame, _ = write_int4_memory_comparison(int4_report_path, f16_report_path, output_root)
    x = range(len(frame))
    figure, axis = plt.subplots(figsize=(10, 5.5))
    axis.bar([value - 0.2 for value in x], frame["f16_kv_bytes"] / (1024**3), 0.4, label="F16 KV")
    axis.bar([value + 0.2 for value in x], frame["int4_payload_bytes"] / (1024**3), 0.4, label="INT4 payload")
    axis.bar(
        [value + 0.2 for value in x],
        (frame["int4_k_scales_bytes"] + frame["int4_v_scales_bytes"] + frame["int4_metadata_bytes"]) / (1024**3),
        0.4,
        bottom=frame["int4_payload_bytes"] / (1024**3),
        label="Scales + metadata",
    )
    axis.set_xticks(list(x), frame["context_label"])
    axis.set_ylabel("GiB")
    axis.set_title("Persistent KV allocation: archived F16 vs INT4_CANVAS256")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    destination = Path(output_root) / "figures" / "memory_int4_vs_f16.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return destination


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
