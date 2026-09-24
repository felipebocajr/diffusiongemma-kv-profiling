"""Attribute a torch-profiler trace of denoise steps to report components.

``scripts/profile_kernels.py`` captures, per cache mode, a Chrome trace of ten
denoise steps plus ``frame_map.json`` and ``capture.json``.  This reads them
on CPU and answers what the DiffusionGemma technical report's per-step GPU
breakdown answers: how many milliseconds of kernel time each component spends
in one 256-token denoise step.

Every GPU activity is linked, through its ``correlation`` id, to the CUDA
runtime or driver call that launched it.  The Python frames open on the
launching thread at that moment form its stack, and the innermost component
frame decides its category.  ``frame_map.json`` turns a frame's
``file(line): function`` into its class, from the sources the image ran.

Kernel time is not step time.  In eager mode the GPU also waits between
launches, so the report also compares the kernel-busy time -- the union of
kernel intervals -- with the unprofiled CUDA-event time of the same steps of
the reference generation.  The profiled generation's own timeline is not used
for that, because the profiler slows the launching thread.

Diagnostic only, never a result.

    python3 -m dgkv.int4_runtime.kernel_profile <kernel-profile-dir> [--markdown out.md]
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# One 256-token denoise step of DiffusionGemma, from the technical report.
REPORT_STEP_MS = {
    "MoE experts": 4.66,
    "Sampling": 3.06,
    "Attention": 1.84,
    "Shared expert": 1.12,
    "Attention output projection": 1.06,
    "FFN norm + route": 0.64,
    "Other": 0.25,
}
REPORT_TOTAL_MS = 12.63

# Our category -> the report category it is compared with (None: the report
# breakdown names no such component).
CATEGORY_REPORT = {
    "moe_experts": "MoE experts",
    "sampling": "Sampling",
    "logits_lm_head": "Sampling",
    "attention_core": "Attention",
    "shared_expert": "Shared expert",
    "attn_output_proj": "Attention output projection",
    "router": "FFN norm + route",
    "ffn_norms": "FFN norm + route",
    "attn_qkv_proj": None,
    "attn_norms": None,
    "layer_norms": None,
    "layer_other": "Other",
    "per_layer_input": "Other",
    "self_conditioning": "Other",
    "model_other": "Other",
    "model_state": "Other",
    "runner": "Other",
    "unattributed": None,
}
CATEGORY_NOTES = {
    "attention_core": "attention backend, RoPE, cache writes",
    "attn_qkv_proj": "fused QKV projection; the report names no bar for it",
    "attn_norms": "q/k/v norms inside attention",
    "layer_norms": "input and post-attention layer norms",
    "ffn_norms": "pre/post feed-forward norms",
    "layer_other": "residual adds and layer scalars",
    "logits_lm_head": "lm_head, logit soft-capping",
    "model_other": "embedding, final norm, other model code",
    "model_state": "DiffusionGemma input preparation",
    "runner": "model-runner bookkeeping",
}

# Innermost frame owner -> category.  Gemma4Attention and Gemma4DecoderLayer
# are resolved by the parts (linears, norms) inside them.
COMPONENT_CATEGORY = {
    "DGKVInt4Impl": "attention_core",
    "FlashAttentionImpl": "attention_core",
    "Gemma4Router": "router",
    "Gemma4MoE": "moe_experts",
    "Gemma4MLP": "shared_expert",
    "DiffusionSampler": "sampling",
    "_compiled_sample_step": "sampling",
    "_compute_num_rejected": "sampling",
    "_softcap_logits": "logits_lm_head",
    "LogitsProcessor": "logits_lm_head",
    "DiffusionGemmaSelfConditioning": "self_conditioning",
    "Gemma4Model": "model_other",
    "GPUModelRunner": "runner",
    "Gemma4Attention": None,
    "Gemma4DecoderLayer": None,
    "DiffusionGemmaForConditionalGeneration": None,
    "DiffusionGemmaModelState": None,
}
ATTENTION_IMPLS = frozenset({"DGKVInt4Impl", "FlashAttentionImpl"})
LINEAR_OWNERS = frozenset(
    {
        "LinearBase",
        "ReplicatedLinear",
        "ColumnParallelLinear",
        "MergedColumnParallelLinear",
        "QKVParallelLinear",
        "RowParallelLinear",
    }
)
NORM_OWNERS = frozenset({"RMSNorm"})
# The first two RMSNorm calls of a decoder layer are its input and
# post-attention norms; the rest belong to the feed-forward block.
ATTENTION_SIDE_LAYER_NORMS = 2

GPU_CATEGORIES = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})
LAUNCH_CATEGORIES = frozenset({"cuda_runtime", "cuda_driver"})
# Host calls that wait for the GPU.  In eager mode each one leaves the GPU idle
# until the host has queued the next kernels.
SYNC_CALLS = frozenset(
    {"cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "cudaMemcpy"}
)
SHAPE_OPS = frozenset({"aten::linear", "aten::mm", "aten::addmm", "aten::matmul"})
STEP_ANNOTATION = re.compile(r"^execute_context_\d+\(\d+\)_generation_\d+\(\d+\)$")
PROFILER_STEP = re.compile(r"^ProfilerStep#\d+$")
PYTHON_FRAME = re.compile(r"^(?P<file>.*)\((?P<line>\d+)\): (?P<function>.+)$")
MODULE_FRAME = re.compile(r"^nn\.Module: (?P<cls>[A-Za-z_][A-Za-z0-9_]*?)(?:_\d+)?$")
# How far a recorded line may sit below ``co_firstlineno`` (decorators).
MAX_DEF_LINE_OFFSET = 30
UNATTRIBUTED_BUDGET = 0.05
TOP_KERNELS = 20


class KernelProfileError(RuntimeError):
    pass


@dataclass(frozen=True)
class Frame:
    """One open host event that matters for attribution."""

    kind: str  # "frame", "step", or "op"
    owner: str
    function: str
    event_id: int
    ts: float
    dims: Any = None


@dataclass
class Activity:
    name: str
    ts: float
    dur: float
    launch_ts: float | None
    chain: tuple[Frame, ...]
    category: str = "unattributed"


def _path_tail(path: str, parts: int = 3) -> tuple[str, ...]:
    return tuple(path.replace("\\", "/").split("/")[-parts:])


class FrameIndex:
    """Resolve profiler frame names to the classes that define them."""

    def __init__(self, frame_map: Mapping[str, Any]) -> None:
        self._by_function: dict[str, list[tuple[tuple[str, ...], int, str]]] = defaultdict(list)
        self.owners: set[str] = set()
        for entry in frame_map.get("frames", []):
            self._by_function[str(entry["function"])].append(
                (_path_tail(str(entry["file"])), int(entry["line"]), str(entry["owner"]))
            )
            self.owners.add(str(entry["owner"]))
        for entries in self._by_function.values():
            entries.sort(key=lambda item: item[1])
        self._cache: dict[str, tuple[str, str] | None] = {}

    def resolve(self, name: str) -> tuple[str, str] | None:
        if name in self._cache:
            return self._cache[name]
        resolved = self._resolve(name)
        self._cache[name] = resolved
        return resolved

    def _resolve(self, name: str) -> tuple[str, str] | None:
        module = MODULE_FRAME.match(name)
        if module:
            cls = module.group("cls")
            return (cls, "__call__") if cls in self.owners else None
        match = PYTHON_FRAME.match(name)
        if not match:
            return None
        function = match.group("function")
        line = int(match.group("line"))
        tail = _path_tail(match.group("file"))
        best = None
        for entry_tail, entry_line, owner in self._by_function.get(function, ()):
            if entry_tail != tail or entry_line > line:
                continue
            if line - entry_line <= MAX_DEF_LINE_OFFSET:
                best = (owner, function)
        return best


def load_trace(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    events = payload.get("traceEvents") if isinstance(payload, dict) else payload
    if not isinstance(events, list):
        raise KernelProfileError(f"{path} has no traceEvents list")
    return events


def _host_frame(event: Mapping[str, Any], index: FrameIndex, event_id: int) -> Frame | None:
    category = event.get("cat")
    name = str(event.get("name", ""))
    ts = float(event["ts"])
    if category == "python_function":
        resolved = index.resolve(name)
        if resolved is None:
            return None
        return Frame("frame", resolved[0], resolved[1], event_id, ts)
    if STEP_ANNOTATION.match(name) or PROFILER_STEP.match(name):
        return Frame("step", name, name, event_id, ts)
    if category == "cpu_op" and name in SHAPE_OPS:
        dims = (event.get("args") or {}).get("Input Dims")
        if dims:
            return Frame("op", name, name, event_id, ts, dims)
    return None


def _link(
    events: Sequence[Mapping[str, Any]], index: FrameIndex
) -> tuple[list[Activity], list[Activity]]:
    """GPU activities and host synchronizations, each with its open frames."""
    host: dict[tuple[Any, Any], list[tuple[float, float, Frame]]] = defaultdict(list)
    launches: dict[Any, tuple[tuple[Any, Any], float]] = {}
    gpu = []
    syncs: list[Activity] = []
    points: dict[tuple[Any, Any], list[tuple[float, int, list[Activity]]]] = defaultdict(list)
    for event_id, event in enumerate(events):
        if event.get("ph") != "X" or "ts" not in event:
            continue
        category = event.get("cat")
        if category in GPU_CATEGORIES:
            gpu.append(event)
            continue
        thread = (event.get("pid"), event.get("tid"))
        if category in LAUNCH_CATEGORIES:
            if event.get("name") in SYNC_CALLS:
                ts = float(event["ts"])
                points[thread].append((ts, len(syncs), syncs))
                syncs.append(
                    Activity(str(event["name"]), ts, float(event.get("dur", 0.0)), ts, ())
                )
            correlation = (event.get("args") or {}).get("correlation")
            if correlation is not None:
                launches[correlation] = (thread, float(event["ts"]))
            continue
        frame = _host_frame(event, index, event_id)
        if frame is not None:
            start = float(event["ts"])
            host[thread].append((start, start + float(event.get("dur", 0.0)), frame))

    activities: list[Activity] = []
    for event in gpu:
        correlation = (event.get("args") or {}).get("correlation")
        launch = launches.get(correlation)
        activity = Activity(
            name=str(event.get("name", "")),
            ts=float(event["ts"]),
            dur=float(event.get("dur", 0.0)),
            launch_ts=launch[1] if launch else None,
            chain=(),
        )
        if launch:
            points[launch[0]].append((launch[1], len(activities), activities))
        activities.append(activity)

    for thread, thread_points in points.items():
        intervals = sorted(host.get(thread, ()), key=lambda item: (item[0], -item[1]))
        thread_points.sort(key=lambda item: (item[0], item[1]))
        stack: list[tuple[float, Frame]] = []
        position = 0
        for ts, item_index, items in thread_points:
            while position < len(intervals) and intervals[position][0] <= ts:
                start, end, frame = intervals[position]
                while stack and stack[-1][0] <= start:
                    stack.pop()
                stack.append((end, frame))
                position += 1
            while stack and stack[-1][0] <= ts:
                stack.pop()
            items[item_index].chain = tuple(frame for end, frame in stack if end > ts)
    return activities, syncs


def link_activities(events: Sequence[Mapping[str, Any]], index: FrameIndex) -> list[Activity]:
    """Each GPU activity with the host frames open when it was launched."""
    return _link(events, index)[0]


def _innermost_op_dims(chain: Sequence[Frame], after: int) -> Any:
    for frame in reversed(chain[after:]):
        if frame.kind == "op":
            return frame.dims
    return None


def classify(activities: Iterable[Activity], hidden_size: int | None) -> None:
    """Set each activity's category from its innermost component frame."""
    # Linear calls inside one attention call, and norm calls inside one
    # decoder layer, are told apart by their order in that call.
    attention_linears: dict[int, dict[int, float]] = defaultdict(dict)
    layer_norms: dict[int, dict[int, float]] = defaultdict(dict)
    pending_linear: list[tuple[Activity, int, int, Any]] = []
    pending_norm: list[tuple[Activity, int, int]] = []

    for activity in activities:
        frames = [frame for frame in activity.chain if frame.kind == "frame"]
        if not frames:
            activity.category = "unattributed"
            continue
        if any(frame.owner in ATTENTION_IMPLS for frame in frames):
            activity.category = "attention_core"
            continue
        component = None
        for position in range(len(frames) - 1, -1, -1):
            if frames[position].owner in COMPONENT_CATEGORY:
                component = position
                break
        if component is None:
            activity.category = "model_other"
            continue
        owner = frames[component].owner
        function = frames[component].function
        parts = frames[component + 1 :]
        linear = next((frame for frame in parts if frame.owner in LINEAR_OWNERS), None)
        norm = next((frame for frame in parts if frame.owner in NORM_OWNERS), None)
        if owner == "Gemma4Attention":
            if linear is not None:
                attention_id = frames[component].event_id
                attention_linears[attention_id].setdefault(linear.event_id, linear.ts)
                chain_position = activity.chain.index(linear)
                dims = _innermost_op_dims(activity.chain, chain_position)
                pending_linear.append((activity, attention_id, linear.event_id, dims))
            elif norm is not None:
                activity.category = "attn_norms"
            else:
                activity.category = "attention_core"
        elif owner == "Gemma4DecoderLayer":
            if norm is not None:
                layer_id = frames[component].event_id
                layer_norms[layer_id].setdefault(norm.event_id, norm.ts)
                pending_norm.append((activity, layer_id, norm.event_id))
            elif linear is not None:
                activity.category = "per_layer_input"
            else:
                activity.category = "layer_other"
        elif owner == "DiffusionGemmaForConditionalGeneration":
            activity.category = {
                "compute_logits": "logits_lm_head",
                "compute_self_conditioning": "self_conditioning",
            }.get(function, "model_other")
        elif owner == "DiffusionGemmaModelState":
            activity.category = (
                "self_conditioning" if function == "_apply_self_conditioning" else "model_state"
            )
        else:
            activity.category = COMPONENT_CATEGORY[owner] or "model_other"

    for activity, attention_id, linear_id, dims in pending_linear:
        order = sorted(attention_linears[attention_id], key=attention_linears[attention_id].get)
        if len(order) >= 2 and linear_id in (order[0], order[-1]):
            activity.category = "attn_qkv_proj" if linear_id == order[0] else "attn_output_proj"
            continue
        # One linear seen in this call: decide by the reduction dimension.
        reduction = None
        if dims and isinstance(dims[0], list) and dims[0]:
            reduction = dims[0][-1]
        if hidden_size is not None and reduction == hidden_size:
            activity.category = "attn_qkv_proj"
        elif hidden_size is not None and reduction is not None:
            activity.category = "attn_output_proj"
        else:
            activity.category = "attention_core"

    for activity, layer_id, norm_id in pending_norm:
        order = sorted(layer_norms[layer_id], key=layer_norms[layer_id].get)
        activity.category = (
            "layer_norms" if order.index(norm_id) < ATTENTION_SIDE_LAYER_NORMS else "ffn_norms"
        )


def busy_time(intervals: Iterable[tuple[float, float]]) -> float:
    """Length of the union of [start, end) intervals."""
    total = 0.0
    current_start = current_end = None
    for start, end in sorted(intervals):
        if current_end is None or start > current_end:
            if current_end is not None:
                total += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    if current_end is not None:
        total += current_end - current_start
    return total


def segment_steps(
    activities: Sequence[Activity], max_iterations: int
) -> tuple[str, list[str], list[int]]:
    """Assign each activity to a step; returns method, step names, indices."""
    for kind, pattern in (("execute_model_annotation", STEP_ANNOTATION), ("profiler_step", PROFILER_STEP)):
        starts: dict[int, tuple[float, str]] = {}
        for activity in activities:
            for frame in activity.chain:
                if frame.kind == "step" and pattern.match(frame.owner):
                    starts.setdefault(frame.event_id, (frame.ts, frame.owner))
        if starts:
            ordered = sorted(starts.values())
            boundaries = [ts for ts, _ in ordered]
            assignment = []
            for activity in activities:
                moment = activity.launch_ts if activity.launch_ts is not None else activity.ts
                assignment.append(max(0, bisect_right(boundaries, moment) - 1))
            return kind, [name for _, name in ordered], assignment
    if max_iterations <= 0:
        raise KernelProfileError("no step annotations and no max_iterations to divide by")
    return (
        "window_divided_by_max_iterations",
        [f"window/{max_iterations}"] * max_iterations,
        [-1] * len(activities),
    )


def _telemetry_steps(path: Path, request_id: str | None) -> list[dict[str, Any]]:
    if request_id is None or not path.is_file():
        return []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        # The engine suffixes the user-visible request id: "0" -> "0-a8929cc1".
        recorded = str(record.get("request_id"))
        if recorded == request_id or recorded.startswith(f"{request_id}-"):
            return list(record.get("steps") or [])
    return []


def _window_step_ms(
    steps: Sequence[Mapping[str, Any]], first: int, count: int
) -> dict[str, Any] | None:
    window = [step for step in steps if first <= int(step.get("step_index", -1)) < first + count]
    if not window:
        return None
    return {
        "step_indices": [int(step["step_index"]) for step in window],
        "phases": sorted({str(step.get("phase")) for step in window}),
        "mean_cuda_ms": 1000.0 * sum(float(step["cuda_seconds"]) for step in window) / len(window),
    }


def analyze_mode(mode_dir: Path) -> dict[str, Any]:
    capture = json.loads((mode_dir / "capture.json").read_text(encoding="utf-8"))
    frame_map = json.loads((mode_dir / "frame_map.json").read_text(encoding="utf-8"))
    index = FrameIndex(frame_map)
    hidden_size = (frame_map.get("model") or {}).get("hidden_size")
    trace_files = capture.get("trace_files") or []
    if not trace_files:
        raise KernelProfileError(f"{mode_dir} captured no trace")
    events: list[dict[str, Any]] = []
    for relative in trace_files:
        events.extend(load_trace(mode_dir / relative))

    activities, syncs = _link(events, index)
    if not activities:
        raise KernelProfileError(f"{mode_dir} trace has no GPU activity")
    classify(activities, hidden_size)
    classify(syncs, hidden_size)
    profiler_config = capture.get("profiler_config") or {}
    max_iterations = int(profiler_config.get("max_iterations") or 0)
    method, step_names, assignment = segment_steps(activities, max_iterations)
    steps = len(step_names)

    per_step_busy = []
    if method == "window_divided_by_max_iterations":
        per_step_busy = [busy_time((a.ts, a.ts + a.dur) for a in activities) / steps] * steps
    else:
        grouped: dict[int, list[Activity]] = defaultdict(list)
        for activity, step in zip(activities, assignment, strict=True):
            grouped[step].append(activity)
        per_step_busy = [
            busy_time((a.ts, a.ts + a.dur) for a in grouped.get(step, ())) for step in range(steps)
        ]

    category_us: dict[str, float] = defaultdict(float)
    category_kernels: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    kernels: dict[str, dict[str, Any]] = {}
    unlinked = 0
    for activity in activities:
        category_us[activity.category] += activity.dur
        category_kernels[activity.category][activity.name] += activity.dur
        entry = kernels.setdefault(
            activity.name, {"name": activity.name, "us": 0.0, "calls": 0, "categories": set()}
        )
        entry["us"] += activity.dur
        entry["calls"] += 1
        entry["categories"].add(activity.category)
        if activity.launch_ts is None:
            unlinked += 1

    kernel_total_us = sum(category_us.values())
    categories = {}
    for category, us in sorted(category_us.items(), key=lambda item: -item[1]):
        top = sorted(category_kernels[category].items(), key=lambda item: -item[1])[:5]
        categories[category] = {
            "ms_per_step": us / 1000.0 / steps,
            "share": us / kernel_total_us if kernel_total_us else 0.0,
            "report_category": CATEGORY_REPORT.get(category),
            "top_kernels": [{"name": name, "ms_per_step": value / 1000.0 / steps} for name, value in top],
        }

    report_ours: dict[str, float] = defaultdict(float)
    for entry in categories.values():
        if entry["report_category"] is not None:
            report_ours[entry["report_category"]] += entry["ms_per_step"]
    comparison = [
        {
            "report_category": name,
            "report_ms": report_ms,
            "ours_ms": report_ours.get(name, 0.0),
            "ratio": report_ours.get(name, 0.0) / report_ms,
        }
        for name, report_ms in REPORT_STEP_MS.items()
    ]

    top_kernels = [
        {
            "name": entry["name"],
            "ms_per_step": entry["us"] / 1000.0 / steps,
            "calls_per_step": entry["calls"] / steps,
            "categories": sorted(entry["categories"]),
        }
        for entry in sorted(kernels.values(), key=lambda item: -item["us"])[:TOP_KERNELS]
    ]

    # The profiler starts inside the worker's step() of the delay-th
    # execute_model call, so the window begins at step index delay - 1.
    delay = int(profiler_config.get("delay_iterations") or 0)
    first_step = max(0, delay - 1)
    telemetry_path = mode_dir / str(capture.get("telemetry_file") or "vllm_telemetry.jsonl")
    reference = _window_step_ms(
        _telemetry_steps(telemetry_path, (capture.get("reference_generation") or {}).get("request_id")),
        first_step,
        steps,
    )
    profiled = _window_step_ms(
        _telemetry_steps(telemetry_path, (capture.get("profiled_generation") or {}).get("request_id")),
        first_step,
        steps,
    )
    busy_ms = sum(per_step_busy) / 1000.0 / steps
    idle = None
    if reference is not None:
        idle = {
            "unprofiled_step_ms": reference["mean_cuda_ms"],
            "kernel_busy_ms": busy_ms,
            "idle_ms": reference["mean_cuda_ms"] - busy_ms,
            "idle_share": (reference["mean_cuda_ms"] - busy_ms) / reference["mean_cuda_ms"],
        }

    sync_count: dict[str, int] = defaultdict(int)
    sync_us: dict[str, float] = defaultdict(float)
    for sync in syncs:
        sync_count[sync.category] += 1
        sync_us[sync.category] += sync.dur
    host_syncs = {
        "per_step": len(syncs) / steps,
        "blocked_ms_per_step": sum(sync_us.values()) / 1000.0 / steps,
        "by_category": {
            category: {
                "per_step": sync_count[category] / steps,
                "blocked_ms_per_step": sync_us[category] / 1000.0 / steps,
            }
            for category in sorted(sync_count, key=lambda name: -sync_us[name])
        },
    }

    unattributed_share = categories.get("unattributed", {}).get("share", 0.0)
    return {
        "mode": capture.get("mode", mode_dir.name),
        "script_commit": capture.get("script_commit"),
        "runtime": capture.get("runtime"),
        # Captures before 2026-09-24 left the MoE kernel to vLLM.
        "moe_backend": capture.get("moe_backend", "default"),
        "step_method": method,
        "steps": steps,
        "step_names": step_names,
        "activities": len(activities),
        "unlinked_activities": unlinked,
        "kernel_ms_per_step": kernel_total_us / 1000.0 / steps,
        "kernel_busy_ms_per_step": busy_ms,
        "kernel_busy_ms_by_step": [value / 1000.0 for value in per_step_busy],
        "categories": categories,
        "report_comparison": comparison,
        "top_kernels": top_kernels,
        "host_syncs": host_syncs,
        "reference_window": reference,
        "profiled_window": profiled,
        "idle": idle,
        "checks": {
            "unattributed_share": unattributed_share,
            "unattributed_within_budget": unattributed_share < UNATTRIBUTED_BUDGET,
            "frame_map_missing": frame_map.get("missing", []),
        },
    }


def analyze(root: Path) -> dict[str, Any]:
    modes = sorted(path.parent for path in root.glob("*/capture.json"))
    if not modes:
        raise KernelProfileError(f"{root} holds no <mode>/capture.json")
    return {
        "schema_version": 1,
        "kind": "kernel_profile_summary",
        "formal_result": False,
        "root": str(root),
        "report_step_ms": REPORT_STEP_MS,
        "report_total_ms": REPORT_TOTAL_MS,
        "modes": {summary["mode"]: summary for summary in map(analyze_mode, modes)},
    }


def _short(name: str, width: int = 80) -> str:
    return name if len(name) <= width else name[: width - 1] + "…"


def render_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Kernel-level profile of DiffusionGemma denoise steps",
        "",
        "Diagnostic, not a result. Milliseconds are GPU kernel time per 256-token "
        f"denoise step; the report's step is {REPORT_TOTAL_MS} ms.",
    ]
    for mode, data in summary["modes"].items():
        lines += [
            "",
            f"## {mode}",
            "",
            f"{data['steps']} steps ({data['step_method']}), {data['activities']} GPU activities, "
            f"script commit `{data.get('script_commit')}`, MoE backend `{data.get('moe_backend', 'default')}`.",
            "",
            "| Category | ms/step | Share | Report bar | What it holds |",
            "|---|---:|---:|---|---|",
        ]
        for category, entry in data["categories"].items():
            lines.append(
                f"| `{category}` | {entry['ms_per_step']:.2f} | {100 * entry['share']:.1f}% | "
                f"{entry['report_category'] or '—'} | {CATEGORY_NOTES.get(category, '')} |"
            )
        lines += [
            f"| **kernel total** | **{data['kernel_ms_per_step']:.2f}** | | | |",
            "",
            "| Report bar | Report ms | Ours ms | Ours / report |",
            "|---|---:|---:|---:|",
        ]
        for row in data["report_comparison"]:
            lines.append(
                f"| {row['report_category']} | {row['report_ms']:.2f} | {row['ours_ms']:.2f} | "
                f"{row['ratio']:.1f}× |"
            )
        idle = data.get("idle")
        lines.append("")
        if idle:
            lines.append(
                f"Kernel-busy {idle['kernel_busy_ms']:.2f} ms of an unprofiled "
                f"{idle['unprofiled_step_ms']:.2f} ms step (CUDA events, steps "
                f"{data['reference_window']['step_indices'][0]}–"
                f"{data['reference_window']['step_indices'][-1]}): the GPU idles "
                f"{idle['idle_ms']:.2f} ms ({100 * idle['idle_share']:.0f}%) between launches."
            )
        else:
            lines.append(f"Kernel-busy {data['kernel_busy_ms_per_step']:.2f} ms; no reference step time.")
        syncs = data["host_syncs"]
        where = ", ".join(
            f"{name} {entry['per_step']:.0f}" for name, entry in syncs["by_category"].items()
        )
        lines.append(
            f"The host waited on the GPU {syncs['per_step']:.0f} times per step, "
            f"{syncs['blocked_ms_per_step']:.2f} ms under the profiler"
            + (f" ({where})." if where else ".")
        )
        if data.get("profiled_window"):
            lines.append(
                f"Under the profiler the same steps took {data['profiled_window']['mean_cuda_ms']:.2f} ms."
            )
        lines += ["", "| Kernel | ms/step | Calls/step | Category |", "|---|---:|---:|---|"]
        for kernel in data["top_kernels"]:
            lines.append(
                f"| `{_short(kernel['name'])}` | {kernel['ms_per_step']:.3f} | "
                f"{kernel['calls_per_step']:.1f} | {', '.join(kernel['categories'])} |"
            )
        checks = data["checks"]
        lines += [
            "",
            f"Unattributed: {100 * checks['unattributed_share']:.1f}% of kernel time "
            f"({'within' if checks['unattributed_within_budget'] else 'OVER'} the "
            f"{100 * UNATTRIBUTED_BUDGET:.0f}% budget).",
        ]
        unattributed = data["categories"].get("unattributed")
        if unattributed:
            for kernel in unattributed["top_kernels"]:
                lines.append(f"- `{_short(kernel['name'])}` {kernel['ms_per_step']:.3f} ms/step")
        if checks["frame_map_missing"]:
            lines.append(f"Frame map could not load: {', '.join(checks['frame_map_missing'])}.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    summary = analyze(args.root)
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    markdown = render_markdown(summary)
    if args.markdown:
        args.markdown.write_text(markdown, encoding="utf-8")
    print(markdown, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
