"""The kernel-profile analyzer, on a synthetic torch-profiler Chrome trace."""

from __future__ import annotations

import ast
import gzip
import json
from pathlib import Path

import pytest

from dgkv.int4_runtime import kernel_profile as kp

ROOT = Path(__file__).parents[1]
GEMMA4 = "/usr/lib/python3/dist-packages/vllm/model_executor/models/gemma4.py"
LINEAR = "/usr/lib/python3/dist-packages/vllm/model_executor/layers/linear.py"
NORM = "/usr/lib/python3/dist-packages/vllm/model_executor/layers/layernorm.py"
DIFFUSION = "/usr/lib/python3/dist-packages/vllm/model_executor/models/diffusion_gemma.py"
BACKEND = "/opt/dgkv/src/dgkv/int4_runtime/vllm_backend.py"
HIDDEN = 64

FRAME_MAP = {
    "schema_version": 1,
    "model": {"hidden_size": HIDDEN},
    "missing": [],
    "frames": [
        {"owner": "Gemma4DecoderLayer", "function": "forward", "file": GEMMA4, "line": 696},
        {"owner": "Gemma4Attention", "function": "forward", "file": GEMMA4, "line": 505},
        {"owner": "Gemma4MoE", "function": "forward", "file": GEMMA4, "line": 364},
        {"owner": "Gemma4MLP", "function": "forward", "file": GEMMA4, "line": 244},
        {"owner": "LinearBase", "function": "forward", "file": LINEAR, "line": 100},
        {"owner": "RMSNorm", "function": "forward", "file": NORM, "line": 50},
        {"owner": "DiffusionSampler", "function": "__call__", "file": DIFFUSION, "line": 1208},
        {"owner": "DGKVInt4Impl", "function": "forward", "file": BACKEND, "line": 900},
    ],
}


class TraceBuilder:
    """Host frames on one thread, launches, and the kernels they correlate to."""

    def __init__(self) -> None:
        self.events: list[dict] = []
        self._correlation = 0

    def host(self, cat: str, name: str, ts: float, dur: float, args: dict | None = None) -> None:
        event = {"ph": "X", "cat": cat, "name": name, "pid": 1, "tid": 7, "ts": ts, "dur": dur}
        if args:
            event["args"] = args
        self.events.append(event)

    def frame(self, path: str, line: int, function: str, ts: float, dur: float) -> None:
        self.host("python_function", f"{path}({line}): {function}", ts, dur)

    def kernel(self, name: str, launch_ts: float, gpu_ts: float, dur: float) -> None:
        self._correlation += 1
        self.host("cuda_runtime", "cudaLaunchKernel", launch_ts, 1.0, {"correlation": self._correlation})
        self.events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": name,
                "pid": 0,
                "tid": 3,
                "ts": gpu_ts,
                "dur": dur,
                "args": {"correlation": self._correlation},
            }
        )


def _one_step(trace: TraceBuilder, base: float, annotate: bool = True) -> None:
    """One step: a decoder layer, then the sampler; GPU work is offset by 1,000 us."""
    gpu = base + 1000.0
    if annotate:
        trace.host("user_annotation", "execute_context_0(0)_generation_1(256)", base, 200.0)
    trace.frame(GEMMA4, 697, "forward", base + 1, 150)  # decoder layer (decorated def)
    trace.frame(NORM, 50, "forward", base + 2, 4)  # input norm
    trace.kernel("rms_norm_kernel", base + 3, gpu + 0, 2)
    trace.frame(GEMMA4, 505, "forward", base + 10, 40)  # attention
    trace.frame(LINEAR, 100, "forward", base + 11, 4)  # qkv
    trace.host("cpu_op", "aten::linear", base + 11.5, 3, {"Input Dims": [[256, HIDDEN], [192, HIDDEN]]})
    trace.kernel("gemm_qkv", base + 12, gpu + 10, 5)
    trace.frame(BACKEND, 900, "forward", base + 20, 10)  # attention impl
    trace.kernel("_direct_prefix_attention_kernel", base + 21, gpu + 20, 8)
    trace.host("cuda_runtime", "cudaStreamSynchronize", base + 25, 3.0)  # a host wait
    trace.frame(LINEAR, 100, "forward", base + 40, 4)  # o_proj
    trace.kernel("gemm_o", base + 41, gpu + 30, 3)
    trace.frame(NORM, 50, "forward", base + 60, 4)  # post-attention norm
    trace.kernel("rms_norm_kernel", base + 61, gpu + 40, 2)
    trace.frame(NORM, 50, "forward", base + 70, 4)  # pre-feed-forward norm
    trace.kernel("rms_norm_kernel", base + 71, gpu + 45, 2)
    trace.frame(GEMMA4, 364, "forward", base + 80, 20)  # MoE
    # Two overlapping expert kernels: busy time counts their union once.
    trace.kernel("fused_moe_kernel", base + 81, gpu + 50, 10)
    trace.kernel("fused_moe_kernel", base + 82, gpu + 55, 10)
    trace.kernel("add_kernel", base + 120, gpu + 70, 1)  # residual add in the layer
    trace.frame(DIFFUSION, 1208, "__call__", base + 160, 20)
    trace.kernel("sample_kernel", base + 161, gpu + 80, 4)
    trace.kernel("stray_kernel", base + 190, gpu + 90, 1)  # no mapped frame


def _write_mode(root: Path, trace: TraceBuilder, *, max_iterations: int = 2) -> Path:
    mode_dir = root / "KV_BF16"
    (mode_dir / "trace").mkdir(parents=True)
    with gzip.open(mode_dir / "trace" / "t.pt.trace.json.gz", "wt", encoding="utf-8") as handle:
        json.dump({"traceEvents": trace.events}, handle)
    (mode_dir / "frame_map.json").write_text(json.dumps(FRAME_MAP))
    steps = [
        {"step_index": index, "phase": "denoise" if index else "prefill", "cuda_seconds": 0.0001}
        for index in range(20)
    ]
    telemetry = [
        {"request_id": "ref-1a2b", "steps": steps},
        {"request_id": "prof-3c4d", "steps": [dict(step, cuda_seconds=0.0003) for step in steps]},
    ]
    (mode_dir / "vllm_telemetry.jsonl").write_text("".join(json.dumps(r) + "\n" for r in telemetry))
    capture = {
        "mode": "KV_BF16",
        "script_commit": "abc",
        "profiler_config": {"delay_iterations": 3, "max_iterations": max_iterations},
        "reference_generation": {"request_id": "ref"},
        "profiled_generation": {"request_id": "prof"},
        "telemetry_file": "vllm_telemetry.jsonl",
        "trace_files": ["trace/t.pt.trace.json.gz"],
    }
    (mode_dir / "capture.json").write_text(json.dumps(capture))
    return mode_dir


def _two_step_trace(annotate: bool = True) -> TraceBuilder:
    trace = TraceBuilder()
    _one_step(trace, 0.0, annotate)
    _one_step(trace, 5000.0, annotate)
    return trace


def test_kernels_are_attributed_to_the_innermost_component(tmp_path: Path) -> None:
    summary = kp.analyze_mode(_write_mode(tmp_path, _two_step_trace()))
    ms = {name: entry["ms_per_step"] for name, entry in summary["categories"].items()}

    assert summary["step_method"] == "execute_model_annotation"
    assert summary["steps"] == 2
    assert summary["unlinked_activities"] == 0
    assert ms["attention_core"] == pytest.approx(0.008)
    assert ms["attn_qkv_proj"] == pytest.approx(0.005)
    assert ms["attn_output_proj"] == pytest.approx(0.003)
    assert ms["layer_norms"] == pytest.approx(0.004)  # input + post-attention
    assert ms["ffn_norms"] == pytest.approx(0.002)
    assert ms["moe_experts"] == pytest.approx(0.020)
    assert ms["layer_other"] == pytest.approx(0.001)
    assert ms["sampling"] == pytest.approx(0.004)
    assert ms["unattributed"] == pytest.approx(0.001)
    assert summary["categories"]["unattributed"]["top_kernels"][0]["name"] == "stray_kernel"
    assert summary["kernel_ms_per_step"] == pytest.approx(sum(ms.values()))
    # The host wait is attributed like a launch: to the attention backend.
    assert summary["host_syncs"]["per_step"] == 1
    assert summary["host_syncs"]["blocked_ms_per_step"] == pytest.approx(0.003)
    assert summary["host_syncs"]["by_category"]["attention_core"]["per_step"] == 1


def test_busy_time_is_the_union_and_idle_uses_the_unprofiled_steps(tmp_path: Path) -> None:
    summary = kp.analyze_mode(_write_mode(tmp_path, _two_step_trace()))

    # 48 us of kernels per step, 5 us of it overlapping between the two MoE kernels.
    assert summary["kernel_ms_per_step"] == pytest.approx(0.048)
    assert summary["kernel_busy_ms_per_step"] == pytest.approx(0.043)
    # Window starts at step index delay - 1 = 2, for as many steps as were profiled.
    assert summary["reference_window"]["step_indices"] == [2, 3]
    assert summary["idle"]["unprofiled_step_ms"] == pytest.approx(0.1)
    assert summary["idle"]["idle_ms"] == pytest.approx(0.1 - 0.043)
    assert summary["profiled_window"]["mean_cuda_ms"] == pytest.approx(0.3)


def test_one_visible_linear_falls_back_to_the_reduction_dimension() -> None:
    trace = TraceBuilder()
    trace.frame(GEMMA4, 505, "forward", 0, 40)
    trace.frame(LINEAR, 100, "forward", 1, 4)
    trace.host("cpu_op", "aten::linear", 1.5, 3, {"Input Dims": [[256, HIDDEN], [192, HIDDEN]]})
    trace.kernel("gemm", 2, 100, 5)
    trace.frame(GEMMA4, 505, "forward", 50, 40)
    trace.frame(LINEAR, 100, "forward", 51, 4)
    trace.host("cpu_op", "aten::mm", 51.5, 3, {"Input Dims": [[256, 128], [128, HIDDEN]]})
    trace.kernel("gemm", 52, 200, 5)

    activities = kp.link_activities(trace.events, kp.FrameIndex(FRAME_MAP))
    kp.classify(activities, HIDDEN)

    assert [activity.category for activity in activities] == ["attn_qkv_proj", "attn_output_proj"]


def test_steps_fall_back_to_the_iteration_limit(tmp_path: Path) -> None:
    summary = kp.analyze_mode(_write_mode(tmp_path, _two_step_trace(annotate=False), max_iterations=2))

    assert summary["step_method"] == "window_divided_by_max_iterations"
    assert summary["steps"] == 2
    assert summary["kernel_ms_per_step"] == pytest.approx(0.048)


def test_profiler_step_annotations_delimit_steps_without_execute_model() -> None:
    trace = TraceBuilder()
    for step in range(3):
        trace.host("user_annotation", f"ProfilerStep#{step}", step * 100.0, 90.0)
        trace.kernel("k", step * 100.0 + 5, step * 100.0 + 500, 2)

    activities = kp.link_activities(trace.events, kp.FrameIndex(FRAME_MAP))
    method, names, assignment = kp.segment_steps(activities, 0)

    assert method == "profiler_step"
    assert names == ["ProfilerStep#0", "ProfilerStep#1", "ProfilerStep#2"]
    assert assignment == [0, 1, 2]


def test_frame_index_matches_decorated_definitions_by_path_tail() -> None:
    index = kp.FrameIndex(FRAME_MAP)

    assert index.resolve("vllm/model_executor/models/gemma4.py(698): forward") == (
        "Gemma4DecoderLayer",
        "forward",
    )
    assert index.resolve(f"{GEMMA4}(505): forward") == ("Gemma4Attention", "forward")
    assert index.resolve("nn.Module: Gemma4MoE_3") == ("Gemma4MoE", "__call__")
    assert index.resolve("nn.Module: Embedding_0") is None
    assert index.resolve("/elsewhere/other.py(505): forward") is None


def test_busy_time_merges_overlaps() -> None:
    assert kp.busy_time([(0, 10), (5, 12), (20, 25), (25, 26)]) == 18


def test_cli_writes_summary_and_markdown(tmp_path: Path) -> None:
    _write_mode(tmp_path, _two_step_trace())
    markdown = tmp_path / "profile.md"

    assert kp.main([str(tmp_path), "--markdown", str(markdown)]) == 0

    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["formal_result"] is False
    assert "KV_BF16" in summary["modes"]
    text = markdown.read_text()
    assert "## KV_BF16" in text
    assert "| MoE experts | 4.66 |" in text


def test_capture_script_reuses_the_worker_and_bounds_the_window() -> None:
    source = (ROOT / "scripts" / "profile_kernels.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    called = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }

    assert {"_initialize_engine", "_one_generation", "start_profile", "stop_profile"} <= called
    assert '"ignore_frontend": True' in source
    assert '"delay_iterations": DELAY_ITERATIONS' in source
    assert '"max_iterations": MAX_ITERATIONS' in source
    assert '"formal_result": False' in source
    # The MoE kernel is the final run's unless asked otherwise, and is recorded.
    assert 'MOE_BACKEND = "triton"' in source
    assert 'engine_overrides["moe_backend"] = moe_backend' in source
    assert '"moe_backend": moe_backend' in source
    assert '"--moe-backend",\n                args.moe_backend' in source
    # The script only reads the image's code; it never writes under /opt/dgkv.
    assert "write_text" not in source


def test_the_profile_uses_the_final_runs_moe_kernel() -> None:
    def constant(script: str) -> object:
        tree = ast.parse((ROOT / "scripts" / script).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "MOE_BACKEND" for target in node.targets
            ):
                return ast.literal_eval(node.value)
        raise AssertionError(f"{script} defines no MOE_BACKEND")

    assert constant("profile_kernels.py") == constant("run_final_benchmarks.py")
