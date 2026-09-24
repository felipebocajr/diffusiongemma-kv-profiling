"""Capture a kernel-level GPU profile of DiffusionGemma denoise steps on the H100.

Diagnostic only, never a result.  For each cache mode, in its own fresh
process, this builds the engine exactly as the experiment worker does
(``_initialize_engine``), runs the pinned PG-19 generation once unprofiled --
warmup plus reference per-step CUDA-event times -- then again under vLLM's
torch profiler, which writes the EngineCore's Chrome trace: CUDA kernels, the
CPU ops that launched them, and Python frames.  ``frame_map.json`` records
where each model class defines its methods in the installed sources, so
``python3 -m dgkv.int4_runtime.kernel_profile`` can attribute every kernel to
a component comparable to the DiffusionGemma technical report.

It runs on an unchanged image: copy the committed script to the pod and pass
its commit, which is recorded beside its sha256.

    python3 profile_kernels.py --script-commit <sha> \
        [--modes KV_BF16,INT4_CANVAS256] [--moe-backend triton] [--output DIR]

The MoE kernel defaults to the final run's (``run_final_benchmarks.MOE_BACKEND``),
so the profile describes the configuration its results come from; ``default``
keeps vLLM's own choice, as the profiles before 2026-09-24 did.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import inspect
import os
import signal
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CONFIG = Path("/opt/dgkv/configs/h100_fp8_int4.yaml")
MODES = ("KV_BF16", "INT4_CANVAS256")
# Skip the prefill and the first denoise iterations, then record ten denoise
# steps of the first canvas at a ~4,096-token prefix.
DELAY_ITERATIONS = 3
MAX_ITERATIONS = 10
GPU_RELEASE_TIMEOUT_SECONDS = 180
# The final run's MoE kernel; ``default`` leaves vLLM's choice.
MOE_BACKEND = "triton"

# Classes whose methods name a component.  Every method defined in the class
# body is mapped, so CustomOp dispatch frames such as ``forward_cuda`` count.
FRAME_CLASSES = {
    "vllm.model_executor.models.gemma4": (
        "Gemma4Attention",
        "Gemma4MLP",
        "Gemma4Router",
        "Gemma4MoE",
        "Gemma4DecoderLayer",
        "Gemma4Model",
    ),
    "vllm.model_executor.models.diffusion_gemma": (
        "DiffusionSampler",
        "DiffusionGemmaForConditionalGeneration",
        "DiffusionGemmaSelfConditioning",
        "DiffusionGemmaModelState",
    ),
    "vllm.model_executor.layers.layernorm": ("RMSNorm",),
    "vllm.model_executor.layers.logits_processor": ("LogitsProcessor",),
    "vllm.model_executor.layers.linear": (
        "LinearBase",
        "ReplicatedLinear",
        "ColumnParallelLinear",
        "MergedColumnParallelLinear",
        "QKVParallelLinear",
        "RowParallelLinear",
    ),
    "vllm.v1.attention.backends.flash_attn": ("FlashAttentionImpl",),
    "dgkv.int4_runtime.vllm_backend": ("DGKVInt4Impl",),
    # Input preparation and bookkeeping outside the model.  Which runner the
    # engine uses depends on the model, so both are mapped.
    "vllm.v1.worker.gpu.model_runner": ("GPUModelRunner",),
    "vllm.v1.worker.gpu_model_runner": ("GPUModelRunner",),
}
FRAME_FUNCTIONS = {
    "vllm.model_executor.models.diffusion_gemma": (
        "_compiled_sample_step",
        "_softcap_logits",
        "_compute_num_rejected",
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _code_of(function: Any) -> Any:
    function = inspect.unwrap(function)
    # torch.compile wraps the original function; the profiler still records
    # the frame of the code object it wraps.
    for attribute in ("_torchdynamo_orig_callable", "__wrapped__"):
        function = getattr(function, attribute, function)
    return getattr(function, "__code__", None)


def _frame_map() -> dict[str, Any]:
    """Where each mapped class or function is defined in the installed code."""
    import importlib

    frames = []
    missing = []
    for module_name, class_names in FRAME_CLASSES.items():
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            missing.append(module_name)
            continue
        for class_name in class_names:
            cls = getattr(module, class_name, None)
            if cls is None:
                missing.append(f"{module_name}.{class_name}")
                continue
            for name, member in vars(cls).items():
                code = _code_of(member) if callable(member) else None
                if code is None:
                    continue
                frames.append(
                    {
                        "owner": class_name,
                        "function": name,
                        "file": code.co_filename,
                        "line": code.co_firstlineno,
                    }
                )
    for module_name, function_names in FRAME_FUNCTIONS.items():
        module = importlib.import_module(module_name)
        for function_name in function_names:
            code = _code_of(getattr(module, function_name, None))
            if code is not None:
                frames.append(
                    {
                        "owner": function_name,
                        "function": function_name,
                        "file": code.co_filename,
                        "line": code.co_firstlineno,
                    }
                )
    return {"schema_version": 1, "frames": frames, "missing": missing}


def _model_dimensions(config: Any) -> dict[str, Any]:
    from transformers import AutoConfig

    hf = AutoConfig.from_pretrained(
        config.execution_repository,
        revision=config.execution_revision,
        local_files_only=True,
    ).to_dict()
    text = hf.get("text_config", hf)
    return {
        key: text.get(key)
        for key in (
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "num_global_key_value_heads",
            "head_dim",
            "global_head_dim",
            "intermediate_size",
            "moe_intermediate_size",
            "num_hidden_layers",
            "vocab_size",
        )
    }


def _profile_one_mode(mode: str, output: Path, script_commit: str, moe_backend: str) -> dict[str, Any]:
    sys.path.insert(0, "/opt/dgkv/src")
    output.mkdir(parents=True, exist_ok=True)
    telemetry_path = output / "vllm_telemetry.jsonl"
    # The worker's environment for a profiled generation, without the
    # attention-component CUDA events that would add work to every layer.
    os.environ["DGKV_V1_TELEMETRY_PATH"] = str(telemetry_path)
    os.environ["DGKV_V1_TELEMETRY_PROFILE"] = "1"
    os.environ["DGKV_PROFILE_COMPONENTS"] = "0"

    from dgkv.int4_runtime import experiment_worker as worker
    from dgkv.int4_runtime.config import load_h100_int4_config

    config = load_h100_int4_config(CONFIG)
    trace_dir = output / "trace"
    profiler_config = {
        "profiler": "torch",
        "torch_profiler_dir": str(trace_dir.resolve()),
        "torch_profiler_with_stack": True,
        "torch_profiler_record_shapes": True,
        "torch_profiler_use_gzip": True,
        "ignore_frontend": True,
        "delay_iterations": DELAY_ITERATIONS,
        "max_iterations": MAX_ITERATIONS,
    }
    import vllm

    # ``_initialize_engine`` imports ``LLM`` from vllm when it is called, so
    # this adds the profiler and the MoE kernel without changing image code.
    engine_overrides: dict[str, Any] = {"profiler_config": profiler_config}
    if moe_backend != "default":
        engine_overrides["moe_backend"] = moe_backend
    vllm.LLM = functools.partial(vllm.LLM, **engine_overrides)
    initialized = worker._initialize_engine(
        config, mode, output, min_output_tokens=config.min_output_tokens
    )
    reference = worker._one_generation(initialized, config, telemetry_path)
    initialized["llm"].start_profile(profile_prefix=mode.lower())
    gpu_before = worker._gpu_state()
    profiled = worker._one_generation(initialized, config, telemetry_path)
    gpu_after = worker._gpu_state()
    initialized["llm"].stop_profile()
    # The EngineCore writes its trace asynchronously after stopping.
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline and not list(trace_dir.rglob("*.json*")):
        time.sleep(5)
    time.sleep(10)

    frame_map = _frame_map()
    frame_map["model"] = _model_dimensions(config)
    worker.atomic_write_json(output / "frame_map.json", frame_map)

    def generation_summary(generation: dict[str, Any]) -> dict[str, Any]:
        return {
            key: generation.get(key)
            for key in (
                "request_id",
                "finalized_output_tokens",
                "denoising_forwards",
                "tps_observed",
                "tpf",
                "t_fwd_denoise_seconds",
                "generation_wall_seconds",
                "termination_kind",
                "generated_token_ids_sha256",
            )
        }

    capture = {
        "schema_version": 1,
        "kind": "kernel_profile_capture",
        "formal_result": False,
        "mode": mode,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "script_commit": script_commit,
        "script_sha256": _sha256(Path(__file__).resolve()),
        "runtime": initialized["runtime"],
        "moe_backend": moe_backend,
        "profiler_config": profiler_config,
        "gpu_state": {"before": gpu_before, "after": gpu_after},
        "reference_generation": generation_summary(reference),
        "profiled_generation": generation_summary(profiled),
        "telemetry_file": telemetry_path.name,
        "trace_files": sorted(str(path.relative_to(output)) for path in trace_dir.rglob("*.json*")),
    }
    worker.atomic_write_json(output / "capture.json", capture)
    return capture


def _wait_for_idle_gpu() -> None:
    """A finished engine holds the GPU until the driver tears its context down."""
    deadline = time.monotonic() + GPU_RELEASE_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        busy = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if not busy:
            return
        time.sleep(3)
    raise RuntimeError("the GPU still has compute processes after the previous mode")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--script-commit", required=True)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--moe-backend", default=MOE_BACKEND, help="vLLM's moe_backend, or 'default'")
    parser.add_argument("--child-mode", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.child_mode:
        # One fresh process, CUDA context, and engine per mode, as the
        # experiment runs its stages.  Leave without interpreter finalization:
        # the live engine otherwise hangs teardown with the GPU still held.
        try:
            _profile_one_mode(args.child_mode, args.output, args.script_commit, args.moe_backend)
        except Exception:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        os._exit(0)

    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    unknown = sorted(set(modes) - set(MODES))
    if unknown:
        parser.error(f"unsupported modes: {unknown}")
    output = args.output
    if output is None:
        root = os.environ.get("DGKV_PERSISTENT_ROOT")
        if not root:
            parser.error("pass --output or set DGKV_PERSISTENT_ROOT")
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output = Path(root) / "diagnostics" / f"kernel-profile-{stamp}"
    output.mkdir(parents=True, exist_ok=True)
    failures = []
    for mode in modes:
        _wait_for_idle_gpu()
        print(f"== {mode} {datetime.now(UTC).isoformat()}", flush=True)
        child = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--script-commit",
                args.script_commit,
                "--child-mode",
                mode,
                "--moe-backend",
                args.moe_backend,
                "--output",
                str(output / mode),
            ],
            start_new_session=True,
        )
        returncode = child.wait()
        # Reap an orphaned EngineCore with the rest of the child's group.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        print(f"== {mode} exit={returncode}", flush=True)
        if returncode != 0:
            failures.append(mode)
    print(f"wrote {output}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
