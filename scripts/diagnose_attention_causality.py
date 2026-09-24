"""Diagnose whether FA4 ignoring the per-request causal flag inflates denoising steps.

With thinking on, the final run's canvases take about 2.5 times the denoising
steps of the technical report's Table 4 (GSM8K effective DNS 23.4 against
9.1) at the same accuracy.  The pinned vLLM (``ee0da84``) hands
FlashAttention-4 each request's causal flag as ``dynamic_causal`` and then
calls the kernel with ``causal=False``, so the kernel never reads the flag.
Upstream fixed this in vllm-project/vllm#46659, merged 2026-06-29 together
with vllm-project/flash-attention#154.  The prompt prefill and every canvas
commit therefore run bidirectionally in the five full-attention layers, and
each canvas is denoised against a KV cache unlike any the model was trained on.

vLLM's Triton attention backend reads the flag per request.  This runs
``KV_BF16`` eager with ``TRITON_ATTN`` over every fourth GSM8K example and
every second HumanEval task, with thinking on.  Everything else is the final
run's ``bf16-eager``: image, context, MoE kernel, prompts, sampling, and
telemetry.  ``scripts/report_attention_diagnostic.py`` pairs it, example by
example, with the final run's FA4 ``bf16-eager``.  If the ignored flag is the
cause, steps per canvas fall toward the report's.

The capture records three departures from the final run's engine:

- ``attention_config.backend`` is ``TRITON_ATTN``, not ``FLASH_ATTN``;
- ``_initialize_engine`` requires ``FLASH_ATTN`` for ``KV_BF16``.  While the
  engine starts, its backend gate admits ``TRITON_ATTN``, and the run stops
  unless vLLM actually resolved ``TRITON_ATTN``;
- no PG-19 timing.  The question is steps per canvas, not forward time.

Its output is a diagnostic, never a result:

    python3 diagnose_attention_causality.py --script-commit <sha> [--output DIR]
    python3 diagnose_attention_causality.py --script-commit <sha> --resume DIR
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# On the pod this script is copied beside the final-run script, which it reuses.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run_final_benchmarks as final  # noqa: E402

KIND = "attention_causality_diagnostic"
FORMAL_BACKEND = "FLASH_ATTN"
DIAGNOSTIC_BACKEND = "TRITON_ATTN"
# The final run's eager KV_BF16 on FA4 is the paired control.
CONTROL = "bf16-eager"
EXECUTION = final.Execution(
    "bf16-eager-triton", final.CACHE_MODE_BF16, graphs=False, benchmarks=True, timeout_seconds=3 * 3600
)
# Every fourth GSM8K example is the 2026-09-23 study's subset without
# thinking; every second HumanEval task includes that study's every fourth.
DEFAULT_STRIDES = {"gsm8k": 4, "humaneval": 2}


class DiagnosticError(RuntimeError):
    """Raised when the diagnostic could not isolate the attention backend."""


def triton_attention(llm_class: Any) -> Callable[..., Any]:
    """Wrap the engine constructor so the formal arguments select Triton attention.

    ``flash_attn_version`` stays: the worker records it, and Triton ignores it.
    """

    def build(*args: Any, **kwargs: Any) -> Any:
        attention = dict(kwargs.get("attention_config") or {})
        if attention.get("backend") != FORMAL_BACKEND:
            raise DiagnosticError(f"expected the formal KV_BF16 arguments, which pin {FORMAL_BACKEND}")
        kwargs["attention_config"] = {**attention, "backend": DIAGNOSTIC_BACKEND}
        return llm_class(*args, **kwargs)

    return build


@contextlib.contextmanager
def admit_backend(worker: Any, backend: str) -> Iterator[dict[str, str]]:
    """Let the worker's ``KV_BF16`` backend gate admit ``backend``.

    The gate compares the resolved backend's name with ``FLASH_ATTN``.  Inside
    this block that name reads ``FLASH_ATTN`` when vLLM resolved ``backend``;
    the yielded dict keeps what vLLM actually resolved, for the capture.
    """
    original = worker._resolved_attention_backend
    resolved: dict[str, str] = {}

    def resolve(value: Any) -> tuple[str, str]:
        name, path = original(value)
        resolved.update(name=name, path=path)
        return (FORMAL_BACKEND, path) if name == backend else (name, path)

    worker._resolved_attention_backend = resolve
    try:
        yield resolved
    finally:
        worker._resolved_attention_backend = original


def require_backend(resolved: dict[str, str], backend: str) -> None:
    """A fallback to FA4 would measure the control again, so it is fatal."""
    if resolved.get("name") != backend:
        raise DiagnosticError(f"vLLM resolved attention backend {resolved.get('name')!r}, not {backend}")


def subset(prepared: dict[str, Any], stride: int) -> dict[str, Any]:
    """Every ``stride``-th example of a prepared benchmark, from index 0."""
    if stride < 1:
        raise DiagnosticError(f"a stride must be at least 1, not {stride}")
    indices = range(0, int(prepared["expected"]), stride)
    return {
        **prepared,
        "rows": {index: prepared["rows"][index] for index in indices},
        "prompts": {index: prepared["prompts"][index] for index in indices},
    }


def protocol(strides: dict[str, int]) -> dict[str, Any]:
    """What this diagnostic changes, and what it keeps from the final run."""
    kept = final.protocol()
    return {
        "question": "does FA4 ignoring the per-request causal flag inflate denoising steps?",
        "attention_backend": {"control": FORMAL_BACKEND, "diagnostic": DIAGNOSTIC_BACKEND},
        "control": {"run": "final run", "execution": CONTROL},
        "execution": EXECUTION._asdict(),
        "strides": dict(strides),
        "pg19": False,
        **{
            key: kept[key]
            for key in (
                "thinking",
                "chat_template_kwargs",
                "max_model_len",
                "max_num_batched_tokens",
                "moe_backend",
                "quality",
                "telemetry",
            )
        },
    }


def _measure(root: Path, script_commit: str, attempt: int) -> None:
    run_record = json.loads((root / "run.json").read_text(encoding="utf-8"))
    strides = {name: int(value) for name, value in run_record["protocol"]["strides"].items()}
    sys.path.insert(0, final.IMAGE_SOURCE)
    directory = root / EXECUTION.name
    directory.mkdir(parents=True, exist_ok=True)
    telemetry_path = directory / f"vllm_telemetry_attempt_{attempt:02d}.jsonl"
    # The final run's telemetry: per-step CUDA Events, no component events.
    os.environ["DGKV_V1_TELEMETRY_PATH"] = str(telemetry_path)
    os.environ["DGKV_V1_TELEMETRY_PROFILE"] = "1"
    os.environ["DGKV_PROFILE_COMPONENTS"] = "0"

    import vllm
    from vllm import SamplingParams

    from dgkv.int4_runtime import experiment_worker as worker
    from dgkv.int4_runtime.config import load_h100_int4_config
    from dgkv.int4_runtime.input_stage import config_contract_sha256

    base = load_h100_int4_config(final.CONFIG)
    config = final.final_config(base)
    # The engine starts exactly as the final run's bf16-eager does, whose
    # initialization is shaped by the PG-19 phase; nothing generates PG-19 here.
    init_config = final.output_config(
        config, min_tokens=final.T_FWD_OUTPUT_TOKENS, max_tokens=final.T_FWD_OUTPUT_TOKENS
    )
    engine_arguments: dict[str, Any] = {}
    # ``_initialize_engine`` imports ``LLM`` from vllm when it is called.  The
    # attention swap wraps outermost, so the recorded arguments carry it.
    vllm.LLM = triton_attention(
        final.engine_llm(vllm.LLM, graphs=False, moe_backend=final.MOE_BACKEND, record=engine_arguments)
    )
    started = time.monotonic()
    with admit_backend(worker, DIAGNOSTIC_BACKEND) as resolved:
        initialized = worker._initialize_engine(
            init_config, EXECUTION.mode, directory, min_output_tokens=final.T_FWD_OUTPUT_TOKENS
        )
    init_seconds = time.monotonic() - started
    require_backend(resolved, DIAGNOSTIC_BACKEND)
    compilation = final._compilation(initialized["llm"])
    if compilation["enforce_eager"] is not True:
        raise DiagnosticError("the control is eager, so the diagnostic must be")
    runtime = dict(initialized["runtime"])
    runtime.pop("sampling", None)
    runtime["enforce_eager"] = True
    runtime["cuda_graph_replay"] = False
    runtime["attention_backend"] = resolved["name"]
    runtime["attention_backend_path"] = resolved["path"]
    # The engine arguments still carry the formal version; Triton ignores it.
    runtime["flash_attn_version"] = None
    capture: dict[str, Any] = {
        "schema_version": 1,
        "kind": f"{KIND}_execution",
        "execution": EXECUTION._asdict(),
        "attempt": attempt,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "script_commit": script_commit,
        "script_sha256": final.sha256_path(Path(__file__).resolve()),
        "final_script_sha256": final.sha256_path(Path(final.__file__).resolve()),
        "pinned_config_sha256": final.sha256_path(final.CONFIG),
        "pinned_config_contract_sha256": config_contract_sha256(base),
        "final_config_contract_sha256": config_contract_sha256(config),
        "engine_arguments": engine_arguments,
        "engine_init_seconds": init_seconds,
        "compilation": compilation,
        "runtime": runtime,
        "attention_override": {
            "control": FORMAL_BACKEND,
            "diagnostic": DIAGNOSTIC_BACKEND,
            "worker_gate": f"admitted {DIAGNOSTIC_BACKEND} in place of {FORMAL_BACKEND} during engine start",
        },
        "strides": strides,
        "telemetry_file": telemetry_path.name,
    }
    capture_path = directory / f"capture_attempt_{attempt:02d}.json"
    final._write_json(capture_path, capture)

    prepared = {
        benchmark: subset(
            final.prepare_benchmark(benchmark, worker=worker, base=base, tokenizer=initialized["tokenizer"]),
            strides[benchmark],
        )
        for benchmark in final.BENCHMARKS
    }
    quality_config = final.output_config(config, min_tokens=0, max_tokens=final.QUALITY_MAX_TOKENS)
    initialized["sampling"] = SamplingParams(
        min_tokens=0,
        max_tokens=final.QUALITY_MAX_TOKENS,
        ignore_eos=False,
        seed=config.seed,
        stop_token_ids=list(config.eos_token_ids),
    )
    tail = final.TelemetryTail(telemetry_path)
    guard: Counter[str] = Counter()
    capture["benchmarks"] = {
        benchmark: final._run_benchmark(
            prepared[benchmark],
            worker=worker,
            base=base,
            quality_config=quality_config,
            mode=EXECUTION.mode,
            initialized=initialized,
            tail=tail,
            directory=directory,
            attempt=attempt,
            guard=guard,
        )
        for benchmark in final.BENCHMARKS
    }
    capture["completed_at_utc"] = datetime.now(UTC).isoformat()
    final._write_json(capture_path, capture)
    final._write_json(directory / "complete", {"attempt": attempt, "completed_at_utc": capture["completed_at_utc"]})


def _new_run(root: Path, script_commit: str, strides: dict[str, int]) -> None:
    root.mkdir(parents=True, exist_ok=False)
    final._write_json(
        root / "run.json",
        {
            "schema_version": 1,
            "kind": KIND,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "script_commit": script_commit,
            "script_sha256": final.sha256_path(Path(__file__).resolve()),
            "final_script_sha256": final.sha256_path(Path(final.__file__).resolve()),
            "image_reference": os.environ.get("DGKV_IMAGE_REFERENCE"),
            "source_commit": os.environ.get("DGKV_SOURCE_COMMIT"),
            "gpu": final._gpu_identity(),
            "protocol": protocol(strides),
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--script-commit", required=True)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--output", type=Path, help="a new diagnostic root (default: a timestamped one)")
    target.add_argument("--resume", type=Path, help="continue a diagnostic root with its recorded strides")
    parser.add_argument("--gsm8k-stride", type=int, default=DEFAULT_STRIDES["gsm8k"])
    parser.add_argument("--humaneval-stride", type=int, default=DEFAULT_STRIDES["humaneval"])
    parser.add_argument("--child-execution", choices=[EXECUTION.name], help=argparse.SUPPRESS)
    parser.add_argument("--attempt", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.child_execution:
        # As the final run's children do: leave without interpreter
        # finalization, which otherwise hangs on the live engine.
        try:
            _measure(args.resume, args.script_commit, args.attempt)
        except Exception:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        os._exit(0)

    if args.resume is not None:
        root = args.resume
        run_path = root / "run.json"
        if not run_path.is_file() or json.loads(run_path.read_text(encoding="utf-8")).get("kind") != KIND:
            parser.error(f"{root} is not an attention-causality root")
        (root / "done").unlink(missing_ok=True)
    else:
        strides = {"gsm8k": args.gsm8k_stride, "humaneval": args.humaneval_stride}
        if min(strides.values()) < 1:
            parser.error("strides must be at least 1")
        root = args.output
        if root is None:
            persistent = os.environ.get("DGKV_PERSISTENT_ROOT")
            if not persistent:
                parser.error("pass --output or set DGKV_PERSISTENT_ROOT")
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            root = Path(persistent) / "artifacts" / f"attention-causality-{stamp}"
        _new_run(root, args.script_commit, strides)
    succeeded = final.run(
        root,
        [EXECUTION],
        args.script_commit,
        run_child=functools.partial(final._run_child, script=Path(__file__).resolve()),
    )
    print(f"wrote {root}", flush=True)
    return 0 if succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
