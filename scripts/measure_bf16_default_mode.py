"""Measure KV_BF16 in vLLM's default execution mode: torch.compile and CUDA graphs.

Operational study, never a formal result.  The formal comparison runs both
cache modes eagerly (AGENTS.md); this measures ``KV_BF16`` as vLLM runs it by
default.  The engine is the experiment worker's (``_initialize_engine``) with
one change, ``enforce_eager=False``.  At the pinned revision that resolves to
Inductor with ``FULL_AND_PIECEWISE`` graphs, so every 256-token denoise or
commit step replays one full CUDA graph.

Each execution runs in its own fresh process, as the experiment runs its
stages:

- ``default``: the pinned PG-19 generation, one warmup and three timed
  repeats, then every fourth GSM8K and HumanEval example in the same engine;
- ``eager``: the formal configuration on the same PG-19 generation, a control
  showing this session reproduces the formal run's timing;
- ``default-control``: vLLM's default mode with its automatic MoE kernel, on
  the PG-19 generation only, the same-session control when ``--moe-backend``
  forces another MoE kernel on ``default``.

Telemetry records per-step CUDA Events (``DGKV_V1_TELEMETRY_PROFILE=1``).
Under full graphs and async scheduling nothing guarantees a step's host
window covers the step, so a forward's time comes from the request clock,
with those events beside it.
``scripts/report_bf16_default_mode.py`` does that analysis locally.

It runs on an unchanged image: copy the committed script to the pod and pass
its commit, which is recorded beside its sha256.

    python3 measure_bf16_default_mode.py --script-commit <sha> [--output DIR]
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CONFIG = Path("/opt/dgkv/configs/h100_fp8_int4.yaml")
MODE = "KV_BF16"
# The default execution runs first: it is the one that has never run, so a
# failure there ends the study before the control spends any pod time.
EXECUTIONS = ("default", "eager", "default-control")
DEFAULT_EXECUTIONS = ("default", "eager")
PG19_WARMUPS = 1
PG19_REPEATS = 3
# 25% of each benchmark: every fourth example, spread over the whole split.
SUBSET_STRIDE = 4
CHILD_TIMEOUT_SECONDS = {"default": 40 * 60, "eager": 15 * 60, "default-control": 20 * 60}
GPU_RELEASE_TIMEOUT_SECONDS = 180
PROGRESS_INTERVAL = 25


def subset_indices(examples: int) -> list[int]:
    """Every ``SUBSET_STRIDE``-th example index, starting at zero."""
    return list(range(0, examples, SUBSET_STRIDE))


def require_bf16(mode: str) -> None:
    """Only the BF16 cache may run with CUDA graphs.

    The INT4 backend declares ``UNIFORM_BATCH`` graph support, but its prefix
    read plans its chunk loop on the host from each step's prefix length.  A
    captured graph would replay whichever chunk count it saw at capture.
    """
    if mode != MODE:
        raise ValueError(
            f"{mode} cannot run under CUDA graphs: the INT4 prefix read plans its "
            "chunks on the host, which a captured graph would freeze"
        )


def default_mode_llm(llm_class: Any, moe_backend: str = "auto") -> Any:
    """Wrap ``vllm.LLM`` so the worker's engine runs in vLLM's default mode.

    Every other engine argument stays exactly as the formal configuration
    builds it; only the eager policy the configuration forces is lifted, and
    the MoE kernel is forced only when ``moe_backend`` names one.
    """

    def build(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("enforce_eager") is not True:
            raise RuntimeError("expected the formal engine arguments, which force eager")
        kwargs["enforce_eager"] = False
        if moe_backend != "auto":
            kwargs["moe_backend"] = moe_backend
        return llm_class(*args, **kwargs)

    return build


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _gpu_identity() -> dict[str, Any]:
    fields = ("name", "uuid", "serial", "pci.bus_id", "driver_version")
    try:
        completed = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        values = [value.strip() for value in completed.stdout.strip().splitlines()[0].split(",")]
    except (OSError, IndexError, subprocess.SubprocessError) as error:
        return {"available": False, "error": f"{type(error).__name__}: {error}"}
    return {"available": True, **dict(zip(fields, values, strict=False))}


def _compilation(llm: Any) -> dict[str, Any]:
    """The engine's compile and graph settings, as the front end resolved them.

    The worker resolves the final graph mode and capture sizes itself; its
    log lines, kept in ``child.log``, are the authority for those.
    """
    vllm_config = llm.llm_engine.vllm_config
    compilation = vllm_config.compilation_config
    values: dict[str, Any] = {"enforce_eager": bool(vllm_config.model_config.enforce_eager)}
    for name in (
        "mode",
        "cudagraph_mode",
        "cudagraph_capture_sizes",
        "max_cudagraph_capture_size",
        "custom_ops",
        "splitting_ops",
        "use_inductor_graph_partition",
    ):
        value = getattr(compilation, name, None)
        values[name] = value if isinstance(value, bool | int | float | list | type(None)) else str(value)
    values["async_scheduling"] = getattr(vllm_config.scheduler_config, "async_scheduling", None)
    return values


def _run_benchmark(
    benchmark: str,
    worker: Any,
    config: Any,
    quality: dict[str, Any],
    telemetry_path: Path,
    output: Path,
) -> dict[str, Any]:
    """Generate and score this benchmark's subset exactly as its quality stage does."""
    if benchmark == "gsm8k":
        all_rows, lock = worker._gsm8k_rows(config)
        expected = config.gsm8k_expected_examples
    else:
        all_rows, lock = worker._humaneval_rows(config)
        expected = config.humaneval_expected_examples
    by_index = {int(row["index"]): row for row in all_rows}
    if sorted(by_index) != list(range(expected)):
        raise RuntimeError(f"{benchmark} lock indices are not 0..{expected - 1}")
    indices = subset_indices(expected)
    path = output / f"{benchmark}_per_example.jsonl"
    started = time.monotonic()
    correct = 0
    terminations: Counter[str] = Counter()
    for done, index in enumerate(indices, start=1):
        row = by_index[index]
        if benchmark == "gsm8k":
            message = worker._gsm8k_user_message(str(row["question"]))
        else:
            message = worker._humaneval_user_message(str(row["prompt"]))
        request, completion, prompt_ids = worker._generate_chat_request(
            quality, message, f"{benchmark} row {index}"
        )
        # Raises if a KV_BF16 request reports INT4 behavior: the wrong cache ran.
        evidence = worker._completion_evidence(
            request,
            completion,
            prompt_ids,
            mode=MODE,
            config=config,
            telemetry_path=telemetry_path,
        )
        telemetry = worker._load_telemetry_record(
            telemetry_path, evidence["telemetry_request_id"]
        )
        record: dict[str, Any] = {"index": index, "benchmark": benchmark}
        if benchmark == "gsm8k":
            predicted, method = worker._extract_gsm8k_answer(evidence["generated_text"])
            answer = worker._quality_expected_answer(row)
            record.update(
                {
                    "question_sha256": worker._quality_question_sha256(row),
                    "expected_answer": answer,
                    "predicted_answer": predicted,
                    "extraction_method": method,
                    "exact_match": predicted == answer,
                }
            )
        else:
            entry_point = str(row["entry_point"])
            extracted = worker._extract_code_completion(evidence["generated_text"], entry_point)
            passed, error = worker._execute_code_sandbox(
                worker._humaneval_program(str(row["prompt"]), extracted, str(row["test"]), entry_point),
                timeout_seconds=config.humaneval_execution_timeout,
            )
            record.update(
                {
                    "task_id": row["task_id"],
                    "passed": passed,
                    "exact_match": passed,
                    "error_message": error,
                    "extracted_code": extracted,
                }
            )
        record.update(evidence)
        record["telemetry"] = telemetry
        record["formal_result"] = False
        _append_jsonl(path, record)
        correct += int(record["exact_match"])
        terminations[str(record["termination_kind"])] += 1
        if done % PROGRESS_INTERVAL == 0 or done == len(indices):
            print(
                f"[{benchmark}] {done}/{len(indices)} correct={correct} "
                f"elapsed={time.monotonic() - started:.0f}s",
                flush=True,
            )
    return {
        "examples": len(indices),
        "subset": f"index % {SUBSET_STRIDE} == 0 of {expected}",
        "correct": correct,
        "accuracy": correct / len(indices),
        "termination_kinds": dict(sorted(terminations.items())),
        "lock_sha256": lock.get("sha256"),
        "per_example_file": path.name,
        "wall_seconds": time.monotonic() - started,
    }


def _measure(execution: str, output: Path, script_commit: str, moe_backend: str) -> dict[str, Any]:
    sys.path.insert(0, "/opt/dgkv/src")
    output.mkdir(parents=True, exist_ok=True)
    telemetry_path = output / "vllm_telemetry.jsonl"
    # Per-step CUDA Events, recorded outside any graph, without the
    # attention-component events that would add work to every layer.
    os.environ["DGKV_V1_TELEMETRY_PATH"] = str(telemetry_path)
    os.environ["DGKV_V1_TELEMETRY_PROFILE"] = "1"
    os.environ["DGKV_PROFILE_COMPONENTS"] = "0"

    import vllm
    from vllm import SamplingParams

    from dgkv.int4_runtime import experiment_worker as worker
    from dgkv.int4_runtime.config import load_h100_int4_config

    config = load_h100_int4_config(CONFIG)
    if execution != "eager":
        # ``_initialize_engine`` imports ``LLM`` from vllm when it is called.
        vllm.LLM = default_mode_llm(
            vllm.LLM, moe_backend if execution == "default" else "auto"
        )
    started = time.monotonic()
    initialized = worker._initialize_engine(
        config, MODE, output, min_output_tokens=config.min_output_tokens
    )
    init_seconds = time.monotonic() - started
    compilation = _compilation(initialized["llm"])
    runtime = dict(initialized["runtime"])
    # ``_initialize_engine`` records the formal eager policy unconditionally.
    runtime["enforce_eager"] = compilation["enforce_eager"]
    runtime["cuda_graph_replay"] = not compilation["enforce_eager"]
    capture: dict[str, Any] = {
        "schema_version": 1,
        "kind": "bf16_default_mode_measurement",
        "formal_result": False,
        "execution": execution,
        "mode": MODE,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "script_commit": script_commit,
        "script_sha256": _sha256(Path(__file__).resolve()),
        "engine_init_seconds": init_seconds,
        "moe_backend": moe_backend if execution == "default" else "auto",
        "compilation": compilation,
        "runtime": runtime,
        "telemetry_file": telemetry_path.name,
    }
    worker.atomic_write_json(output / "capture.json", capture)

    generations = output / "pg19_generations.jsonl"
    summaries = []
    for repeat in range(PG19_WARMUPS + PG19_REPEATS):
        gpu_before = worker._gpu_state()
        generation = worker._one_generation(initialized, config, telemetry_path)
        gpu_after = worker._gpu_state()
        record = {
            "repeat": repeat,
            "warmup": repeat < PG19_WARMUPS,
            "formal_result": False,
            "gpu_state": {"before": gpu_before, "after": gpu_after},
            **generation,
        }
        # Evidence first: keep what was generated before any check can raise.
        _append_jsonl(generations, record)
        print(
            f"[pg19 {execution}] repeat {repeat}: {generation['finalized_output_tokens']} "
            f"tokens, request {generation['generation_wall_seconds']:.3f}s",
            flush=True,
        )
        worker._assert_minimum_output(config, generation)
        worker._assert_int4_runtime_contract(MODE, generation["telemetry"])
        summaries.append(
            {
                key: record.get(key)
                for key in (
                    "repeat",
                    "warmup",
                    "request_id",
                    "finalized_output_tokens",
                    "termination_kind",
                    "generation_wall_seconds",
                    "generated_token_ids_sha256",
                )
            }
        )
    capture["pg19_generations"] = summaries

    if execution == "default":
        # The quality stages' sampling: natural EOS from token one.
        sampling = SamplingParams(
            min_tokens=0,
            max_tokens=config.max_output_tokens,
            ignore_eos=False,
            seed=config.seed,
            stop_token_ids=list(config.eos_token_ids),
        )
        quality = {**initialized, "sampling": sampling}
        capture["benchmarks"] = {
            benchmark: _run_benchmark(benchmark, worker, config, quality, telemetry_path, output)
            for benchmark in ("gsm8k", "humaneval")
        }
    capture["completed_at_utc"] = datetime.now(UTC).isoformat()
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
    raise RuntimeError("the GPU still has compute processes after the previous execution")


def _run_child(execution: str, output: Path, script_commit: str, moe_backend: str) -> int | str:
    child_output = output / f"{MODE}-{execution}"
    child_output.mkdir(parents=True, exist_ok=True)
    with (child_output / "child.log").open("w", encoding="utf-8") as log:
        child = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--script-commit",
                script_commit,
                "--child-execution",
                execution,
                "--moe-backend",
                moe_backend,
                "--output",
                str(child_output),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            returncode: int | str = child.wait(timeout=CHILD_TIMEOUT_SECONDS[execution])
        except subprocess.TimeoutExpired:
            returncode = "timeout"
        # Reap an orphaned EngineCore, or a hung child, with its whole group.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()
    return returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--script-commit", required=True)
    parser.add_argument("--mode", default=MODE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--executions", default=",".join(DEFAULT_EXECUTIONS))
    parser.add_argument(
        "--moe-backend",
        default="auto",
        help="MoE kernel for the default execution; the controls keep vLLM's choice",
    )
    parser.add_argument("--child-execution", choices=EXECUTIONS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        require_bf16(args.mode)
    except ValueError as error:
        parser.error(str(error))

    if args.child_execution:
        # Leave without interpreter finalization: the live engine otherwise
        # hangs teardown with the GPU still held.
        try:
            _measure(args.child_execution, args.output, args.script_commit, args.moe_backend)
        except Exception:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        os._exit(0)

    executions = [name.strip() for name in args.executions.split(",") if name.strip()]
    unknown = sorted(set(executions) - set(EXECUTIONS))
    if unknown:
        parser.error(f"unsupported executions: {unknown}")
    output = args.output
    if output is None:
        root = os.environ.get("DGKV_PERSISTENT_ROOT")
        if not root:
            parser.error("pass --output or set DGKV_PERSISTENT_ROOT")
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output = Path(root) / "diagnostics" / f"bf16-default-mode-{stamp}"
    output.mkdir(parents=True, exist_ok=True)
    run = {
        "schema_version": 1,
        "kind": "bf16_default_mode_measurement",
        "formal_result": False,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "script_commit": args.script_commit,
        "script_sha256": _sha256(Path(__file__).resolve()),
        "image_reference": os.environ.get("DGKV_IMAGE_REFERENCE"),
        "source_commit": os.environ.get("DGKV_SOURCE_COMMIT"),
        "gpu": _gpu_identity(),
        "mode": MODE,
        "executions": executions,
        "moe_backend": args.moe_backend,
        "pg19": {"warmups": PG19_WARMUPS, "timed_repeats": PG19_REPEATS},
        "subset_stride": SUBSET_STRIDE,
        "exits": {},
    }
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    failed = False
    for execution in executions:
        _wait_for_idle_gpu()
        print(f"== {execution} {datetime.now(UTC).isoformat()}", flush=True)
        returncode = _run_child(execution, output, args.script_commit, args.moe_backend)
        print(f"== {execution} exit={returncode}", flush=True)
        run["exits"][execution] = returncode
        (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        if returncode != 0:
            failed = True
            # Without the default execution the control has nothing to control.
            break
    (output / "done").write_text(json.dumps(run["exits"]) + "\n", encoding="utf-8")
    print(f"wrote {output}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
