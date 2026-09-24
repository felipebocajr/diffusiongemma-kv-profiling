"""Run the final benchmarks: KV_BF16 and INT4_CANVAS256 with thinking enabled.

This produces the research's final result.  Three configurations each generate
the complete GSM8K test split (1,319 examples) and HumanEval (164) with the
model's thinking mode on, and time one forward on the pinned PG-19 prompt:

- ``bf16-default``: ``KV_BF16`` in vLLM's default mode (Inductor with
  ``FULL_AND_PIECEWISE`` CUDA graphs);
- ``int4-eager``: ``INT4_CANVAS256``, eager.  A captured graph would replay the
  chunk count its host-planned prefix read saw at capture;
- ``bf16-eager``: ``KV_BF16``, eager.

All three force vLLM's Triton MoE kernel, so each pairwise comparison changes
one factor: default against eager isolates the execution mode, and BF16 eager
against INT4 isolates the cache format.

Two gates run first, and if either fails, the run stops:

- ``attention-gate`` proves FlashAttention-4 honors DiffusionGemma's
  per-request causal flag with the exact arguments both caches pass, and that
  the image carries the four fixes behind that (vllm#46659, vllm#51994,
  flash-attention#154, and the stopping rule's argmax check, vLLM b136cc2).
  The pinned vLLM ignored the flag, so every prompt prefill and canvas commit
  attended bidirectionally; it starts no engine.
- ``int4-validate``: the formal gates proved the INT4 reader only up to the
  pinned 5,120-token context, so this runs ``INT4_DEQUANT_BF16_VALIDATE`` on the
  PG-19 prompt extended to the longest context used here, comparing the timed
  rebuilt reader with the materialized reference at every forward and layer.

Each benchmark execution also checks, after its first examples, that a full
canvas takes the few denoising steps an honored flag gives, not the many an
ignored one did.

The engine is the experiment worker's (``_initialize_engine``) on the release
image; the pinned configuration file is never edited.  Every departure from
it -- context length, output lengths, MoE kernel, graph policy -- is applied
here and recorded in ``run.json`` and in each execution's capture.

Each execution runs in its own fresh process.  Every attempt writes its own
telemetry file, and a resumed run skips completed executions and the
examples already recorded:

    python3 run_final_benchmarks.py --script-commit <sha> [--output DIR]
    python3 run_final_benchmarks.py --script-commit <sha> --resume DIR

``scripts/report_final_run.py`` does the analysis locally.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

IMAGE_ROOT = Path("/opt/dgkv")
CONFIG = IMAGE_ROOT / "configs" / "h100_fp8_int4.yaml"
IMAGE_SOURCE = str(IMAGE_ROOT / "src")

CACHE_MODE_BF16 = "KV_BF16"
CACHE_MODE_DIRECT = "INT4_CANVAS256"
CACHE_MODE_VALIDATE = "INT4_DEQUANT_BF16_VALIDATE"

# The pinned PG-19 lock, and the longest context any request here can reach:
# a quality prompt shorter than 1,024 tokens plus the 8,192-token limit.
PROMPT_TOKENS = 4096
MAX_MODEL_LEN = 9216
T_FWD_OUTPUT_TOKENS = 2048
GATE_OUTPUT_TOKENS = MAX_MODEL_LEN - PROMPT_TOKENS
QUALITY_MAX_TOKENS = 8192
MOE_BACKEND = "triton"
PG19_WARMUPS = 1
PG19_REPEATS = 5

# Gemma 4 chat-template tokens: the system turn's thinking switch, and the
# channel that wraps the thought ahead of the answer.
THINK_TOKEN = 98
CHANNEL_OPEN = 100
CHANNEL_CLOSE = 101
# Abort when none of an attempt's first answers opens a thought channel: the
# template did not switch thinking on, and every later request would be wasted.
THINKING_GUARD_EXAMPLES = 8

BENCHMARKS = ("gsm8k", "humaneval")
PROGRESS_INTERVAL = 25
HEARTBEAT_SECONDS = 300
SILENCE_TIMEOUT_SECONDS = 20 * 60
CHILD_POLL_SECONDS = 30
GPU_RELEASE_TIMEOUT_SECONDS = 180
TELEMETRY_TIMEOUT_SECONDS = 30.0

CANVAS_TOKENS = 256
# The fixes this run's image carries: patches/vllm/0006 and the FA4 overlay.
ATTENTION_FIXES = (
    {"id": "vllm#46659", "fix": "global layers call FA4 in its causal mode, the one that reads the per-request flag"},
    {"id": "flash-attention#154", "fix": "FA4's local (sliding-window) mask reads the per-request flag"},
    {"id": "vllm#51994", "fix": "the flag is an int32 buffer updated in place, so FULL CUDA graphs read it live"},
    {"id": "vllm b136cc2", "fix": "adaptive stopping also requires the argmax to repeat (Algorithm 1, line 18)"},
)
# With the flag honored, a full canvas took about 11 denoising steps in the
# Triton diagnostic; with it ignored, about 26.  A mean above this over an
# attempt's first examples means the fix is not in effect.
STEP_GUARD_EXAMPLES = 32
STEP_GUARD_MAX_STEPS = 16.0


class Execution(NamedTuple):
    name: str
    mode: str
    graphs: bool
    benchmarks: bool
    timeout_seconds: int


ATTENTION_GATE = "attention-gate"
ATTENTION_GATE_MODE = "FA4_DYNAMIC_CAUSAL"
GATE = "int4-validate"
GATES = (ATTENTION_GATE, GATE)
# The gates first; then the configuration whose graphs have never been captured
# at this context length; then the slowest one, so a late failure costs least.
EXECUTIONS = (
    Execution(ATTENTION_GATE, ATTENTION_GATE_MODE, graphs=False, benchmarks=False, timeout_seconds=30 * 60),
    Execution(GATE, CACHE_MODE_VALIDATE, graphs=False, benchmarks=False, timeout_seconds=45 * 60),
    Execution("bf16-default", CACHE_MODE_BF16, graphs=True, benchmarks=True, timeout_seconds=3 * 3600),
    Execution("int4-eager", CACHE_MODE_DIRECT, graphs=False, benchmarks=True, timeout_seconds=6 * 3600),
    Execution("bf16-eager", CACHE_MODE_BF16, graphs=False, benchmarks=True, timeout_seconds=4 * 3600),
)
BY_NAME = {execution.name: execution for execution in EXECUTIONS}


class FinalRunError(RuntimeError):
    """Raised when a final-run contract is violated."""


def protocol() -> dict[str, Any]:
    """Everything this run changes relative to the pinned configuration."""
    return {
        "thinking": True,
        "chat_template_kwargs": {"enable_thinking": True},
        "max_model_len": MAX_MODEL_LEN,
        "max_num_batched_tokens": MAX_MODEL_LEN,
        "moe_backend": MOE_BACKEND,
        "t_fwd": {
            "prompt": "pinned PG-19 lock, unchanged: 4,096 tokens without thinking",
            "prompt_tokens": PROMPT_TOKENS,
            "output_tokens": T_FWD_OUTPUT_TOKENS,
            "warmups": PG19_WARMUPS,
            "timed_repeats": PG19_REPEATS,
        },
        "gate": {
            "execution": GATE,
            "mode": CACHE_MODE_VALIDATE,
            "output_tokens": GATE_OUTPUT_TOKENS,
            "context_tokens": PROMPT_TOKENS + GATE_OUTPUT_TOKENS,
        },
        "quality": {"min_tokens": 0, "max_tokens": QUALITY_MAX_TOKENS, "benchmarks": list(BENCHMARKS)},
        "telemetry": {"profile_cuda": True, "profile_components": False},
        "attention": {
            "fixes": [dict(fix) for fix in ATTENTION_FIXES],
            "gate": ATTENTION_GATE,
            "step_guard": {
                "examples": STEP_GUARD_EXAMPLES,
                "max_mean_steps_per_full_canvas": STEP_GUARD_MAX_STEPS,
            },
        },
        "executions": [execution._asdict() for execution in EXECUTIONS],
    }


def final_config(base: Any) -> Any:
    """The pinned configuration at this run's context length.

    Chunked prefill stays off, which requires the batch budget to cover the
    whole context.  The INT4 metadata sizes itself from ``max_model_len``.
    """
    return dataclasses.replace(
        base, max_model_len=MAX_MODEL_LEN, max_num_batched_tokens=MAX_MODEL_LEN
    )


def output_config(config: Any, *, min_tokens: int, max_tokens: int) -> Any:
    """The configuration a phase's output contract checks against."""
    return dataclasses.replace(config, min_output_tokens=min_tokens, max_output_tokens=max_tokens)


def require_eager_for_int4(mode: str, graphs: bool) -> None:
    """Only the BF16 cache may run under CUDA graphs.

    The INT4 backend declares ``UNIFORM_BATCH`` graph support, but its prefix
    read plans its chunk loop on the host from each step's prefix length; a
    captured graph would replay whichever chunk count it saw at capture.
    """
    if graphs and mode != CACHE_MODE_BF16:
        raise FinalRunError(f"{mode} cannot run under CUDA graphs")


def engine_llm(
    llm_class: Any,
    *,
    graphs: bool,
    moe_backend: str,
    record: dict[str, Any] | None = None,
) -> Callable[..., Any]:
    """Wrap ``vllm.LLM`` so the worker's engine gets this run's policy.

    ``_initialize_engine`` builds the formal arguments, which force eager, and
    refuses anything else before constructing the engine; the wrapper then
    sets the graph policy and the MoE kernel, and keeps what it passed.
    """

    def build(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("enforce_eager") is not True:
            raise FinalRunError("expected the formal engine arguments, which force eager")
        kwargs["enforce_eager"] = not graphs
        kwargs["moe_backend"] = moe_backend
        if record is not None:
            record.clear()
            record.update(kwargs)
        return llm_class(*args, **kwargs)

    return build


def thinking_prompt_ids(tokenizer: Any, user_message: str) -> list[int]:
    """Render one user turn with thinking switched on, as the report evaluates it.

    Both the RedHat and the Google template open a system turn holding
    ``<|think|>`` for ``enable_thinking=True``; the rest is the formal
    quality prompt, unchanged.
    """
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    ids = [int(value) for value in tokenizer.encode(str(text), add_special_tokens=False)]
    if THINK_TOKEN not in ids:
        raise FinalRunError("the chat template did not insert <|think|>: thinking is off")
    return ids


def split_answer(token_ids: list[int]) -> tuple[str, list[int], int]:
    """Separate the thought channel from the answer that follows it.

    Returns the thinking state, the answer's token ids, and how many tokens
    the thinking took.  vLLM's decoded text drops both channel markers, which
    are special tokens, and so fuses the thought with the answer; the split
    has to happen on ids.  A thought that never closes leaves no answer.
    """
    if CHANNEL_CLOSE in token_ids:
        end = len(token_ids) - 1 - token_ids[::-1].index(CHANNEL_CLOSE)
        return "closed", token_ids[end + 1 :], end + 1
    if CHANNEL_OPEN in token_ids:
        return "unterminated", [], len(token_ids)
    return "absent", list(token_ids), 0


class TelemetryTail:
    """Read the engine's JSONL telemetry incrementally, by request id.

    The worker's loader re-reads the whole file per request, which grows
    quadratic over a full benchmark once every record carries its steps.
    This keeps a byte offset and holds back a trailing partial line until the
    engine finishes writing it.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.partial = b""
        self.records: dict[str, dict[str, Any]] = {}

    def _read(self) -> None:
        if not self.path.is_file():
            return
        with self.path.open("rb") as handle:
            handle.seek(self.offset)
            data = handle.read()
        self.offset += len(data)
        lines = (self.partial + data).split(b"\n")
        self.partial = lines.pop()
        for line in lines:
            if line.strip():
                record = json.loads(line)
                self.records[str(record["request_id"])] = record

    def _take(self, request_id: str) -> dict[str, Any] | None:
        if request_id in self.records:
            return self.records.pop(request_id)
        # vLLM suffixes the engine's id (``0-a9efaf16``) where the output says ``0``.
        prefix = f"{request_id}-"
        for key in list(self.records):
            if key.startswith(prefix):
                return self.records.pop(key)
        return None

    def find(self, request_id: str, timeout_seconds: float = TELEMETRY_TIMEOUT_SECONDS) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_seconds
        while True:
            self._read()
            record = self._take(request_id)
            if record is not None:
                return record
            if time.monotonic() >= deadline:
                raise FinalRunError(f"no telemetry for request {request_id!r} in {self.path}")
            time.sleep(0.05)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def completed_indices(path: Path) -> set[int]:
    return {int(record["index"]) for record in read_jsonl(path)}


def pg19_complete(path: Path) -> bool:
    """Whether one attempt recorded the warmup and every timed repeat."""
    repeats: dict[int, set[int]] = {}
    for record in read_jsonl(path):
        repeats.setdefault(int(record["attempt"]), set()).add(int(record["repeat"]))
    wanted = set(range(PG19_WARMUPS + PG19_REPEATS))
    return any(wanted <= seen for seen in repeats.values())


_ATTEMPT = re.compile(r"_attempt_(\d{2,})\.")


def next_attempt(directory: Path) -> int:
    """One more than any attempt number a file in ``directory`` carries."""
    numbers = [
        int(match.group(1))
        for path in (directory.iterdir() if directory.is_dir() else ())
        if (match := _ATTEMPT.search(path.name))
    ]
    return max(numbers, default=0) + 1


def selected_executions(names: Iterable[str]) -> list[Execution]:
    chosen = [name.strip() for name in names if name.strip()]
    unknown = sorted(set(chosen) - set(BY_NAME))
    if unknown:
        raise FinalRunError(f"unsupported executions: {unknown}")
    # Always in the canonical order, whatever order the names came in.
    return [execution for execution in EXECUTIONS if execution.name in chosen]


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_checksums(root: Path) -> Path:
    """``sha256sum -c`` format over every file in the run, written last."""
    target = root / "SHA256SUMS"
    lines = [
        f"{sha256_path(path)}  {path.relative_to(root).as_posix()}"
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != target
    ]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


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
    """The engine's compile and graph settings, as the front end resolved them."""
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


# ``_one_generation`` also derives throughputs this study no longer reports
# (observed TPS, host-window forward time); the record keeps only evidence.
_GENERATION_EVIDENCE = (
    "finalized_output_tokens",
    "canvases",
    "denoising_forwards",
    "causal_encoder_forwards",
    "generation_wall_seconds",
    "llm_generate_return_wall_seconds",
    "request_id",
    "finish_reason",
    "stop_reason",
    "termination_kind",
    "generated_token_ids",
    "generated_token_ids_sha256",
    "generated_text",
    "telemetry",
)


def generation_evidence(generation: dict[str, Any]) -> dict[str, Any]:
    return {key: generation[key] for key in _GENERATION_EVIDENCE if key in generation}


def _e2e_seconds(telemetry: dict[str, Any]) -> float:
    prefill = telemetry.get("prefill_cuda_seconds", telemetry.get("prefill_wall_seconds", 0.0))
    return float(telemetry["request_wall_seconds"]) - float(prefill)


def full_canvas_steps(telemetry: dict[str, Any]) -> list[int]:
    """Denoising steps of each canvas that committed all 256 of its tokens.

    Read from each commit step's ``step_in_canvas``.  A request without
    per-step telemetry contributes nothing; the report refuses such rows.
    """
    return [
        int(step["step_in_canvas"])
        for step in telemetry.get("steps") or ()
        if step["phase"] == "causal_append" and int(step["finalized_tokens"]) == CANVAS_TOKENS
    ]


def check_step_guard(guard: Counter[str]) -> None:
    """Stop an execution whose canvases take as many steps as the unfixed image.

    Called once, after an attempt's first ``STEP_GUARD_EXAMPLES`` examples.
    """
    canvases = guard["full_canvases"]
    if not canvases:
        print(f"[step-guard] no full canvas in the first {STEP_GUARD_EXAMPLES} examples; not judged", flush=True)
        return
    mean = guard["full_canvas_steps"] / canvases
    print(f"[step-guard] {mean:.1f} denoising steps per full canvas over {canvases} canvases", flush=True)
    if mean > STEP_GUARD_MAX_STEPS:
        raise FinalRunError(
            f"the first {STEP_GUARD_EXAMPLES} examples took {mean:.1f} denoising steps per full canvas, "
            f"more than {STEP_GUARD_MAX_STEPS:g}: FA4 is not honoring the per-request causal flag"
        )


def _score(
    benchmark: str,
    worker: Any,
    row: dict[str, Any],
    state: str,
    answer_text: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    """Score the answer exactly as the formal quality stages do."""
    if benchmark == "gsm8k":
        predicted, method = worker._extract_gsm8k_answer(answer_text)
        expected = worker._quality_expected_answer(row)
        return {
            "question_sha256": worker._quality_question_sha256(row),
            "expected_answer": expected,
            "predicted_answer": predicted,
            "extraction_method": method,
            "exact_match": predicted == expected,
        }
    entry_point = str(row["entry_point"])
    if state == "unterminated":
        # No answer to run: the whole budget went to a thought that never closed.
        return {
            "task_id": row["task_id"],
            "passed": False,
            "exact_match": False,
            "error_message": "no answer: the thought channel never closed",
            "extracted_code": "",
        }
    extracted = worker._extract_code_completion(answer_text, entry_point)
    passed, error = worker._execute_code_sandbox(
        worker._humaneval_program(str(row["prompt"]), extracted, str(row["test"]), entry_point),
        timeout_seconds=timeout_seconds,
    )
    return {
        "task_id": row["task_id"],
        "passed": passed,
        "exact_match": passed,
        "error_message": error,
        "extracted_code": extracted,
    }


def prepare_benchmark(benchmark: str, *, worker: Any, base: Any, tokenizer: Any) -> dict[str, Any]:
    """Load one benchmark's lock and render every prompt before any generation.

    Each prompt must leave room for the full output limit within
    ``MAX_MODEL_LEN``; checking all of them up front fails in seconds, not an
    hour into the run.
    """
    if benchmark == "gsm8k":
        rows, lock = worker._gsm8k_rows(base)
        expected = int(base.gsm8k_expected_examples)
    else:
        rows, lock = worker._humaneval_rows(base)
        expected = int(base.humaneval_expected_examples)
    by_index = {int(row["index"]): row for row in rows}
    if sorted(by_index) != list(range(expected)):
        raise FinalRunError(f"{benchmark} lock indices are not 0..{expected - 1}")
    prompts = {}
    for index, row in by_index.items():
        if benchmark == "gsm8k":
            message = worker._gsm8k_user_message(str(row["question"]))
        else:
            message = worker._humaneval_user_message(str(row["prompt"]))
        prompts[index] = thinking_prompt_ids(tokenizer, message)
    longest = max(len(ids) for ids in prompts.values())
    if longest + QUALITY_MAX_TOKENS > MAX_MODEL_LEN:
        raise FinalRunError(
            f"a {benchmark} prompt has {longest} tokens; with {QUALITY_MAX_TOKENS} output tokens "
            f"it exceeds max_model_len {MAX_MODEL_LEN}"
        )
    return {
        "benchmark": benchmark,
        "expected": expected,
        "rows": by_index,
        "prompts": prompts,
        "lock_sha256": lock.get("sha256"),
        "longest_prompt_tokens": longest,
    }


def _run_benchmark(
    prepared: dict[str, Any],
    *,
    worker: Any,
    base: Any,
    quality_config: Any,
    mode: str,
    initialized: dict[str, Any],
    tail: TelemetryTail,
    directory: Path,
    attempt: int,
    guard: Counter[str],
) -> dict[str, Any]:
    """Generate and score every prepared example of one benchmark not yet recorded.

    The final run prepares every example; a diagnostic may prepare a subset.
    """
    benchmark = prepared["benchmark"]
    by_index = prepared["rows"]
    selected = sorted(by_index)
    path = directory / f"{benchmark}.jsonl"
    previous = read_jsonl(path)
    done = {int(record["index"]) for record in previous}
    pending = [index for index in selected if index not in done]
    violations = sum(1 for record in previous if record.get("int4_contract_violation"))
    limit = worker._int4_violation_limit(len(selected))
    tokenizer = initialized["tokenizer"]
    tally: Counter[str] = Counter()
    started = time.monotonic()
    last_print = started
    print(f"[{benchmark}] {len(done)} recorded, {len(pending)} to generate", flush=True)
    for position, index in enumerate(pending, start=1):
        row = by_index[index]
        prompt_ids = prepared["prompts"][index]
        outputs = initialized["llm"].generate(
            {"prompt_token_ids": prompt_ids}, initialized["sampling"], use_tqdm=False
        )
        if len(outputs) != 1 or len(outputs[0].outputs) != 1:
            raise FinalRunError(f"{benchmark} row {index} returned an unexpected output count")
        request, completion = outputs[0], outputs[0].outputs[0]
        token_ids = [int(value) for value in completion.token_ids]
        telemetry = tail.find(str(request.request_id))
        violation = None
        try:
            worker._assert_int4_runtime_contract(mode, telemetry)
        except worker.ExperimentWorkerError as error:
            violation = str(error)
        state, answer_ids, thinking_tokens = split_answer(token_ids)
        answer_text = str(tokenizer.decode(answer_ids, skip_special_tokens=True))
        finish_reason = str(getattr(completion, "finish_reason", ""))
        stop_reason = str(getattr(completion, "stop_reason", ""))
        record: dict[str, Any] = {
            "index": index,
            "benchmark": benchmark,
            "attempt": attempt,
            "prompt_tokens": len(prompt_ids),
            "prompt_token_ids_sha256": worker.token_ids_sha256(prompt_ids),
            "generated_token_ids": token_ids,
            "generated_token_ids_sha256": worker.token_ids_sha256(token_ids),
            "finalized_output_tokens": len(token_ids),
            "generated_text": str(completion.text),
            "answer_text": answer_text,
            "thinking": {
                "state": state,
                "thinking_tokens": thinking_tokens,
                "answer_tokens": len(answer_ids),
            },
            "finish_reason": finish_reason,
            "stop_reason": stop_reason,
            "termination_kind": worker._termination_kind(
                token_ids, finish_reason=finish_reason, stop_reason=stop_reason, config=quality_config
            ),
            "telemetry_request_id": str(request.request_id),
            "telemetry": telemetry,
            "int4_contract_violation": violation,
            **_score(benchmark, worker, row, state, answer_text, float(base.humaneval_execution_timeout)),
        }
        # Evidence first: keep what was generated before any check can raise.
        _append_jsonl(path, record)
        if violation is not None:
            # A BF16 request reporting INT4 behavior means the wrong cache ran.
            if mode != CACHE_MODE_DIRECT:
                raise FinalRunError(f"{mode} {benchmark} row {index}: {violation}")
            violations += 1
            if violations > limit:
                raise FinalRunError(
                    f"{benchmark} recorded {violations} INT4 request-contract violations; "
                    f"more than {limit} indicates a systematic runtime defect"
                )
        tally["correct"] += int(bool(record["exact_match"]))
        tally[state] += 1
        tally[str(record["termination_kind"])] += 1
        tally["tokens"] += len(token_ids)
        guard["examples"] += 1
        guard["opened"] += int(state != "absent")
        if guard["examples"] == THINKING_GUARD_EXAMPLES and guard["opened"] == 0:
            raise FinalRunError(
                f"none of the first {THINKING_GUARD_EXAMPLES} answers opened a thought channel"
            )
        if guard["examples"] <= STEP_GUARD_EXAMPLES:
            steps = full_canvas_steps(telemetry)
            guard["full_canvases"] += len(steps)
            guard["full_canvas_steps"] += sum(steps)
            if guard["examples"] == STEP_GUARD_EXAMPLES:
                check_step_guard(guard)
        now = time.monotonic()
        if position % PROGRESS_INTERVAL == 0 or position == len(pending) or now - last_print >= HEARTBEAT_SECONDS:
            last_print = now
            print(
                f"[{benchmark}] {len(done) + position}/{len(selected)} correct={tally['correct']}/{position} "
                f"closed={tally['closed']} unterminated={tally['unterminated']} absent={tally['absent']} "
                f"limit={tally['max_output_tokens']} mean_tokens={tally['tokens'] / position:.0f} "
                f"last_e2e={_e2e_seconds(telemetry):.2f}s elapsed={now - started:.0f}s",
                flush=True,
            )
    return {
        "examples": len(selected),
        "generated_this_attempt": len(pending),
        "lock_sha256": prepared["lock_sha256"],
        "longest_prompt_tokens": prepared["longest_prompt_tokens"],
        "file": path.name,
        "wall_seconds": time.monotonic() - started,
    }


def _pg19(
    *,
    worker: Any,
    initialized: dict[str, Any],
    config: Any,
    mode: str,
    telemetry_path: Path,
    path: Path,
    attempt: int,
    repeats: int,
    output_tokens: int,
) -> None:
    """Generate the pinned PG-19 prompt with a forced output length."""
    for repeat in range(repeats):
        gpu_before = worker._gpu_state()
        generation = worker._one_generation(initialized, config, telemetry_path)
        gpu_after = worker._gpu_state()
        record = {
            "attempt": attempt,
            "repeat": repeat,
            "warmup": repeat < PG19_WARMUPS and repeats > 1,
            "gpu_state": {"before": gpu_before, "after": gpu_after},
            **generation_evidence(generation),
        }
        _append_jsonl(path, record)
        telemetry = generation["telemetry"]
        forwards = int(telemetry["denoising_forwards"]) + int(telemetry["causal_encoder_forwards"])
        print(
            f"[pg19] repeat {repeat}: {generation['finalized_output_tokens']} tokens, "
            f"{forwards} forwards, t_fwd {1000 * _e2e_seconds(telemetry) / forwards:.2f} ms",
            flush=True,
        )
        worker._assert_minimum_output(config, generation)
        worker._assert_int4_runtime_contract(mode, telemetry)
        if int(generation["finalized_output_tokens"]) != output_tokens:
            raise FinalRunError(
                f"PG-19 finalized {generation['finalized_output_tokens']} tokens, not {output_tokens}"
            )


def _attention_gate(root: Path, script_commit: str, attempt: int) -> None:
    """Prove FA4 honors the per-request causal flag, before any engine starts."""
    sys.path.insert(0, IMAGE_SOURCE)
    from dgkv.int4_runtime.causal_gate import run_causal_gate
    from dgkv.int4_runtime.config import load_h100_int4_config

    directory = root / ATTENTION_GATE
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    result = run_causal_gate(load_h100_int4_config(CONFIG))
    result.update(
        {
            "attempt": attempt,
            "script_commit": script_commit,
            "wall_seconds": time.monotonic() - started,
            "completed_at_utc": datetime.now(UTC).isoformat(),
        }
    )
    # Evidence first: the verdict is judged only after it is on disk.
    _write_json(directory / f"attention_gate_attempt_{attempt:02d}.json", result)
    missing = [item["fix"] for item in result["image"]["fixes"] if not item["present"]]
    print(
        f"[attention-gate] {len(result['cases'])} cases, {result['failed_cases']} failed, "
        f"worst {result['max_tolerance_ratio']:.2f}x tolerance, image fixes missing: {missing or 'none'}, "
        f"prefix flag {result.get('prefix_priming', {}).get('flag_dtype', 'unchecked')}",
        flush=True,
    )
    if not result["passed"]:
        failed = [
            f"layer {case['layer_index']} {case['form']} prefix {case['prefix_tokens']} "
            f"causal={case['causal']} splits={case['num_splits']}"
            for case in result["cases"]
            if not case["passed"]
        ]
        raise FinalRunError(f"the FA4 causal gate failed: missing fixes {missing}, failed cases {failed}")
    _write_json(directory / "complete", {"attempt": attempt, "completed_at_utc": result["completed_at_utc"]})


def _measure(execution: Execution, root: Path, script_commit: str, attempt: int) -> None:
    if execution.name == ATTENTION_GATE:
        _attention_gate(root, script_commit, attempt)
        return
    require_eager_for_int4(execution.mode, execution.graphs)
    sys.path.insert(0, IMAGE_SOURCE)
    directory = root / execution.name
    directory.mkdir(parents=True, exist_ok=True)
    telemetry_path = directory / f"vllm_telemetry_attempt_{attempt:02d}.jsonl"
    # Per-step CUDA Events, recorded outside any graph: they time the prefill
    # and give each canvas's denoising steps, without the attention-component
    # events that would add work to every layer.
    os.environ["DGKV_V1_TELEMETRY_PATH"] = str(telemetry_path)
    os.environ["DGKV_V1_TELEMETRY_PROFILE"] = "1"
    os.environ["DGKV_PROFILE_COMPONENTS"] = "0"

    import vllm
    from vllm import SamplingParams

    from dgkv.int4_runtime import experiment_worker as worker
    from dgkv.int4_runtime.config import load_h100_int4_config
    from dgkv.int4_runtime.input_stage import config_contract_sha256

    base = load_h100_int4_config(CONFIG)
    config = final_config(base)
    gate = execution.mode == CACHE_MODE_VALIDATE
    output_tokens = GATE_OUTPUT_TOKENS if gate else T_FWD_OUTPUT_TOKENS
    pg19_config = output_config(config, min_tokens=output_tokens, max_tokens=output_tokens)
    parity_path = directory / f"reader_parity_attempt_{attempt:02d}.jsonl" if gate else None
    engine_arguments: dict[str, Any] = {}
    # ``_initialize_engine`` imports ``LLM`` from vllm when it is called.
    vllm.LLM = engine_llm(
        vllm.LLM, graphs=execution.graphs, moe_backend=MOE_BACKEND, record=engine_arguments
    )
    started = time.monotonic()
    initialized = worker._initialize_engine(
        pg19_config,
        execution.mode,
        directory,
        min_output_tokens=output_tokens,
        reader_parity_path=parity_path,
    )
    init_seconds = time.monotonic() - started
    # ``derive_metrics`` bounds a generation by the v1 configuration's
    # 1,024-token maximum; the forced output here is longer.
    initialized["v1_config"] = dataclasses.replace(
        initialized["v1_config"], max_output_tokens=output_tokens
    )
    initialized["sampling"] = SamplingParams(
        min_tokens=output_tokens,
        max_tokens=output_tokens,
        ignore_eos=False,
        seed=config.seed,
        stop_token_ids=list(config.eos_token_ids),
    )
    compilation = _compilation(initialized["llm"])
    runtime = dict(initialized["runtime"])
    # ``_initialize_engine`` records the formal eager policy unconditionally.
    runtime["enforce_eager"] = compilation["enforce_eager"]
    runtime["cuda_graph_replay"] = not compilation["enforce_eager"]
    runtime.pop("sampling", None)
    capture: dict[str, Any] = {
        "schema_version": 1,
        "kind": "final_run_execution",
        "execution": execution._asdict(),
        "attempt": attempt,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "script_commit": script_commit,
        "script_sha256": sha256_path(Path(__file__).resolve()),
        "pinned_config_sha256": sha256_path(CONFIG),
        "pinned_config_contract_sha256": config_contract_sha256(base),
        "final_config_contract_sha256": config_contract_sha256(config),
        "engine_arguments": engine_arguments,
        "engine_init_seconds": init_seconds,
        "compilation": compilation,
        "runtime": runtime,
        "telemetry_file": telemetry_path.name,
    }
    capture_path = directory / f"capture_attempt_{attempt:02d}.json"
    _write_json(capture_path, capture)

    pg19_path = directory / "pg19.jsonl"
    if gate:
        _pg19(
            worker=worker,
            initialized=initialized,
            config=pg19_config,
            mode=execution.mode,
            telemetry_path=telemetry_path,
            path=pg19_path,
            attempt=attempt,
            repeats=1,
            output_tokens=output_tokens,
        )
        parity = worker._reader_parity_summary(parity_path, pg19_config)
        _write_json(directory / f"reader_parity_summary_attempt_{attempt:02d}.json", parity)
        capture["reader_parity"] = {"passed": parity["passed"], "failures": parity["failures"]}
        _write_json(capture_path, capture)
        if not parity["passed"]:
            raise FinalRunError("reader parity failed: " + "; ".join(parity["failures"]))
    else:
        prepared = {
            benchmark: prepare_benchmark(
                benchmark, worker=worker, base=base, tokenizer=initialized["tokenizer"]
            )
            for benchmark in BENCHMARKS
        }
        if pg19_complete(pg19_path):
            print("[pg19] already complete; not repeated", flush=True)
        else:
            _pg19(
                worker=worker,
                initialized=initialized,
                config=pg19_config,
                mode=execution.mode,
                telemetry_path=telemetry_path,
                path=pg19_path,
                attempt=attempt,
                repeats=PG19_WARMUPS + PG19_REPEATS,
                output_tokens=output_tokens,
            )
        quality_config = output_config(config, min_tokens=0, max_tokens=QUALITY_MAX_TOKENS)
        # The quality stages' sampling: natural EOS from token one.
        initialized["sampling"] = SamplingParams(
            min_tokens=0,
            max_tokens=QUALITY_MAX_TOKENS,
            ignore_eos=False,
            seed=config.seed,
            stop_token_ids=list(config.eos_token_ids),
        )
        tail = TelemetryTail(telemetry_path)
        guard: Counter[str] = Counter()
        capture["benchmarks"] = {
            benchmark: _run_benchmark(
                prepared[benchmark],
                worker=worker,
                base=base,
                quality_config=quality_config,
                mode=execution.mode,
                initialized=initialized,
                tail=tail,
                directory=directory,
                attempt=attempt,
                guard=guard,
            )
            for benchmark in BENCHMARKS
        }
    capture["completed_at_utc"] = datetime.now(UTC).isoformat()
    _write_json(capture_path, capture)
    _write_json(directory / "complete", {"attempt": attempt, "completed_at_utc": capture["completed_at_utc"]})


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
    raise FinalRunError("the GPU still has compute processes after the previous execution")


def _run_child(
    execution: Execution, root: Path, script_commit: str, attempt: int, *, script: Path | None = None
) -> int | str:
    """Run one execution in a fresh process; kill it if it hangs or goes silent.

    The child is this script unless ``script`` names another that takes the
    same child arguments, as the attention diagnostic does.
    """
    directory = root / execution.name
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / f"child_attempt_{attempt:02d}.log"
    with log_path.open("w", encoding="utf-8") as log:
        child = subprocess.Popen(
            [
                sys.executable,
                str(script or Path(__file__).resolve()),
                "--script-commit",
                script_commit,
                "--child-execution",
                execution.name,
                "--attempt",
                str(attempt),
                "--resume",
                str(root),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        started = time.monotonic()
        last_size, last_change = -1, started
        returncode: int | str | None = None
        while returncode is None:
            try:
                returncode = child.wait(timeout=CHILD_POLL_SECONDS)
            except subprocess.TimeoutExpired:
                now = time.monotonic()
                size = log_path.stat().st_size
                if size != last_size:
                    last_size, last_change = size, now
                if now - last_change > SILENCE_TIMEOUT_SECONDS:
                    returncode = "silent"
                elif now - started > execution.timeout_seconds:
                    returncode = "timeout"
        # Reap an orphaned EngineCore, or a hung child, with its whole group.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()
    return returncode


def run(
    root: Path,
    executions: list[Execution],
    script_commit: str,
    *,
    run_child: Callable[[Execution, Path, str, int], int | str] = _run_child,
    wait_for_idle_gpu: Callable[[], None] = _wait_for_idle_gpu,
) -> bool:
    """Run each selected execution not yet complete; True when all succeeded.

    A failed gate stops the run: nothing after the attention gate may run on
    an FA4 that ignores the causal flag, and nothing after the INT4 gate may
    use an INT4 reader unproven at this context.  Any other failure is
    recorded and the next execution still runs, since each is independent and
    resumable.
    """
    run_path = root / "run.json"
    record = json.loads(run_path.read_text(encoding="utf-8"))
    session: dict[str, Any] = {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "script_commit": script_commit,
        "executions": [execution.name for execution in executions],
        "exits": {},
    }
    record.setdefault("sessions", []).append(session)
    _write_json(run_path, record)
    succeeded = True
    for execution in executions:
        directory = root / execution.name
        if (directory / "complete").is_file():
            session["exits"][execution.name] = "already complete"
            _write_json(run_path, record)
            continue
        if (
            execution.name in BY_NAME
            and execution.name != ATTENTION_GATE
            and not (root / ATTENTION_GATE / "complete").is_file()
        ):
            # Every execution of this run; a diagnostic's own execution is exempt.
            session["exits"][execution.name] = "not run: the attention gate has not passed"
            _write_json(run_path, record)
            succeeded = False
            continue
        if execution.mode == CACHE_MODE_DIRECT and not (root / GATE / "complete").is_file():
            # Also when a resumed session selects INT4 without the gate.
            session["exits"][execution.name] = "not run: the INT4 gate has not passed"
            _write_json(run_path, record)
            succeeded = False
            continue
        wait_for_idle_gpu()
        attempt = next_attempt(directory)
        print(f"== {execution.name} attempt {attempt} {datetime.now(UTC).isoformat()}", flush=True)
        returncode = run_child(execution, root, script_commit, attempt)
        print(f"== {execution.name} exit={returncode}", flush=True)
        session["exits"][execution.name] = returncode
        _write_json(run_path, record)
        if returncode != 0:
            succeeded = False
            if execution.name in GATES:
                break
    session["completed_at_utc"] = datetime.now(UTC).isoformat()
    _write_json(run_path, record)
    (root / "done").write_text(json.dumps(session["exits"]) + "\n", encoding="utf-8")
    write_checksums(root)
    return succeeded


def image_patches(image_root: Path = IMAGE_ROOT) -> dict[str, Any]:
    """The overlays baked into the image, by content, and the FA4 source commit."""
    patches = image_root / "patches"
    files = sorted(patches.rglob("*.patch")) if patches.is_dir() else []
    commit = image_root / "FLASH_ATTENTION_COMMIT"
    return {
        "patches": {path.relative_to(patches).as_posix(): sha256_path(path) for path in files},
        "flash_attention_commit": commit.read_text(encoding="utf-8").strip() if commit.is_file() else None,
    }


def _new_run(root: Path, script_commit: str) -> None:
    root.mkdir(parents=True, exist_ok=False)
    _write_json(
        root / "run.json",
        {
            "schema_version": 1,
            "kind": "final_run",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "script_commit": script_commit,
            "script_sha256": sha256_path(Path(__file__).resolve()),
            "image_reference": os.environ.get("DGKV_IMAGE_REFERENCE"),
            "source_commit": os.environ.get("DGKV_SOURCE_COMMIT"),
            "image_patches": image_patches(),
            "gpu": _gpu_identity(),
            "protocol": protocol(),
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--script-commit", required=True)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--output", type=Path, help="a new run root (default: a timestamped one)")
    target.add_argument("--resume", type=Path, help="continue an existing run root")
    parser.add_argument(
        "--executions",
        default=",".join(execution.name for execution in EXECUTIONS),
        help="comma-separated subset, always run in the canonical order",
    )
    parser.add_argument("--child-execution", choices=sorted(BY_NAME), help=argparse.SUPPRESS)
    parser.add_argument("--attempt", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.child_execution:
        # Leave without interpreter finalization: the live engine otherwise
        # hangs teardown with the GPU still held.
        try:
            _measure(BY_NAME[args.child_execution], args.resume, args.script_commit, args.attempt)
        except Exception:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        os._exit(0)

    try:
        executions = selected_executions(args.executions.split(","))
    except FinalRunError as error:
        parser.error(str(error))
    if args.resume is not None:
        root = args.resume
        if not (root / "run.json").is_file():
            parser.error(f"{root} is not a final-run root")
        (root / "done").unlink(missing_ok=True)
    else:
        root = args.output
        if root is None:
            persistent = os.environ.get("DGKV_PERSISTENT_ROOT")
            if not persistent:
                parser.error("pass --output or set DGKV_PERSISTENT_ROOT")
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            root = Path(persistent) / "artifacts" / f"final-run-{stamp}"
        _new_run(root, args.script_commit)
    succeeded = run(root, executions, args.script_commit)
    print(f"wrote {root}", flush=True)
    return 0 if succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
