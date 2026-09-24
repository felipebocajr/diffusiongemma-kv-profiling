#!/usr/bin/env python3
"""Report the final run in the layout of the technical report's Table 4.

Reads a ``final-run-*`` root written by ``scripts/run_final_benchmarks.py``
and writes markdown and CSVs:

    uv run python scripts/report_final_run.py <final-run-root> \
        [--formal-root <formal-artifact-root>] [--markdown report.md] [--csv-dir results/]

Every benchmark metric is averaged per sample, as Table 4 does:

- TPF (Eq. 10) = tokens / (sum of N_k + K - 1) over the K committed canvases.
  vLLM's asynchronous scheduler runs one denoise step past a canvas that ends
  at EOS and discards it.  That step is counted in ``denoising_forwards`` but
  belongs to no canvas, so each N_k comes from its commit step's
  ``step_in_canvas`` instead.
- DNS (Eq. 9) = sum of N_k * C_k / tokens, with C_k the tokens canvas k
  committed.
- Forwards = sum of N_k + K - 1, the TPF denominator.  Tokens = finalized tokens.
- E2E = the request clock less its prefill, in seconds (Table 4: "per sample,
  excluding prefill").

Forward time comes from the pinned PG-19 prompt: 4,096 input tokens and 2,048
forced output tokens, the request clock less prefill spread over every forward
that ran.  It is the median of the timed repeats.  TPS (Eq. 12) = TPF / t_fwd.

A run stands only with its attention gate: the image must honor the
per-request causal flag that the pinned vLLM ignored.  ``--pre-fix`` renders
the one final run made before the fix, labelled as such.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any

from dgkv.int4_runtime.experiment_worker import _paired_binary_statistics

ATTENTION_GATE = "attention-gate"
GATE = "int4-validate"
# Display order: the fastest configuration first, the two eager ones last.
EXECUTIONS = (
    ("bf16-default", "`KV_BF16`, default mode"),
    ("bf16-eager", "`KV_BF16`, eager"),
    ("int4-eager", "`INT4_CANVAS256`, eager"),
)
BENCHMARKS = (("gsm8k", "GSM8K", 1319), ("humaneval", "HumanEval", 164))
T_FWD_OUTPUT_TOKENS = 2048
# One warmup and five timed generations per attempt.
PG19_RUNS = 6
GATE_OUTPUT_TOKENS = 5120
CANVAS = 256
QUALITY_MAX_TOKENS = 8192
# Each pair changes one factor: the cache format, then the execution mode.
PAIRS = (
    ("bf16-eager", "int4-eager", "Cache: `KV_BF16` → `INT4_CANVAS256` (both eager)"),
    ("bf16-eager", "bf16-default", "Execution: eager → default mode (both `KV_BF16`)"),
)
PAIRED_SEED = 20260923
# The technical report's Table 4, Think column, and its Section 6 forward time
# (4,096 input and 1,024 output tokens, end to end).
REPORT_THINK = {
    "gsm8k": {"accuracy": 0.963, "tpf": 23.2, "tps": 1866.2, "dns": 9.1, "forwards": 43.4, "tokens": 883, "e2e": 0.47},
    "humaneval": {"accuracy": 0.945, "tpf": 23.0, "tps": 1838.2, "dns": 9.4, "forwards": 55.6, "tokens": 1174, "e2e": 0.64},
}
REPORT_T_FWD_MS = 13.56
LIMIT_WARNING_RATE = 0.02
T_FWD_SPREAD_WARNING = 0.05
OUTLIER_FACTOR = 3.0
# Graphs and eager run the same attention, so their denoising steps must agree.
# A FULL CUDA graph that froze the causal flag at capture would not: the flag
# decides whether a canvas takes about 11 steps or about 26.
MODE_AGREEMENT_WARNING = 0.05
MODE_AGREEMENT_FAILURE = 0.15
_MOE = re.compile(r"Using (\w+) Fp8 MoE backend")
_JIT_WARNING = re.compile(r"WARNING.*jit_monitor")


class ReportError(ValueError):
    """Raised when the evidence cannot support a number."""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def canvases(telemetry: dict[str, Any]) -> list[tuple[int, int]]:
    """``(N_k, C_k)`` for each committed canvas, read from its commit step."""
    steps = telemetry.get("steps")
    if not steps:
        raise ReportError(
            f"request {telemetry.get('request_id')} has no per-step telemetry; "
            "run with DGKV_V1_TELEMETRY_PROFILE=1"
        )
    commits = [
        (int(step["step_in_canvas"]), int(step["finalized_tokens"]))
        for step in steps
        if step["phase"] == "causal_append"
    ]
    request = telemetry.get("request_id")
    if len(commits) != int(telemetry["causal_encoder_forwards"]):
        raise ReportError(f"request {request}: {len(commits)} commit steps for {telemetry['causal_encoder_forwards']} canvases")
    if sum(tokens for _, tokens in commits) != int(telemetry["finalized_tokens"]):
        raise ReportError(f"request {request}: canvas tokens do not sum to the finalized tokens")
    if any(steps_in_canvas < 1 for steps_in_canvas, _ in commits):
        raise ReportError(f"request {request}: a canvas committed without a denoising step")
    return commits


def request_metrics(telemetry: dict[str, Any]) -> dict[str, float]:
    """One request's Table 4 quantities and its forward time."""
    commits = canvases(telemetry)
    tokens = int(telemetry["finalized_tokens"])
    if tokens <= 0:
        raise ReportError(f"request {telemetry.get('request_id')} finalized no tokens")
    committed_steps = sum(steps_in_canvas for steps_in_canvas, _ in commits)
    count = len(commits)
    denoise = int(telemetry["denoising_forwards"])
    discarded = denoise - committed_steps
    if discarded < 0:
        raise ReportError(f"request {telemetry.get('request_id')} ran fewer steps than its canvases hold")
    forwards = committed_steps + count - 1
    prefill = float(telemetry.get("prefill_cuda_seconds", telemetry["prefill_wall_seconds"]))
    e2e = float(telemetry["request_wall_seconds"]) - prefill
    return {
        "tokens": tokens,
        "canvases": count,
        "committed_steps": committed_steps,
        "discarded_steps": discarded,
        "forwards": forwards,
        "tpf": tokens / forwards,
        "dns": sum(steps_in_canvas * committed for steps_in_canvas, committed in commits) / tokens,
        "e2e_seconds": e2e,
        # Every forward that ran after the prefill, discarded or not, took time.
        "t_fwd": e2e / (denoise + count),
    }


def pg19_summary(records: list[dict[str, Any]], output_tokens: int) -> dict[str, Any]:
    """Forward time from the latest attempt that recorded every PG-19 repeat."""
    attempts: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        attempts.setdefault(int(record["attempt"]), []).append(record)
    complete = [
        attempt
        for attempt, group in attempts.items()
        if {int(record["repeat"]) for record in group} == set(range(PG19_RUNS))
    ]
    if not complete:
        raise ReportError(f"no attempt recorded all {PG19_RUNS} PG-19 generations")
    timed = [record for record in attempts[max(complete)] if not record["warmup"]]
    rows = [request_metrics(record["telemetry"]) for record in timed]
    for row in rows:
        if row["tokens"] != output_tokens or row["canvases"] != output_tokens // CANVAS:
            raise ReportError(f"a PG-19 generation finalized {row['tokens']} tokens, not {output_tokens}")
    values = [row["t_fwd"] for row in rows]
    median = statistics.median(values)
    return {
        "attempt": max(complete),
        "runs": len(rows),
        "t_fwd": median,
        "t_fwd_min": min(values),
        "t_fwd_max": max(values),
        "spread": (max(values) - min(values)) / median,
        "forwards": statistics.median(row["committed_steps"] + row["canvases"] for row in rows),
        "discarded_steps": sum(row["discarded_steps"] for row in rows),
    }


def benchmark_rows(path: Path, expected: int) -> list[dict[str, Any]]:
    """One row per example, in index order; the benchmark must be complete."""
    by_index: dict[int, dict[str, Any]] = {}
    for record in read_jsonl(path):
        index = int(record["index"])
        if index in by_index:
            raise ReportError(f"{path}: example {index} was recorded twice")
        by_index[index] = record
    if sorted(by_index) != list(range(expected)):
        raise ReportError(f"{path} covers {len(by_index)} of {expected} examples")
    rows = []
    for index in range(expected):
        record = by_index[index]
        thinking = record.get("thinking", {})
        rows.append(
            {
                "index": index,
                "correct": bool(record["exact_match"]),
                "violation": record.get("int4_contract_violation") is not None,
                "thinking_state": thinking.get("state"),
                "thinking_tokens": int(thinking.get("thinking_tokens", 0)),
                "answer_tokens": int(thinking.get("answer_tokens", 0)),
                "termination": record.get("termination_kind"),
                **request_metrics(record["telemetry"]),
            }
        )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if not row["violation"]]
    closed = [row for row in rows if row["thinking_state"] == "closed"]
    median_forward = statistics.median(row["t_fwd"] for row in rows)
    return {
        "examples": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "accuracy": sum(row["correct"] for row in rows) / len(rows),
        "violations": len(rows) - len(valid),
        "valid_accuracy": sum(row["correct"] for row in valid) / len(valid) if valid else None,
        "tpf": statistics.mean(row["tpf"] for row in rows),
        "dns": statistics.mean(row["dns"] for row in rows),
        "forwards": statistics.mean(row["forwards"] for row in rows),
        "tokens": statistics.mean(row["tokens"] for row in rows),
        "e2e_seconds": statistics.mean(row["e2e_seconds"] for row in rows),
        "e2e_total_seconds": sum(row["e2e_seconds"] for row in rows),
        "discarded_steps": sum(row["discarded_steps"] for row in rows),
        "closed": len(closed),
        "unterminated": sum(row["thinking_state"] == "unterminated" for row in rows),
        "absent": sum(row["thinking_state"] == "absent" for row in rows),
        "at_token_limit": sum(row["termination"] == "max_output_tokens" for row in rows),
        "thinking_tokens": statistics.mean(row["thinking_tokens"] for row in closed) if closed else None,
        "answer_tokens": statistics.mean(row["answer_tokens"] for row in closed) if closed else None,
        # A request far slower per forward than its benchmark's median most
        # likely waited on a kernel compilation.
        "slow_requests": sum(row["t_fwd"] > OUTLIER_FACTOR * median_forward for row in rows),
    }


def _latest(directory: Path, pattern: str) -> Path | None:
    matches = sorted(directory.glob(pattern))
    return matches[-1] if matches else None


def engine_evidence(directory: Path) -> dict[str, Any]:
    """What the engine logs and the latest capture say it actually ran."""
    backends: set[str] = set()
    jit_warnings = 0
    for log in sorted(directory.glob("child_attempt_*.log")):
        text = log.read_text(encoding="utf-8", errors="replace")
        backends.update(_MOE.findall(text))
        jit_warnings += len(_JIT_WARNING.findall(text))
    capture_path = _latest(directory, "capture_attempt_*.json")
    capture = json.loads(capture_path.read_text(encoding="utf-8")) if capture_path else {}
    compilation = capture.get("compilation", {})
    return {
        "moe_backends": sorted(backends),
        "jit_warnings": jit_warnings,
        "enforce_eager": compilation.get("enforce_eager"),
        "cudagraph_mode": compilation.get("cudagraph_mode"),
        "engine_init_seconds": capture.get("engine_init_seconds"),
        "runtime": capture.get("runtime", {}),
        "attempts": len(list(directory.glob("child_attempt_*.log"))),
    }


def gate_summary(directory: Path) -> dict[str, Any]:
    if not (directory / "complete").is_file():
        raise ReportError("the INT4 gate did not complete; no INT4 result stands without it")
    parity_path = _latest(directory, "reader_parity_summary_attempt_*.json")
    if parity_path is None:
        raise ReportError("the INT4 gate recorded no reader-parity summary")
    parity = json.loads(parity_path.read_text(encoding="utf-8"))
    if parity.get("passed") is not True:
        raise ReportError("the INT4 gate's reader parity did not pass")
    records = read_jsonl(directory / "pg19.jsonl")
    if not records:
        raise ReportError("the INT4 gate recorded no generation")
    tokens = int(records[-1]["finalized_output_tokens"])
    if tokens != GATE_OUTPUT_TOKENS:
        raise ReportError(f"the gate generated {tokens} tokens, not {GATE_OUTPUT_TOKENS}")
    return {
        "passed": True,
        "output_tokens": tokens,
        "prefix_comparisons": parity.get("prefix_comparisons"),
        "layers_compared": len(parity.get("layers_compared", [])),
        "output_max_tolerance_ratio": parity.get("output_max_tolerance_ratio"),
        "lse_max_abs_error": parity.get("lse_max_abs_error"),
        "legacy_output_max_tolerance_ratio": parity.get("legacy_reader", {}).get("output_max_tolerance_ratio"),
    }


def attention_gate_summary(directory: Path) -> dict[str, Any]:
    if not (directory / "complete").is_file():
        raise ReportError("the attention gate did not complete; no number stands without it")
    path = _latest(directory, "attention_gate_attempt_*.json")
    if path is None:
        raise ReportError("the attention gate recorded no evidence")
    gate = json.loads(path.read_text(encoding="utf-8"))
    if gate.get("passed") is not True or gate.get("failed_cases") != 0:
        raise ReportError("the attention gate did not pass")
    missing = [item["fix"] for item in gate["image"]["fixes"] if not item["present"]]
    if missing:
        raise ReportError(f"the image lacks {missing}")
    prefix = gate.get("prefix_priming", {})
    if prefix.get("passed") is not True:
        # Without it the cases ran alone, and a flag dtype that differs between
        # the INT4 prefix read and the cases goes unseen.
        raise ReportError(f"the attention gate did not run the INT4 prefix read first (flag {prefix.get('flag_dtype')})")
    return {
        "passed": True,
        "cases": len(gate["cases"]),
        "max_tolerance_ratio": gate["max_tolerance_ratio"],
        "min_flipped_flag_violations": gate["min_flipped_flag_violations"],
        "prefix_flag_dtype": prefix["flag_dtype"],
        "fixes": sorted({item["fix"] for item in gate["image"]["fixes"]}),
    }


def memory_table(formal_root: Path | None) -> list[dict[str, Any]]:
    """Capacity-only KV bytes from the formal run, which thinking cannot change."""
    if formal_root is None:
        return []
    path = formal_root / "results" / "memory.csv"
    if not path.is_file():
        raise ReportError(f"{path} does not exist")
    by_capacity: dict[int, dict[str, int]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            by_capacity.setdefault(int(row["token_capacity"]), {})[row["mode"]] = int(row["total_bytes"])
    return [
        {"tokens": tokens, "bf16_bytes": modes["KV_BF16"], "int4_bytes": modes["INT4_CANVAS256"]}
        for tokens, modes in sorted(by_capacity.items())
        if "KV_BF16" in modes and "INT4_CANVAS256" in modes
    ]


def analyze(
    root: Path,
    formal_root: Path | None = None,
    *,
    expected: dict[str, int] | None = None,
    pre_fix: bool = False,
) -> dict[str, Any]:
    run_path = root / "run.json"
    if not run_path.is_file():
        raise ReportError(f"{root} is not a final-run root: it has no run.json")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    fixes = run.get("protocol", {}).get("attention")
    if pre_fix and fixes is not None:
        raise ReportError("--pre-fix names a run whose image carries the attention fixes")
    if not pre_fix and fixes is None:
        raise ReportError(
            "run.json records no attention fixes: FA4 ignored the causal flag in this run; "
            "render it with --pre-fix"
        )
    attention = None if pre_fix else attention_gate_summary(root / ATTENTION_GATE)
    counts = {slug: examples for slug, _, examples in BENCHMARKS}
    counts.update(expected or {})
    executions: dict[str, Any] = {}
    rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for name, _ in EXECUTIONS:
        directory = root / name
        if not (directory / "complete").is_file():
            raise ReportError(f"{name} did not complete")
        pg19 = pg19_summary(read_jsonl(directory / "pg19.jsonl"), T_FWD_OUTPUT_TOKENS)
        rows[name] = {slug: benchmark_rows(directory / f"{slug}.jsonl", counts[slug]) for slug, _, _ in BENCHMARKS}
        benchmarks = {slug: summarize(rows[name][slug]) for slug, _, _ in BENCHMARKS}
        for summary in benchmarks.values():
            summary["tps"] = summary["tpf"] / pg19["t_fwd"]
        mean_tpf = statistics.mean(summary["tpf"] for summary in benchmarks.values())
        executions[name] = {
            "pg19": pg19,
            "benchmarks": benchmarks,
            "mean_tpf": mean_tpf,
            "tps_mean_tpf": mean_tpf / pg19["t_fwd"],
            "engine": engine_evidence(directory),
        }
    pairs = []
    for baseline, candidate, label in PAIRS:
        for slug, name, _ in BENCHMARKS:
            left, right = rows[baseline][slug], rows[candidate][slug]
            pair = {
                "label": label,
                "baseline": baseline,
                "candidate": candidate,
                "benchmark": slug,
                "benchmark_name": name,
                "all": _paired_binary_statistics(
                    [row["correct"] for row in left], [row["correct"] for row in right], seed=PAIRED_SEED
                ),
                "e2e_ratio": executions[candidate]["benchmarks"][slug]["e2e_seconds"]
                / executions[baseline]["benchmarks"][slug]["e2e_seconds"],
            }
            valid = [
                (a["correct"], b["correct"])
                for a, b in zip(left, right, strict=True)
                if not a["violation"] and not b["violation"]
            ]
            if len(valid) != len(left) and valid:
                pair["contract_valid"] = _paired_binary_statistics(
                    [a for a, _ in valid], [b for _, b in valid], seed=PAIRED_SEED
                )
            pairs.append(pair)
    return {
        "root": str(root),
        "run": run,
        "pre_fix": pre_fix,
        "attention_gate": attention,
        "gate": gate_summary(root / GATE),
        "executions": executions,
        "pairs": pairs,
        "t_fwd_ratios": {
            f"{candidate}/{baseline}": executions[candidate]["pg19"]["t_fwd"] / executions[baseline]["pg19"]["t_fwd"]
            for baseline, candidate, _ in PAIRS
        },
        "memory": memory_table(formal_root),
    }


def sanity(analysis: dict[str, Any]) -> list[str]:
    """FAIL lines void a number; WARN lines qualify one."""
    notes = []
    for name, label in EXECUTIONS:
        execution = analysis["executions"][name]
        engine = execution["engine"]
        if engine["moe_backends"] != ["TRITON"]:
            notes.append(f"FAIL {label}: the engine logs show MoE backends {engine['moe_backends']}, not TRITON")
        graphs = name == "bf16-default"
        if engine["enforce_eager"] is not (not graphs):
            notes.append(f"FAIL {label}: enforce_eager is {engine['enforce_eager']}")
        if graphs and "FULL_AND_PIECEWISE" not in str(engine["cudagraph_mode"]):
            notes.append(f"FAIL {label}: graph mode is {engine['cudagraph_mode']}, not FULL_AND_PIECEWISE")
        if engine["jit_warnings"]:
            notes.append(f"WARN {label}: {engine['jit_warnings']} Triton JIT compilations during inference")
        pg19 = execution["pg19"]
        if pg19["spread"] > T_FWD_SPREAD_WARNING:
            notes.append(f"WARN {label}: t_fwd varies {pg19['spread']:.1%} across its PG-19 repeats")
        # A generation stopped by the token limit also runs one step past its
        # last canvas; more than one per generation is not vLLM's lookahead.
        if pg19["discarded_steps"] > pg19["runs"]:
            notes.append(
                f"WARN {label}: PG-19 ran {pg19['discarded_steps']} discarded steps in {pg19['runs']} generations"
            )
        for slug, name_, _ in BENCHMARKS:
            summary = execution["benchmarks"][slug]
            lost = summary["unterminated"] + summary["at_token_limit"]
            if lost > LIMIT_WARNING_RATE * summary["examples"]:
                notes.append(
                    f"WARN {label} {name_}: {lost} answers unfinished or at the "
                    f"{QUALITY_MAX_TOKENS:,}-token limit"
                )
            if summary["absent"] == summary["examples"]:
                notes.append(f"FAIL {label} {name_}: no answer opened a thought channel")
            if summary["slow_requests"]:
                notes.append(
                    f"WARN {label} {name_}: {summary['slow_requests']} requests over "
                    f"{OUTLIER_FACTOR:g}x the median forward time"
                )
    # Graphs against eager: the same attention must take the same steps.
    for slug, name_, _ in BENCHMARKS:
        eager = analysis["executions"]["bf16-eager"]["benchmarks"][slug]
        graphs = analysis["executions"]["bf16-default"]["benchmarks"][slug]
        for metric in ("dns", "tpf"):
            change = abs(graphs[metric] - eager[metric]) / eager[metric]
            if change > MODE_AGREEMENT_FAILURE:
                notes.append(
                    f"FAIL {name_}: default-mode {metric.upper()} {graphs[metric]:.2f} differs from eager "
                    f"{eager[metric]:.2f} by {change:.0%}; a CUDA graph is not reading the live causal flag"
                )
            elif change > MODE_AGREEMENT_WARNING:
                notes.append(
                    f"WARN {name_}: default-mode {metric.upper()} {graphs[metric]:.2f} differs from eager "
                    f"{eager[metric]:.2f} by {change:.0%}"
                )
    return notes


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def _signed_pp(value: float) -> str:
    return f"{100 * value:+.1f}"


def _gb(value: int) -> str:
    return f"{value / 1e9:.3f} GB"


def render(analysis: dict[str, Any]) -> str:
    run = analysis["run"]
    protocol = run.get("protocol", {})
    executions = analysis["executions"]
    labels = dict(EXECUTIONS)
    runtime = executions["bf16-eager"]["engine"]["runtime"]
    gpu = run.get("gpu", {})
    out = [
        "# Final results: DiffusionGemma persistent KV cache, thinking mode",
        "",
        f"Run `{Path(analysis['root']).name}`, script commit `{run.get('script_commit')}`, "
        f"image `{run.get('image_reference')}`, GPU {gpu.get('name', 'unknown')}. "
        "Written by `scripts/report_final_run.py`.",
        "",
    ]
    if analysis["pre_fix"]:
        out += [
            "> **Pre-fix run.** This image's FlashAttention-4 ignored DiffusionGemma's per-request "
            "causal flag (vllm#46659, flash-attention#154), so every prompt prefill and canvas "
            "commit attended bidirectionally in both caches. Its canvases took 2.6-2.8x the "
            "denoising steps per token of the Triton diagnostic, which honors the flag: TPF, DNS, "
            "forwards and TPS are not the model's, and it predates the stopping rule's argmax "
            "check. It stands only as evidence of the defect.",
            "",
        ]
    attention_row = (
        "| Attention | FA4 ignoring the per-request causal flag (pre-fix image) |"
        if analysis["pre_fix"]
        else "| Attention | FA4 with the per-request causal flag honored (vllm#46659, flash-attention#154, "
        "vllm#51994); adaptive stopping per Algorithm 1, with the argmax check (vLLM b136cc2) |"
    )
    out += [
        "## Protocol",
        "",
        "| | |",
        "|---|---|",
        f"| Model | `{runtime.get('model_repository')}` @ `{str(runtime.get('model_revision'))[:7]}`, "
        f"weights FP8, activations `{runtime.get('model_dtype')}` |",
        f"| Engine | vLLM {runtime.get('vllm_version')}, FlashAttention {runtime.get('flash_attn_version')}, "
        f"Triton MoE, batch 1, `max_model_len` {protocol.get('max_model_len', 9216):,} |",
        "| Thinking | on (`enable_thinking=True`) for every GSM8K and HumanEval prompt |",
        f"| Benchmarks | GSM8K test ({BENCHMARKS[0][2]:,}) and HumanEval ({BENCHMARKS[1][2]}), pass@1, "
        f"seed 42, up to {QUALITY_MAX_TOKENS:,} output tokens |",
        f"| t_fwd | pinned PG-19 prompt, 4,096 input and {T_FWD_OUTPUT_TOKENS:,} forced output tokens, "
        "median of 5 after 1 warmup |",
        "| Configurations | `KV_BF16` in vLLM's default mode (CUDA graphs), `KV_BF16` eager, "
        "`INT4_CANVAS256` eager (graphs would freeze its chunk loop) |",
        attention_row,
        "",
        "## Results (Table 4 layout, averages per sample)",
        "",
        "| Configuration | Benchmark | Accuracy | TPF | TPS | DNS | Forwards | Tokens | E2E (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for slug, benchmark, _ in BENCHMARKS:
        for name, label in EXECUTIONS:
            s = executions[name]["benchmarks"][slug]
            out.append(
                f"| {label} | {benchmark} | {_pct(s['accuracy'])} | {s['tpf']:.2f} | {s['tps']:,.0f} | "
                f"{s['dns']:.2f} | {s['forwards']:.1f} | {s['tokens']:,.0f} | {s['e2e_seconds']:.2f} |"
            )
        r = REPORT_THINK[slug]
        out.append(
            f"| Report, Think | {benchmark} | {_pct(r['accuracy'])} | {r['tpf']:.1f} | {r['tps']:,.1f} | "
            f"{r['dns']:.1f} | {r['forwards']:.1f} | {r['tokens']:,} | {r['e2e']:.2f} |"
        )
    out += [
        "",
        "TPF counts only committed canvases: vLLM's asynchronous scheduler runs one denoise step "
        "past a canvas that ends at EOS and discards it, and that step is left out. "
        "TPS = TPF / t_fwd of the same configuration. E2E excludes the prefill.",
        "",
        "## Forward time and throughput",
        "",
        "| Configuration | t_fwd (ms) | Range (ms) | TPS GSM8K | TPS HumanEval | TPS (mean TPF) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, label in EXECUTIONS:
        execution = executions[name]
        pg19 = execution["pg19"]
        out.append(
            f"| {label} | {1000 * pg19['t_fwd']:.2f} | {1000 * pg19['t_fwd_min']:.2f}–"
            f"{1000 * pg19['t_fwd_max']:.2f} | {execution['benchmarks']['gsm8k']['tps']:,.0f} | "
            f"{execution['benchmarks']['humaneval']['tps']:,.0f} | {execution['tps_mean_tpf']:,.0f} |"
        )
    ratios = analysis["t_fwd_ratios"]
    out += [
        "",
        f"A forward takes {ratios['int4-eager/bf16-eager']:.2f}x as long with `INT4_CANVAS256` as with "
        f"`KV_BF16`, both eager; the default mode runs `KV_BF16` "
        f"{1 / ratios['bf16-default/bf16-eager']:.2f}x faster than eager. The report's t_fwd is "
        f"{REPORT_T_FWD_MS} ms with 1,024 output tokens; this run times {T_FWD_OUTPUT_TOKENS:,}.",
        "",
        "## Paired comparisons (same examples)",
        "",
        "| Comparison | Benchmark | Accuracy change (pp) | 95% CI (pp) | McNemar p | E2E, after / before |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for pair in analysis["pairs"]:
        stats = pair["all"]
        low, high = stats["bootstrap_ci95_accuracy_difference"]
        out.append(
            f"| {pair['label']} | {pair['benchmark_name']} | {_signed_pp(stats['accuracy_difference'])} | "
            f"[{_signed_pp(low)}, {_signed_pp(high)}] | {stats['mcnemar_exact_two_sided_p_value']:.3f} | "
            f"{pair['e2e_ratio']:.2f}x |"
        )
    out += [
        "",
        "## Benchmark wall time",
        "",
        "| Configuration | GSM8K total E2E (s) | HumanEval total E2E (s) |",
        "|---|---:|---:|",
    ]
    for name, label in EXECUTIONS:
        b = executions[name]["benchmarks"]
        out.append(f"| {label} | {b['gsm8k']['e2e_total_seconds']:,.0f} | {b['humaneval']['e2e_total_seconds']:,.0f} |")
    out += [
        "",
        "## Thinking",
        "",
        "| Configuration | Benchmark | Thought closed | Never closed | No thought | "
        f"At {QUALITY_MAX_TOKENS:,} tokens | Thinking tokens | Answer tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for slug, benchmark, _ in BENCHMARKS:
        for name, label in EXECUTIONS:
            s = executions[name]["benchmarks"][slug]
            thinking = "—" if s["thinking_tokens"] is None else f"{s['thinking_tokens']:,.0f}"
            answer = "—" if s["answer_tokens"] is None else f"{s['answer_tokens']:,.0f}"
            out.append(
                f"| {label} | {benchmark} | {s['closed']} | {s['unterminated']} | {s['absent']} | "
                f"{s['at_token_limit']} | {thinking} | {answer} |"
            )
    gate = analysis["gate"]
    violations = {
        benchmark: executions["int4-eager"]["benchmarks"][slug]["violations"] for slug, benchmark, _ in BENCHMARKS
    }
    out += ["", "## Validity", ""]
    attention = analysis["attention_gate"]
    if attention is not None:
        out.append(
            f"- Attention gate: FA4 matched the causal-mask oracle in all {attention['cases']} cases, both "
            f"caches' calls under both flag values (worst element {attention['max_tolerance_ratio']:.2f}x its "
            f"tolerance), and every case violated the oracle with the flag flipped (at least "
            f"{attention['min_flipped_flag_violations']:,} elements). The image carries "
            + ", ".join(attention["fixes"])
            + "."
        )
    out += [
        f"- INT4 gate: `INT4_DEQUANT_BF16_VALIDATE` generated {gate['output_tokens']:,} tokens after the "
        f"4,096-token prompt, reaching the longest context used. The timed reader matched the "
        f"materialized reference in {gate['prefix_comparisons']:,} prefix comparisons over "
        f"{gate['layers_compared']} layers (worst element {gate['output_max_tolerance_ratio']:.2f}x its "
        f"tolerance, LSE error {gate['lse_max_abs_error']:.2g}).",
        "- INT4 request-contract violations: "
        + ", ".join(f"{benchmark} {count}" for benchmark, count in violations.items())
        + ".",
        "- MoE kernel in the engine logs: "
        + ", ".join(
            f"{labels[name]} {', '.join(executions[name]['engine']['moe_backends']) or 'not logged'}"
            for name, _ in EXECUTIONS
        )
        + ".",
        "- Discarded post-EOS steps left out of TPF: "
        + ", ".join(
            f"{labels[name]} {sum(executions[name]['benchmarks'][slug]['discarded_steps'] for slug, _, _ in BENCHMARKS):,}"
            for name, _ in EXECUTIONS
        )
        + ".",
    ]
    if analysis["memory"]:
        out += [
            "",
            "## Memory (formal run; thinking does not change it)",
            "",
            "| Token capacity | `KV_BF16` | `INT4_CANVAS256` | Ratio |",
            "|---:|---:|---:|---:|",
        ]
        for row in analysis["memory"]:
            out.append(
                f"| {row['tokens']:,} | {_gb(row['bf16_bytes'])} | {_gb(row['int4_bytes'])} | "
                f"{row['bf16_bytes'] / row['int4_bytes']:.3f}x |"
            )
    notes = sanity(analysis)
    out += ["", "## Checks", ""]
    out += [f"- {note}" for note in notes] if notes else ["- All checks passed."]
    return "\n".join(out) + "\n"


BENCHMARK_FIELDS = (
    "execution",
    "benchmark",
    "examples",
    "accuracy",
    "valid_accuracy",
    "violations",
    "tpf",
    "tps",
    "dns",
    "forwards",
    "tokens",
    "e2e_seconds",
    "e2e_total_seconds",
    "t_fwd_ms",
)


def write_csvs(analysis: dict[str, Any], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "final_benchmarks.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=BENCHMARK_FIELDS)
        writer.writeheader()
        for name, _ in EXECUTIONS:
            execution = analysis["executions"][name]
            for slug, _, _ in BENCHMARKS:
                summary = execution["benchmarks"][slug]
                writer.writerow(
                    {
                        "execution": name,
                        "benchmark": slug,
                        "t_fwd_ms": 1000 * execution["pg19"]["t_fwd"],
                        **{field: summary[field] for field in BENCHMARK_FIELDS if field in summary},
                    }
                )
    with (directory / "t_fwd.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["execution", "attempt", "runs", "t_fwd_ms", "t_fwd_min_ms", "t_fwd_max_ms"])
        for name, _ in EXECUTIONS:
            pg19 = analysis["executions"][name]["pg19"]
            writer.writerow(
                [name, pg19["attempt"], pg19["runs"], 1000 * pg19["t_fwd"], 1000 * pg19["t_fwd_min"], 1000 * pg19["t_fwd_max"]]
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--formal-root", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--csv-dir", type=Path)
    parser.add_argument(
        "--pre-fix",
        action="store_true",
        help="render the final run made before the attention fixes, labelled as such",
    )
    args = parser.parse_args(argv)
    try:
        analysis = analyze(args.root, args.formal_root, pre_fix=args.pre_fix)
    except ReportError as error:
        parser.exit(1, f"error: {error}\n")
    text = render(analysis)
    if args.markdown:
        args.markdown.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.csv_dir:
        write_csvs(analysis, args.csv_dir)
    return 1 if any(note.startswith("FAIL") for note in sanity(analysis)) else 0


if __name__ == "__main__":
    raise SystemExit(main())
