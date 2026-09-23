#!/usr/bin/env python3
"""Compare KV_BF16 in vLLM's default mode with the formal eager run.

Reads a ``bf16-default-mode-*`` diagnostic written by
``scripts/measure_bf16_default_mode.py`` and the formal artifact root, and
writes the operational study as markdown: PG-19 forward time, the paired
GSM8K and HumanEval subsets, and decode throughput by the technical report's
method.  Its numbers are an operational measurement beside the formal
comparison, never part of it.

    uv run python scripts/report_bf16_default_mode.py <diagnostic-dir> \
        --formal-root <formal-artifact-root> [--markdown out.md]

Forward time comes from the request clock, which covers every step in both
modes.  The telemetry's host window is shown beside it: under async
scheduling nothing guarantees it covers a graph-replayed step, although in
the 2026-09-22 measurement it stayed within 7% of the GPU step.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from dgkv.int4_runtime.experiment_worker import _paired_binary_statistics

MODE = "KV_BF16"
SUBSET_STRIDE = 4
BENCHMARKS = (("gsm8k", "GSM8K", "25-quality-gsm8k-kv_bf16"),
              ("humaneval", "HumanEval", "27-quality-humaneval-kv_bf16"))
# The technical report: t_fwd end to end and on the GPU (Section 6), and its
# no-think Table 4 rows for the two benchmarks measured here.
REPORT_T_FWD_MS = 13.56
REPORT_GPU_MS = 12.63
REPORT_TABLE4 = {"gsm8k": (24.1, 1966), "humaneval": (24.3, 1981)}
EAGER_CONTROL_TOLERANCE = 0.05
OUTLIER_FACTOR = 3.0
PAIRED_SEED = 20260922


class ReportError(ValueError):
    """Raised when the evidence cannot support a number."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def request_metrics(telemetry: dict[str, Any]) -> dict[str, float]:
    """One request's forward counts and times from its telemetry record.

    ``t_fwd_e2e`` spreads the request clock, less its prefill, over every
    forward that ran after it.  The prefill is timed by CUDA Events when the
    telemetry has them, since under async scheduling the host window can close
    before the GPU finishes.
    """
    tokens = int(telemetry["finalized_tokens"])
    denoise = int(telemetry["denoising_forwards"])
    canvases = int(telemetry["causal_encoder_forwards"])
    forwards = denoise + canvases
    if tokens <= 0 or denoise <= 0 or canvases <= 0:
        raise ReportError(f"request {telemetry.get('request_id')} has invalid counters")
    wall = float(telemetry["request_wall_seconds"])
    prefill = float(telemetry.get("prefill_cuda_seconds", telemetry["prefill_wall_seconds"]))
    metrics = {
        "tokens": tokens,
        "forwards": forwards,
        # Eq. 10 of the report: denoising steps plus K - 1 appends.
        "tpf": tokens / (forwards - 1),
        "t_fwd_e2e": (wall - prefill) / forwards,
        "host_window": float(telemetry["denoise_wall_seconds"]) / denoise,
        "tps_observed": tokens / wall,
    }
    steps = [step for step in telemetry.get("steps", ()) if step.get("phase") == "denoise"]
    if steps:
        metrics["t_fwd_gpu"] = statistics.median(float(step["cuda_seconds"]) for step in steps)
    return metrics


def subset(examples: int) -> list[int]:
    return list(range(0, examples, SUBSET_STRIDE))


def formal_benchmark(stage: Path) -> dict[int, dict[str, Any]] | None:
    """Formal per-example outcomes joined with their telemetry, by index.

    The telemetry id carries vLLM's suffix (``0-a9efaf16``) where the example
    records ``0``; a later attempt's record wins.  ``None`` when any example
    has no telemetry, as ``report_h100_run._benchmark_tpf`` withholds it.
    """
    telemetry: dict[str, dict[str, Any]] = {}
    for path in sorted(stage.glob("quality_telemetry_attempt_*.jsonl")):
        for record in _read_jsonl(path):
            telemetry[str(record["request_id"]).rsplit("-", 1)[0]] = record
    rows: dict[int, dict[str, Any]] = {}
    for example in _read_jsonl(stage / "per_example.jsonl"):
        record = telemetry.get(str(example["telemetry_request_id"]))
        if record is None:
            return None
        rows[int(example["index"])] = {
            "correct": bool(example["exact_match"]),
            "token_sha256": example["generated_token_ids_sha256"],
            **request_metrics(record),
        }
    return rows


def measured_benchmark(path: Path) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    for example in _read_jsonl(path):
        rows[int(example["index"])] = {
            "correct": bool(example["exact_match"]),
            "token_sha256": example["generated_token_ids_sha256"],
            **request_metrics(example["telemetry"]),
        }
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tokens = sum(row["tokens"] for row in rows)
    summary = {
        "examples": len(rows),
        "accuracy": sum(row["correct"] for row in rows) / len(rows),
        # Table 4 averages TPF per sample; the pooled ratio is its alternative.
        "tpf": statistics.mean(row["tpf"] for row in rows),
        "tpf_pooled": tokens / sum(row["forwards"] - 1 for row in rows),
        "tokens": tokens / len(rows),
        "forwards": statistics.mean(row["forwards"] for row in rows),
        "t_fwd_e2e": statistics.mean(row["t_fwd_e2e"] for row in rows),
        "tps_observed": statistics.mean(row["tps_observed"] for row in rows),
    }
    gpu = [row["t_fwd_gpu"] for row in rows if "t_fwd_gpu" in row]
    if gpu:
        summary["t_fwd_gpu"] = statistics.median(gpu)
    return summary


def paired_benchmark(
    formal: dict[int, dict[str, Any]], measured: dict[int, dict[str, Any]], examples: int
) -> dict[str, Any]:
    indices = subset(examples)
    if sorted(measured) != indices:
        raise ReportError(f"the measurement covers {len(measured)} examples, not the {len(indices)}-example subset")
    missing = [index for index in indices if index not in formal]
    if missing:
        raise ReportError(f"the formal run has no telemetry for subset examples {missing[:5]}")
    eager = [formal[index] for index in indices]
    default = [measured[index] for index in indices]
    medians = statistics.median(row["t_fwd_e2e"] for row in default)
    return {
        "eager": summarize(eager),
        "default": summarize(default),
        "paired": _paired_binary_statistics(
            [row["correct"] for row in eager],
            [row["correct"] for row in default],
            seed=PAIRED_SEED,
        ),
        "identical_outputs": sum(
            left["token_sha256"] == right["token_sha256"] for left, right in zip(eager, default, strict=True)
        ),
        "outliers": [
            index for index, row in zip(indices, default, strict=True)
            if row["t_fwd_e2e"] > OUTLIER_FACTOR * medians
        ],
    }


def pg19_rows(generations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"sha": generation["generated_token_ids_sha256"], **request_metrics(generation["telemetry"])}
        for generation in generations
    ]


def pg19_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        key: statistics.median(row[key] for row in rows)
        for key in ("tokens", "tpf", "forwards", "t_fwd_e2e", "host_window", "tps_observed")
    }
    if all("t_fwd_gpu" in row for row in rows):
        summary["t_fwd_gpu"] = statistics.median(row["t_fwd_gpu"] for row in rows)
    summary["runs"] = len(rows)
    summary["identical_outputs"] = len({row["sha"] for row in rows}) == 1
    return summary


def formal_pg19(formal_root: Path) -> dict[str, Any]:
    paths = sorted((formal_root / "processes").glob("*-throughput-*-kv_bf16/result.json"))
    if not paths:
        raise ReportError(f"{formal_root} has no KV_BF16 throughput processes")
    return pg19_summary(pg19_rows([json.loads(path.read_text())["generation"] for path in paths]))


def measured_pg19(execution_dir: Path) -> dict[str, Any] | None:
    path = execution_dir / "pg19_generations.jsonl"
    if not path.is_file():
        return None
    timed = [record for record in _read_jsonl(path) if not record["warmup"]]
    return pg19_summary(pg19_rows(timed)) if timed else None


def engine_log_lines(execution_dir: Path) -> list[str]:
    path = execution_dir / "child.log"
    if not path.is_file():
        return []
    markers = ("Capturing CUDA graphs", "Graph capturing finished", "torch.compile take",
               "cudagraph_mode", "Compiling a graph", "init engine")
    return [line.strip()[:220] for line in path.read_text(errors="replace").splitlines()
            if any(marker in line for marker in markers)][:20]


def analyze(diagnostic: Path, formal_root: Path) -> dict[str, Any]:
    default_dir = diagnostic / f"{MODE}-default"
    eager_dir = diagnostic / f"{MODE}-eager"
    capture = json.loads((default_dir / "capture.json").read_text())
    counts = {"gsm8k": 1319, "humaneval": 164}
    benchmarks = {}
    for slug, _, stage in BENCHMARKS:
        formal = formal_benchmark(formal_root / "processes" / stage)
        if formal is None:
            raise ReportError(f"formal {stage} has an example without telemetry")
        benchmarks[slug] = paired_benchmark(
            formal, measured_benchmark(default_dir / f"{slug}_per_example.jsonl"), counts[slug]
        )
    return {
        "run": json.loads((diagnostic / "run.json").read_text()),
        "capture": capture,
        "engine_log": engine_log_lines(default_dir),
        "pg19": {
            "formal_eager": formal_pg19(formal_root),
            "eager_control": measured_pg19(eager_dir),
            "default": measured_pg19(default_dir),
            # Present when --moe-backend forced the default execution's MoE
            # kernel: vLLM's own choice, timed in the same pod session.
            "default_control": measured_pg19(diagnostic / f"{MODE}-default-control"),
        },
        "benchmarks": benchmarks,
    }


def report_method(analysis: dict[str, Any], execution: str) -> dict[str, float]:
    """TPS = mean benchmark TPF / PG-19 forward time, as the technical report computes it."""
    pg19 = analysis["pg19"]["formal_eager" if execution == "eager" else "default"]
    tpf = {slug: analysis["benchmarks"][slug][execution]["tpf"] for slug, _, _ in BENCHMARKS}
    mean_tpf = statistics.mean(tpf.values())
    return {"t_fwd": pg19["t_fwd_e2e"], **tpf, "mean_tpf": mean_tpf, "tps": mean_tpf / pg19["t_fwd_e2e"]}


def _ms(value: float | None) -> str:
    return "—" if value is None else f"{1000 * value:.1f} ms"


def render(analysis: dict[str, Any]) -> str:
    run = analysis["run"]
    compilation = analysis["capture"]["compilation"]
    out = [
        "# KV_BF16 in vLLM's default mode (torch.compile + CUDA graphs)",
        "",
        "**Operational study, not a formal result.** The formal comparison runs both cache "
        "modes eagerly; this measures `KV_BF16` alone with `enforce_eager=False` and every "
        "other engine argument unchanged.",
        "",
        f"- Script commit `{run['script_commit']}`, image `{run.get('image_reference')}`, "
        f"GPU `{run['gpu'].get('uuid')}`.",
        f"- Exits: {run['exits']}.",
        f"- Front-end compile settings: mode `{compilation.get('mode')}`, cudagraph mode "
        f"`{compilation.get('cudagraph_mode')}`, capture sizes "
        f"`{compilation.get('cudagraph_capture_sizes')}`, MoE kernel "
        f"`{analysis['capture'].get('moe_backend', 'auto')}`, engine start "
        f"{analysis['capture']['engine_init_seconds']:.0f} s.",
        "",
    ]
    if analysis["engine_log"]:
        out += ["Engine log:", "", "```", *analysis["engine_log"], "```", ""]

    out += [
        "## PG-19 (4,096-token prompt)",
        "",
        "Medians of timed generations. t_fwd E2E is the request clock less prefill over every "
        "forward; t_fwd GPU is the median denoise step's CUDA-Event window; the host window is "
        "valid only in eager, where the host is the bottleneck.",
        "",
        "| Execution | Runs | Tokens | TPF | Forwards | t_fwd E2E | t_fwd GPU | Host window | TPS observed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("formal_eager", "Eager, formal run"), ("eager_control", "Eager, this session"),
                       ("default", "Default mode"),
                       ("default_control", "Default mode, vLLM's MoE kernel, this session")):
        row = analysis["pg19"][key]
        if row is None:
            out.append(f"| {label} | — | | | | | | | |")
            continue
        out.append(
            f"| {label} | {row['runs']} | {row['tokens']:.0f} | {row['tpf']:.2f} | {row['forwards']:.0f} | "
            f"{_ms(row['t_fwd_e2e'])} | {_ms(row.get('t_fwd_gpu'))} | {_ms(row['host_window'])} | "
            f"{row['tps_observed']:.1f} |"
        )
    out.append("")

    for slug, name, _ in BENCHMARKS:
        bench = analysis["benchmarks"][slug]
        paired = bench["paired"]
        low, high = paired["bootstrap_ci95_accuracy_difference"]
        out += [
            f"## {name}, every fourth example ({bench['eager']['examples']}), paired with the formal run",
            "",
            "| Execution | Accuracy | TPF per request | TPF pooled | Tokens | Forwards | t_fwd E2E | t_fwd GPU | TPS per request |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for execution, label in (("eager", "Eager, formal run"), ("default", "Default mode")):
            row = bench[execution]
            out.append(
                f"| {label} | {row['accuracy']:.4f} | {row['tpf']:.2f} | {row['tpf_pooled']:.2f} | "
                f"{row['tokens']:.0f} | {row['forwards']:.1f} | {_ms(row['t_fwd_e2e'])} | "
                f"{_ms(row.get('t_fwd_gpu'))} | {row['tps_observed']:.1f} |"
            )
        out += [
            "",
            f"Accuracy difference {paired['accuracy_difference']:+.4f}, 95% CI [{low:+.4f}, {high:+.4f}], "
            f"McNemar p = {paired['mcnemar_exact_two_sided_p_value']:.3g} "
            f"({paired['baseline_only_correct']} eager-only, {paired['candidate_only_correct']} default-only). "
            f"Identical outputs: {bench['identical_outputs']} of {bench['eager']['examples']}.",
            "",
        ]

    eager, default = report_method(analysis, "eager"), report_method(analysis, "default")
    report_tpf = statistics.mean(tpf for tpf, _ in REPORT_TABLE4.values())
    out += [
        "## Decode throughput by the technical report's method",
        "",
        "TPS = mean of the two benchmarks' per-request TPF / PG-19 t_fwd E2E. The subsets' TPF, "
        "so the eager figure differs from `report.md`, which uses the complete sets.",
        "",
        "| | t_fwd | TPF GSM8K | TPF HumanEval | Mean TPF | TPS |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Eager (formal run) | {_ms(eager['t_fwd'])} | {eager['gsm8k']:.2f} | {eager['humaneval']:.2f} | "
        f"{eager['mean_tpf']:.2f} | {eager['tps']:.0f} |",
        f"| Default mode | {_ms(default['t_fwd'])} | {default['gsm8k']:.2f} | {default['humaneval']:.2f} | "
        f"{default['mean_tpf']:.2f} | {default['tps']:.0f} |",
        f"| Technical report (Table 4, no-think) | {REPORT_T_FWD_MS:.2f} ms | {REPORT_TABLE4['gsm8k'][0]} | "
        f"{REPORT_TABLE4['humaneval'][0]} | {report_tpf:.2f} | "
        f"{statistics.mean(tps for _, tps in REPORT_TABLE4.values()):.0f} |",
        "",
        f"- Default mode over eager: **{default['tps'] / eager['tps']:.2f}×** "
        f"(forward time {eager['t_fwd'] / default['t_fwd']:.2f}×).",
        f"- Remaining forward-time gap to the report: {default['t_fwd'] * 1000 / REPORT_T_FWD_MS:.2f}× "
        f"end to end"
        + (
            f"; GPU step {analysis['pg19']['default']['t_fwd_gpu'] * 1000 / REPORT_GPU_MS:.2f}× its "
            f"{REPORT_GPU_MS} ms."
            if analysis["pg19"]["default"] and "t_fwd_gpu" in analysis["pg19"]["default"]
            else "."
        ),
        f"- Remaining TPF gap: {report_tpf / default['mean_tpf']:.2f}×.",
        "",
        "## Sanity checks",
        "",
    ]
    out += [f"- {line}" for line in sanity(analysis)]
    return "\n".join(out) + "\n"


def sanity(analysis: dict[str, Any]) -> list[str]:
    lines = []
    formal = analysis["pg19"]["formal_eager"]
    control = analysis["pg19"]["eager_control"]
    if control is None and analysis["pg19"].get("default_control") is not None:
        lines.append("info: no eager control; this session's control is vLLM's own MoE kernel.")
    elif control is None:
        lines.append("FAIL: no eager control in this session.")
    else:
        drift = control["t_fwd_e2e"] / formal["t_fwd_e2e"] - 1
        verdict = "ok" if abs(drift) <= EAGER_CONTROL_TOLERANCE else "FAIL"
        lines.append(f"{verdict}: eager control forward time {drift:+.1%} from the formal run "
                     f"(tolerance ±{EAGER_CONTROL_TOLERANCE:.0%}).")
        if analysis["pg19"]["default"] is not None:
            lines.append(f"info: same-session speedup, eager control over default mode: "
                         f"{control['t_fwd_e2e'] / analysis['pg19']['default']['t_fwd_e2e']:.2f}×.")
    kernel_control = analysis["pg19"].get("default_control")
    if kernel_control is not None and analysis["pg19"]["default"] is not None:
        lines.append(f"info: same-session speedup of the forced MoE kernel over vLLM's choice: "
                     f"{kernel_control['t_fwd_e2e'] / analysis['pg19']['default']['t_fwd_e2e']:.3f}×.")
    full = any("Capturing CUDA graphs (FULL)" in line for line in analysis["engine_log"])
    lines.append(f"{'ok' if full else 'FAIL'}: the engine log "
                 f"{'shows' if full else 'does not show'} a full CUDA graph capture.")
    default = analysis["pg19"]["default"]
    if default is not None and "t_fwd_gpu" in default:
        lines.append(f"info: default-mode step is {default['t_fwd_e2e'] / default['t_fwd_gpu']:.2f}× its "
                     f"GPU window end to end; host window {default['host_window'] / default['t_fwd_gpu']:.2f}×.")
    lines.append("info: repeats in one engine generate different text under the same seed (sampler "
                 "state carries across requests), so outputs pair by prompt, not by random stream.")
    for slug, name, _ in BENCHMARKS:
        outliers = analysis["benchmarks"][slug]["outliers"]
        verdict = "ok" if not outliers else "check"
        lines.append(f"{verdict}: {name} requests above {OUTLIER_FACTOR:g}× the median forward time: "
                     f"{outliers or 'none'}.")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("diagnostic", type=Path)
    parser.add_argument("--formal-root", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    text = render(analyze(args.diagnostic, args.formal_root))
    if args.markdown:
        args.markdown.write_text(text, encoding="utf-8")
        print(f"wrote {args.markdown}")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
