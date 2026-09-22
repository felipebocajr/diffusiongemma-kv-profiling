#!/usr/bin/env python3
"""Render a run's artifacts as a report a person can read.

`summary.json` holds everything the run measured, but as 33 keys of nested
JSON, and `state.json` is orchestration bookkeeping rather than results. This
turns an artifact root into prose and tables: what ran, what it measured, and
what each number means.

    python3 scripts/report_h100_run.py <artifact-root>
    python3 scripts/report_h100_run.py <artifact-root> --markdown report.md

It only reads. It works on a smoke root as well as a formal one, and says
loudly which it is, because smoke numbers must never be reported as results.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

BF16 = "KV_BF16"
INT4 = "INT4_CANVAS256"
BENCHMARKS = (("gsm8k", "GSM8K"), ("humaneval", "HumanEval"))
# The DiffusionGemma technical report's batch-1 decode throughput: one
# denoising step timed with 4096 input and 1024 output tokens, times the
# average TPF of its seven benchmarks.
REPORT_T_FWD_MS = 13.56
REPORT_TPF = 19.74
REPORT_TPS = 1456


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    return list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))


def _gb(value: float) -> str:
    return f"{value / 1_000_000_000:.3f} GB" if value >= 1e9 else f"{value / 1_000_000:.1f} MB"


def _section(out: list[str], title: str) -> None:
    out += ["", f"## {title}", ""]


def _header(out: list[str], root: Path, summary: dict[str, Any]) -> None:
    kind = summary.get("run_kind", "unknown")
    formal = summary.get("formal_results")
    out += [f"# {summary.get('experiment', 'run')} — {root.name}", ""]
    if formal is not True:
        out += [
            f"> **This is a `{kind}` run — not a result.** It runs the same 30 processes "
            "over a small slice of each quality set to prove the pipeline works. "
            "Its numbers must never be reported as findings.",
            "",
        ]
    identity = summary.get("release_identity") or {}
    out += [
        f"- source commit: `{identity.get('source_commit', '?')}`",
        f"- image: `{identity.get('image_reference', '?')}`",
        f"- config sha256: `{summary.get('config_sha256', '?')}`",
    ]


def _memory(out: list[str], root: Path) -> None:
    rows = _csv_rows(root / "results" / "memory.csv")
    if not rows:
        return
    _section(out, "Memory — what INT4 buys")
    by_capacity: dict[str, dict[str, int]] = {}
    for row in rows:
        by_capacity.setdefault(row["token_capacity"], {})[row["mode"]] = int(row["total_bytes"])
    out += ["| Tokens | " + BF16 + " | " + INT4 + " | Ratio |", "|---:|---:|---:|---:|"]
    ratios = []
    for capacity, modes in sorted(by_capacity.items(), key=lambda kv: int(kv[0])):
        dense, packed = modes.get(BF16), modes.get(INT4)
        if not dense or not packed:
            continue
        ratio = dense / packed
        ratios.append(ratio)
        out.append(f"| {int(capacity):,} | {_gb(dense)} | {_gb(packed)} | **{ratio:.3f}x** |")
    if ratios:
        spread = max(ratios) - min(ratios)
        out += [
            "",
            f"16 bits to 4 bits predicts exactly 4x. The measured {min(ratios):.3f}x falls "
            "short because INT4 must also store per-channel scale factors to reconstruct "
            "values. The ratio varies by "
            f"{spread:.2e} across a {int(max(by_capacity, key=int)) // int(min(by_capacity, key=int))}x "
            "range of capacities, which is the signature of a deterministic accounting "
            "fact rather than a measurement.",
        ]


def _throughput(out: list[str], summary: dict[str, Any], root: Path) -> None:
    throughput = summary.get("throughput") or {}
    if not throughput:
        return
    _section(out, "Throughput — what INT4 costs")
    out += ["| Mode | Runs | Median TPS | Min | Max | Spread |", "|---|---:|---:|---:|---:|---:|"]
    for mode in (BF16, INT4):
        entry = throughput.get(mode)
        if not entry:
            continue
        median = entry["tps_observed_median"]
        low, high = entry["tps_observed_min"], entry["tps_observed_max"]
        out.append(
            f"| `{mode}` | {entry['runs']} | **{median:.1f}** | {low:.1f} | {high:.1f} "
            f"| {(high - low) / median * 100:.0f}% |"
        )
    ratio = throughput.get("int4_over_bf16_tps_observed_median_ratio")
    if ratio:
        out += [
            "",
            f"INT4 runs at {ratio * 100:.1f}% of dense throughput — **{1 / ratio:.2f}x slower**. "
            "Dense hands its cache straight to FlashAttention in one call per layer; each step, "
            "INT4 first rebuilds its committed prefix from 4-bit values and scales into a "
            "BF16 staging workspace, re-applying positional rotation, then attends it and the "
            "current canvas in separate FlashAttention calls and merges them. This is a "
            "statement about this implementation, not about INT4 caching in principle.",
        ]
    forwards = [
        (row["mode"], int(round(int(row["finalized_output_tokens"]) / float(row["tpf"]))))
        for row in _csv_rows(root / "results" / "throughput.csv")
        if row.get("tpf")
    ]
    if forwards:
        dense = sorted({n for mode, n in forwards if mode == BF16})
        packed = sorted({n for mode, n in forwards if mode == INT4})
        out += [
            "",
            f"Denoising forwards per generation — dense: {dense}, INT4: {packed}. "
            "More forwards for the same token count means quantization perturbs the "
            "diffusion trajectory; differing values within a mode mean it is not "
            "run-to-run deterministic.",
        ]


def _benchmark_tpf(process_dir: Path) -> tuple[float, float] | None:
    """Pooled and per-request mean TPF of one quality stage, or None if incomplete.

    TPF is ``finalized_tokens / (denoising_forwards + canvases - 1)``, as in
    the throughput stage.  vLLM suffixes the telemetry's request ids, so each
    example is matched on the id before the last ``-``.
    """
    examples_path = process_dir / "per_example.jsonl"
    if not examples_path.is_file():
        return None
    examples = [
        json.loads(line)
        for line in examples_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    telemetry: dict[str, dict[str, Any]] = {}
    # A resumed stage writes later attempts; the last record of a request wins.
    for path in sorted(process_dir.glob("quality_telemetry_attempt_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                telemetry[str(record["request_id"]).rsplit("-", 1)[0]] = record
    rows = [telemetry.get(str(example["telemetry_request_id"])) for example in examples]
    if not rows or any(row is None for row in rows):
        return None
    tokens = [int(row["finalized_tokens"]) for row in rows]
    forwards = [
        int(row["denoising_forwards"]) + int(row["causal_encoder_forwards"]) - 1 for row in rows
    ]
    if min(forwards) <= 0:
        return None
    per_request = [t / f for t, f in zip(tokens, forwards, strict=True)]
    return sum(tokens) / sum(forwards), sum(per_request) / len(per_request)


def _report_method_throughput(out: list[str], root: Path) -> None:
    """Decode throughput computed the way the technical report computes it."""
    t_fwd: dict[str, list[float]] = {}
    tpf_same_task: dict[str, list[float]] = {}
    for row in _csv_rows(root / "results" / "throughput.csv"):
        t_fwd.setdefault(row["mode"], []).append(float(row["t_fwd_denoise_seconds"]))
        tpf_same_task.setdefault(row["mode"], []).append(float(row["tpf"]))
    table = []
    for mode in (BF16, INT4):
        if not t_fwd.get(mode):
            continue
        tpf = {}
        for slug, name in BENCHMARKS:
            matches = sorted((root / "processes").glob(f"*-quality-{slug}-{mode.lower()}"))
            measured = _benchmark_tpf(matches[-1]) if matches else None
            if measured is None:
                return
            tpf[name] = measured
        seconds = sum(t_fwd[mode]) / len(t_fwd[mode])
        pooled = sum(value[0] for value in tpf.values()) / len(tpf)
        per_request = sum(value[1] for value in tpf.values()) / len(tpf)
        same_task = sum(tpf_same_task[mode]) / len(tpf_same_task[mode])
        table.append((mode, seconds, tpf, pooled, per_request, same_task))
    if not table:
        return
    _section(out, "Decode throughput — the technical report's method")
    names = [name for _, name in BENCHMARKS]
    out += [
        f"The DiffusionGemma report times one denoising step with 4,096 input and 1,024 output "
        f"tokens (t_fwd = {REPORT_T_FWD_MS} ms) and divides the average TPF of its seven "
        f"benchmarks by it: {REPORT_TPF} / {REPORT_T_FWD_MS} ms = **{REPORT_TPS} TPS**. "
        "The same here: t_fwd from the throughput stage, which uses the same shape, and TPF "
        f"from every request of the {' and '.join(names)} stages.",
        "",
        "| Mode | t_fwd (4,096 in / 1,024 out) | "
        + " | ".join(f"TPF {name}" for name in names)
        + " | Mean TPF | **TPS, report method** | Report |",
        "|---|---:|" + "---:|" * len(names) + "---:|---:|---:|",
    ]
    for mode, seconds, tpf, _, per_request, _ in table:
        out.append(
            f"| `{mode}` | {seconds * 1000:.1f} ms | "
            + " | ".join(f"{tpf[name][1]:.2f}" for name in names)
            + f" | {per_request:.2f} | **{per_request / seconds:.0f}** | {REPORT_TPS} |"
        )
    out += [
        "",
        "As in the report's Table 4, each benchmark's TPF is the mean over its requests "
        "(there, GSM8K's 298 mean tokens over 13.2 mean forwards is 22.6, but its TPF is "
        "24.1), and benchmarks are then averaged. Pooling all tokens over all forwards "
        "weights long answers, which unmask fewer tokens per step: "
        + ", ".join(
            f"`{mode}` pooled TPF {pooled:.2f}, {pooled / seconds:.0f} TPS"
            for mode, seconds, _, pooled, _, _ in table
        )
        + ".",
        "",
        "Two cautions. The TPF comes from short benchmark prompts and the t_fwd from a "
        "4,096-token prompt, so no single request runs at this rate: on the throughput "
        "stage's own long-form prompt TPF is "
        + ", ".join(f"{same_task:.2f} (`{mode}`)" for mode, _, _, _, _, same_task in table)
        + ". And most of the remaining gap to the report is t_fwd: its step spends 12.63 ms "
        "on the GPU and 13.56 ms end to end, while this configuration runs eager, without "
        "CUDA graphs, and idles the GPU between launches.",
    ]


def _correctness(out: list[str], summary: dict[str, Any]) -> None:
    parity = summary.get("reader_parity") or {}
    if not parity:
        return
    _section(out, "Correctness — is the INT4 path actually right?")
    tolerances = parity.get("tolerances") or {}
    elements = parity.get("output_elements")
    violations = parity.get("output_violations")
    rate = parity.get("output_violation_rate")
    out += ["| Check | Measured | Allowed | Reading |", "|---|---:|---:|---|"]
    out.append(
        f"| RoPE vs vLLM's own rotation | **{parity.get('rope_max_relative_error')}** "
        f"| {tolerances.get('rope_max_relative_error')} | "
        "Exactly zero means bit-for-bit identical |"
    )
    out.append(
        f"| Softmax normalizer (LSE) | {parity.get('lse_max_abs_error'):.3g} "
        f"| {tolerances.get('lse_max_abs_error')} | "
        "Both readers attend the same tokens with the same weights |"
    )
    if elements and rate is not None:
        out.append(
            f"| Elements past tolerance | {violations:,} of {elements:,} (rate {rate:.2g}) "
            f"| {tolerances.get('output_violation_rate')} | "
            f"1 in {round(1 / rate):,} |"
        )
    else:
        out.append(
            f"| Elements past tolerance | {violations:,} | 0 | "
            "population not recorded by this run |"
        )
    out.append(
        f"| Worst single element | {parity.get('output_max_tolerance_ratio'):.3f}x tolerance "
        f"| {tolerances.get('output_max_tolerance_ratio')}x | "
        "A wrong index or mask would be order-one |"
    )
    out += [
        "",
        "**The LSE line is the load-bearing one.** Two readers summing in different "
        "orders disagree in the last rounding digit; that is unavoidable and is what the "
        "rate measures. But if one reader ever read the *wrong tokens* — a window "
        "off-by-one, a bad index — the softmax normalizer would shift by roughly the "
        "weight of the token involved, orders of magnitude more than observed. That is "
        "what separates rounding from a defect.",
    ]
    trace = summary.get("direct_trace_comparison") or {}
    if trace:
        out += [
            "",
            f"The two INT4 readers produced identical text: **{trace.get('identical')}** "
            f"(common prefix {trace.get('common_prefix_tokens')} tokens). This is recorded, "
            "never gated: one flipped sampling decision diverges every later canvas, so "
            "equality here would be luck, not correctness.",
        ]


def _quality(out: list[str], summary: dict[str, Any]) -> None:
    quality = summary.get("quality") or {}
    if not quality:
        return
    _section(out, "Quality — does the answer change?")
    gsm8k, humaneval = quality.get("gsm8k") or {}, quality.get("humaneval") or {}
    out += ["| Benchmark | Mode | Examples | Score |", "|---|---|---:|---:|"]
    for mode in (BF16, INT4):
        if mode in gsm8k:
            entry = gsm8k[mode]
            out.append(
                f"| GSM8K | `{mode}` | {entry['examples']:,} | {entry['exact_match']:.4f} |"
            )
    for mode in (BF16, INT4):
        if mode in humaneval:
            entry = humaneval[mode]
            out.append(
                f"| HumanEval | `{mode}` | {entry['examples']:,} | {entry['pass_at_1']:.4f} |"
            )
    statistics = summary.get("quality_statistics") or {}
    for name in ("gsm8k", "humaneval"):
        block = (statistics.get(name) or {}).get("all_examples")
        if not block:
            continue
        low, high = block.get("bootstrap_ci95_accuracy_difference", (None, None))
        out += [
            "",
            f"**{name}** — accuracy difference {block['accuracy_difference']:+.4f}, "
            f"95% CI [{low:+.4f}, {high:+.4f}], "
            f"McNemar exact two-sided p = {block['mcnemar_exact_two_sided_p_value']:.4g}. "
            f"{block['baseline_only_correct']} examples only the baseline got right, "
            f"{block['candidate_only_correct']} only INT4.",
        ]
        if block["examples"] < 100:
            out.append(
                f"  With {block['examples']} examples this discriminates nothing; it proves "
                "the prompt template, answer extraction and scoring all work."
            )
    violations = summary.get("quality_int4_contract_violations") or {}
    if violations:
        out += ["", f"INT4 contract violations by benchmark: {json.dumps(violations)}."]


def _numerics(out: list[str], summary: dict[str, Any]) -> None:
    maxima = summary.get("numerical_error_maxima") or {}
    if not maxima:
        return
    _section(out, "Kernel numerics against the CPU oracle")
    out += ["| Quantity | Max absolute error |", "|---|---:|"]
    for key, value in sorted(maxima.items()):
        out.append(f"| {key.replace('_', ' ')} | {value:.6g} |")
    out += [
        "",
        "Reconstruction error is the price of 4-bit storage itself and is expected to be "
        "the largest number here. What matters is that attention output and LSE errors "
        "stay small: the quantization noise does not amplify through the attention.",
    ]


def _stages(out: list[str], root: Path) -> None:
    state_path = root / "state.json"
    if not state_path.is_file():
        return
    processes = _load(state_path).get("processes", {})
    _section(out, "Stages")
    bad = [(k, v.get("status")) for k, v in processes.items() if v.get("status") != "complete"]
    total = len(processes)
    out.append(f"{total - len(bad)} of {total} processes complete.")
    if bad:
        out += ["", "Not complete:"] + [f"- `{pid}` — {status}" for pid, status in bad]
    times = []
    for pid, record in processes.items():
        start, end = record.get("started_at_utc"), record.get("finished_at_utc")
        if start and end:
            seconds = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
            times.append((seconds, pid))
    if times:
        out += ["", "Slowest stages:", ""]
        out += [f"- `{pid}` — {seconds:,.0f}s" for seconds, pid in sorted(times, reverse=True)[:6]]
        out += ["", f"Total wall time: {sum(s for s, _ in times) / 60:.1f} min."]


def render(root: Path) -> str:
    summary_path = root / "results" / "summary.json"
    out: list[str] = []
    if not summary_path.is_file():
        out += [
            f"# {root.name}",
            "",
            "**No `results/summary.json`.** The run did not reach aggregation, so there are "
            "no consolidated results. Stage status follows.",
        ]
        _stages(out, root)
        return "\n".join(out)
    summary = _load(summary_path)
    _header(out, root, summary)
    _memory(out, root)
    _throughput(out, summary, root)
    _report_method_throughput(out, root)
    _correctness(out, summary)
    _quality(out, summary)
    _numerics(out, summary)
    _stages(out, root)
    out += ["", "---", "", f"Raw tables: `{root / 'results'}`"]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("--markdown", type=Path, help="also write the report to this file")
    args = parser.parse_args()
    report = render(args.artifact_root)
    print(report)
    if args.markdown:
        args.markdown.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
