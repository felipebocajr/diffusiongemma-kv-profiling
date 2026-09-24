#!/usr/bin/env python3
"""Pair the attention-causality diagnostic with the final run's FA4 control.

    uv run python scripts/report_attention_diagnostic.py <attention-causality-root> \
        --final-root <final-run-root> [--study-root <bf16-default-mode-root>] [--markdown out.md]

Both sides run ``KV_BF16`` eager on the same image, prompts, and sampling,
and differ only in the attention backend:

- the final run's ``bf16-eager`` runs on FA4, which in the pinned vLLM ignores
  the per-request causal flag;
- the diagnostic's ``bf16-eager-triton`` runs on Triton, which applies it.

Metrics cover the examples both recorded, averaged per sample as Table 4 does.
TPF and DNS count committed canvases only (``report_final_run.request_metrics``).
The optional study root adds the same examples without thinking (FA4, default
mode) for context.  The output is a diagnostic, never a result.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import report_final_run as final_report  # noqa: E402

from dgkv.int4_runtime.experiment_worker import _paired_binary_statistics  # noqa: E402

ReportError = final_report.ReportError
KIND = "attention_causality_diagnostic"
DIAGNOSTIC = "bf16-eager-triton"
CONTROL = "bf16-eager"
STUDY = "KV_BF16-default"
BENCHMARKS = final_report.BENCHMARKS
CANVAS = final_report.CANVAS
REPORT_THINK = final_report.REPORT_THINK
PAIRED_SEED = final_report.PAIRED_SEED
RESAMPLES = 10_000
_ATTENTION = re.compile(r"Using AttentionBackendEnum\.(\w+) backend")
# Each side must have run what it claims: the backend the capture resolved,
# the one the engine log announced, eager, and vLLM's Triton MoE kernel.
EXPECTED = {"diagnostic": "TRITON_ATTN", "control": "FLASH_ATTN"}


def example_row(record: dict[str, Any]) -> dict[str, Any]:
    telemetry = record["telemetry"]
    commits = final_report.canvases(telemetry)
    thinking = record.get("thinking") or {}
    return {
        "correct": bool(record["exact_match"]),
        "thinking_state": thinking.get("state"),
        "full_steps": [steps for steps, tokens in commits if tokens == CANVAS],
        # The first canvas conditions on the prompt alone, whatever came later.
        "first_full_steps": commits[0][0] if commits[0][1] == CANVAS else None,
        **final_report.request_metrics(telemetry),
    }


def load_rows(path: Path) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    for record in final_report.read_jsonl(path):
        index = int(record["index"])
        if index in rows:
            raise ReportError(f"{path}: example {index} was recorded twice")
        rows[index] = example_row(record)
    if not rows:
        raise ReportError(f"{path} recorded no examples")
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    full = [steps for row in rows for steps in row["full_steps"]]
    first = [row["first_full_steps"] for row in rows if row["first_full_steps"] is not None]
    return {
        "examples": len(rows),
        "accuracy": sum(row["correct"] for row in rows) / len(rows),
        "tpf": statistics.fmean(row["tpf"] for row in rows),
        "dns": statistics.fmean(row["dns"] for row in rows),
        "forwards": statistics.fmean(row["forwards"] for row in rows),
        "tokens": statistics.fmean(row["tokens"] for row in rows),
        "full_canvas_steps": statistics.fmean(full) if full else None,
        "first_full_canvas_steps": statistics.fmean(first) if first else None,
        "unterminated": sum(row["thinking_state"] == "unterminated" for row in rows),
    }


def paired_mean(control: list[float], candidate: list[float], *, seed: int) -> dict[str, Any]:
    """Mean per-example change, candidate less control, with a percentile bootstrap CI."""
    differences = [after - before for before, after in zip(control, candidate, strict=True)]
    generator = random.Random(seed)
    means = sorted(
        statistics.fmean(generator.choices(differences, k=len(differences))) for _ in range(RESAMPLES)
    )
    return {
        "mean": statistics.fmean(differences),
        "ci95": [means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]],
    }


def gap_closed(control: float, candidate: float, report: float) -> float | None:
    """The share of the control's distance from the report that the candidate removes."""
    gap = control - report
    return None if gap == 0 else (control - candidate) / gap


def evidence(directory: Path) -> dict[str, Any]:
    backends: set[str] = set()
    for log in sorted(directory.glob("child_attempt_*.log")):
        backends.update(_ATTENTION.findall(log.read_text(encoding="utf-8", errors="replace")))
    return {**final_report.engine_evidence(directory), "attention_backends": sorted(backends)}


def check_evidence(side: str, found: dict[str, Any]) -> None:
    backend = EXPECTED[side]
    resolved = found["runtime"].get("attention_backend")
    if resolved != backend or found["attention_backends"] != [backend]:
        raise ReportError(
            f"the {side} ran attention {resolved} (log: {found['attention_backends']}), not {backend}"
        )
    if found["enforce_eager"] is not True:
        raise ReportError(f"the {side} did not run eager")
    if found["moe_backends"] != ["TRITON"]:
        raise ReportError(f"the {side} ran MoE kernels {found['moe_backends']}, not TRITON")


def analyze(root: Path, final_root: Path, study_root: Path | None = None) -> dict[str, Any]:
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    if run.get("kind") != KIND:
        raise ReportError(f"{root} is not an attention-causality root")
    strides = {name: int(value) for name, value in run["protocol"]["strides"].items()}
    found = {"diagnostic": evidence(root / DIAGNOSTIC), "control": evidence(final_root / CONTROL)}
    for side, side_evidence in found.items():
        check_evidence(side, side_evidence)
    benchmarks: dict[str, Any] = {}
    for slug, name, total in BENCHMARKS:
        planned = set(range(0, total, strides[slug]))
        diagnostic = load_rows(root / DIAGNOSTIC / f"{slug}.jsonl")
        control = load_rows(final_root / CONTROL / f"{slug}.jsonl")
        stray = sorted(set(diagnostic) - planned)
        if stray:
            raise ReportError(f"{slug}: examples {stray[:5]} are outside the recorded stride {strides[slug]}")
        common = sorted(set(diagnostic) & set(control))
        if not common:
            raise ReportError(f"{slug}: no example was recorded by both sides")
        before = [control[index] for index in common]
        after = [diagnostic[index] for index in common]
        summary = {"control": summarize(before), "diagnostic": summarize(after)}
        report = REPORT_THINK[slug]
        entry: dict[str, Any] = {
            "name": name,
            "planned": len(planned),
            "recorded": len(diagnostic),
            "paired": len(common),
            **summary,
            "report": report,
            "accuracy_change": _paired_binary_statistics(
                [row["correct"] for row in before], [row["correct"] for row in after], seed=PAIRED_SEED
            ),
            "tpf_change": paired_mean(
                [row["tpf"] for row in before], [row["tpf"] for row in after], seed=PAIRED_SEED
            ),
            "dns_change": paired_mean(
                [row["dns"] for row in before], [row["dns"] for row in after], seed=PAIRED_SEED
            ),
            "dns_gap_closed": gap_closed(summary["control"]["dns"], summary["diagnostic"]["dns"], report["dns"]),
            "tpf_gap_closed": gap_closed(summary["control"]["tpf"], summary["diagnostic"]["tpf"], report["tpf"]),
        }
        if study_root is not None:
            study = load_rows(study_root / STUDY / f"{slug}_per_example.jsonl")
            overlap = [index for index in common if index in study]
            if overlap:
                entry["no_thinking"] = summarize([study[index] for index in overlap])
        benchmarks[slug] = entry
    return {
        "root": str(root),
        "final_root": str(final_root),
        "study_root": None if study_root is None else str(study_root),
        "strides": strides,
        "evidence": found,
        "benchmarks": benchmarks,
    }


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _num(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value:,.{digits}f}"


def _signed(value: float, digits: int = 2) -> str:
    return f"{value:+.{digits}f}"


def _share(value: float | None) -> str:
    # ``round`` returns an int, which has no negative zero.
    return "—" if value is None else f"{round(100 * value)}%"


def render(analysis: dict[str, Any]) -> str:
    found = analysis["evidence"]
    lines = [
        "# Attention-causality diagnostic",
        "",
        "FA4 in the pinned vLLM ignores the per-request causal flag (vllm-project/vllm#46659, fixed upstream on "
        "2026-06-29), so the prompt prefill and every canvas commit run bidirectionally in the full-attention "
        "layers. This pairs `KV_BF16` eager on Triton attention, which applies the flag, with the final run's "
        "`KV_BF16` eager on FA4, example by example, with thinking on. It is a diagnostic, never a result.",
        "",
        f"Diagnostic `{analysis['root']}`; control `{analysis['final_root']}/{CONTROL}`. Attention: diagnostic "
        f"{found['diagnostic']['runtime'].get('attention_backend')}, control "
        f"{found['control']['runtime'].get('attention_backend')}, each confirmed by its engine log; both eager, "
        "MoE TRITON.",
        "",
        "## Per configuration (same examples)",
        "",
        "| Benchmark | Examples | Configuration | Accuracy | TPF | DNS | Steps per full canvas | "
        "First full canvas | Forwards | Tokens | Never closed |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in analysis["benchmarks"].values():
        rows = [("FA4, thinking (final run)", entry["control"]), ("Triton, thinking (diagnostic)", entry["diagnostic"])]
        if "no_thinking" in entry:
            rows.append(("FA4, no thinking (study)", entry["no_thinking"]))
        for label, summary in rows:
            lines.append(
                f"| {entry['name']} | {summary['examples']} | {label} | {_pct(summary['accuracy'])} | "
                f"{summary['tpf']:.2f} | {summary['dns']:.2f} | {_num(summary['full_canvas_steps'])} | "
                f"{_num(summary['first_full_canvas_steps'])} | {summary['forwards']:.1f} | "
                f"{summary['tokens']:,.0f} | {summary['unterminated']} |"
            )
        report = entry["report"]
        lines.append(
            f"| {entry['name']} | all | Report, Think (Table 4) | {_pct(report['accuracy'])} | {report['tpf']:.1f} | "
            f"{report['dns']:.1f} | — | — | {report['forwards']:.1f} | {report['tokens']:,} | — |"
        )
    lines += [
        "",
        "## Change with Triton (diagnostic less control, paired)",
        "",
        "| Benchmark | Paired | Accuracy (pp) [95% CI] | McNemar p | TPF [95% CI] | DNS [95% CI] | "
        "DNS gap to the report closed | TPF gap closed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in analysis["benchmarks"].values():
        accuracy = entry["accuracy_change"]
        low, high = accuracy["bootstrap_ci95_accuracy_difference"]
        tpf, dns = entry["tpf_change"], entry["dns_change"]
        lines.append(
            f"| {entry['name']} | {entry['paired']} | {_signed(100 * accuracy['accuracy_difference'], 1)} "
            f"[{_signed(100 * low, 1)}, {_signed(100 * high, 1)}] | "
            f"{accuracy['mcnemar_exact_two_sided_p_value']:.3f} | {_signed(tpf['mean'])} "
            f"[{_signed(tpf['ci95'][0])}, {_signed(tpf['ci95'][1])}] | {_signed(dns['mean'])} "
            f"[{_signed(dns['ci95'][0])}, {_signed(dns['ci95'][1])}] | {_share(entry['dns_gap_closed'])} | "
            f"{_share(entry['tpf_gap_closed'])} |"
        )
    incomplete = [
        f"{entry['name']} recorded {entry['recorded']} of {entry['planned']} planned examples"
        for entry in analysis["benchmarks"].values()
        if entry["recorded"] != entry["planned"]
    ]
    lines += [
        "",
        "A gap share is how much of the control's distance from Table 4's Think column the diagnostic removes: "
        "100% reaches the report, 0% changes nothing. A large share means the ignored causal flag explains the "
        "excess denoising steps, and fixing FA4 in both cache paths should recover it; a share near zero leaves "
        "the FP8 checkpoint as the next suspect.",
    ]
    if incomplete:
        lines += ["", "Incomplete: " + "; ".join(incomplete) + "."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="an attention-causality diagnostic root")
    parser.add_argument("--final-root", type=Path, required=True, help="the final-run root holding the FA4 control")
    parser.add_argument("--study-root", type=Path, help="the 2026-09-23 bf16-default-mode study, for no-thinking context")
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    try:
        analysis = analyze(args.root, args.final_root, args.study_root)
    except ReportError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    text = render(analysis)
    if args.markdown is not None:
        args.markdown.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
