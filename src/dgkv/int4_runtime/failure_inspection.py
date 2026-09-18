"""Durable, secret-aware failure summaries for H100 experiment artifacts."""

from __future__ import annotations

import argparse
import json
import re
import signal
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dgkv.capture_io import atomic_write_json, sha256_file

FAILURE_SCHEMA_VERSION = 1
MAX_TAIL_LINES = 80
MAX_TAIL_BYTES = 32 * 1024
MAX_SUMMARY_CHARS = 1000

_SECRET_PATTERNS = (
    re.compile(
        r"(?i)\b(RUNPOD_API_KEY|HF_TOKEN|HUGGING_FACE_HUB_TOKEN|GH_TOKEN|GITHUB_TOKEN|"
        r"JUPYTER_TOKEN|PASSWORD)\s*[:=]\s*([^\s,;]+)"
    ),
    re.compile(r"(?i)\bAuthorization:\s*Bearer\s+[^\s]+"),
)


class FailureInspectionError(RuntimeError):
    """Raised when failure evidence is missing, unsafe, or malformed."""


def _redact_line(line: str) -> str:
    redacted = line
    for pattern in _SECRET_PATTERNS:
        if "Authorization" in pattern.pattern:
            redacted = pattern.sub("Authorization: Bearer [REDACTED]", redacted)
        else:
            redacted = pattern.sub(lambda match: f"{match.group(1)}=[REDACTED]", redacted)
    return redacted


def read_log_tail(path: Path) -> list[str]:
    """Read a bounded UTF-8 tail without loading an unbounded worker log."""
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        return []
    with path.open("rb") as handle:
        handle.seek(0, 2)
        size = handle.tell()
        handle.seek(max(0, size - MAX_TAIL_BYTES))
        raw = handle.read(MAX_TAIL_BYTES)
    text = raw.decode("utf-8", errors="replace")
    if size > MAX_TAIL_BYTES:
        _, separator, text = text.partition("\n")
        if not separator:
            text = ""
    return [_redact_line(line) for line in text.splitlines()[-MAX_TAIL_LINES:]]


def _signal_name(returncode: int | None) -> str | None:
    if returncode is None or returncode >= 0:
        return None
    try:
        return signal.Signals(-returncode).name
    except ValueError:
        return f"SIGNAL_{-returncode}"


def classify_failure(
    log_tail: Sequence[str],
    *,
    returncode: int | None,
    exception_type: str | None = None,
    exception_message: str | None = None,
) -> tuple[str, str]:
    """Classify a failed attempt and retain its most decisive line."""
    joined = "\n".join(log_tail)
    rules = (
        ("gpu_out_of_memory", r"CUDA out of memory|torch\.OutOfMemoryError"),
        ("storage_exhausted", r"No space left on device|Disk quota exceeded"),
        ("runtime_contract", r"DGKVBackendError|no fallback is allowed"),
        ("input_contract", r"InputStageError|offline H100 input validation failed"),
        (
            "provenance_integrity",
            r"checksum mismatch|hash changed|provenance|does not match (?:the )?(?:image|commit|config)",
        ),
        ("dependency_or_import", r"ModuleNotFoundError|ImportError:"),
        ("gpu_kernel", r"cudaErrorInvalidValue|Triton|device-side assert"),
        (
            "result_contract",
            r"result validation failure|produced no result\.json|invalid result envelope",
        ),
        ("worker_launch_or_stream", r"worker launch/stream failure"),
    )
    category = "worker_failure"
    for candidate, pattern in rules:
        if re.search(pattern, joined, flags=re.IGNORECASE):
            category = candidate
            break
    signal_name = _signal_name(returncode)
    if signal_name is not None and category == "worker_failure":
        category = "process_signal"

    decisive = ""
    error_line = re.compile(r"(?:^|\.)(?:[A-Za-z_][\w.]*)?(?:Error|Exception):\s+.+")
    for line in reversed(log_tail):
        stripped = line.strip()
        if stripped and error_line.search(stripped):
            decisive = stripped
            break
    if not decisive:
        decisive = next((line.strip() for line in reversed(log_tail) if line.strip()), "")
    if exception_message:
        decisive = f"{exception_type or 'Exception'}: {exception_message}"
    if signal_name and category == "process_signal":
        decisive = f"worker terminated by {signal_name}"
    if not decisive:
        decisive = f"worker exited with return code {returncode}"
    return category, decisive[:MAX_SUMMARY_CHARS]


def build_failure_report(
    *,
    process_id: str,
    stage: str,
    mode: str | None,
    attempt: int,
    phase: str,
    log_path: Path,
    log_path_relative: str,
    started_at_utc: str,
    finished_at_utc: str,
    returncode: int | None,
    exception: BaseException | None = None,
) -> dict[str, Any]:
    tail = read_log_tail(log_path)
    exception_type = type(exception).__name__ if exception is not None else None
    exception_message = str(exception) if exception is not None else None
    category, summary = classify_failure(
        tail,
        returncode=returncode,
        exception_type=exception_type,
        exception_message=exception_message,
    )
    return {
        "schema_version": FAILURE_SCHEMA_VERSION,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "process_id": process_id,
        "stage": stage,
        "mode": mode,
        "attempt": attempt,
        "phase": phase,
        "started_at_utc": started_at_utc,
        "finished_at_utc": finished_at_utc,
        "returncode": returncode,
        "signal": _signal_name(returncode),
        "exception_type": exception_type,
        "exception_message": _redact_line(exception_message) if exception_message else None,
        "category": category,
        "summary": _redact_line(summary),
        "log_path": log_path_relative,
        "log_tail": tail,
    }


def write_failure_report(path: Path, payload: dict[str, Any]) -> str:
    if path.exists() or path.is_symlink():
        raise FailureInspectionError(f"refusing to overwrite failure evidence: {path}")
    atomic_write_json(path, payload)
    return sha256_file(path)


def _safe_artifact_file(root: Path, relative: str, label: str) -> Path:
    candidate = root / relative
    if candidate.is_symlink():
        raise FailureInspectionError(f"{label} must not be a symlink: {relative}")
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise FailureInspectionError(f"{label} escapes the artifact root: {relative}") from error
    if not resolved.is_file():
        raise FailureInspectionError(f"{label} is missing: {relative}")
    return resolved


def inspect_artifact_failures(artifact_root: Path) -> dict[str, Any]:
    """Return every durable failure plus interrupted legacy process evidence."""
    root = Path(artifact_root).resolve()
    state_path = _safe_artifact_file(root, "state.json", "experiment state")
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise FailureInspectionError("experiment state is invalid JSON") from error
    processes = state.get("processes")
    if not isinstance(processes, Mapping):
        raise FailureInspectionError("experiment state has no process map")

    reports: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    for process_id, raw_record in processes.items():
        if not isinstance(process_id, str) or not isinstance(raw_record, Mapping):
            raise FailureInspectionError("experiment state contains an invalid process record")
        status = str(raw_record.get("status", "unknown"))
        status_counts[status] += 1
        failures = raw_record.get("failures", [])
        if not isinstance(failures, list):
            raise FailureInspectionError(f"{process_id}.failures must be a list")
        for entry in failures:
            if not isinstance(entry, Mapping) or not isinstance(entry.get("path"), str):
                raise FailureInspectionError(f"{process_id} has invalid failure evidence")
            report_path = _safe_artifact_file(root, str(entry["path"]), "failure report")
            if entry.get("sha256") != sha256_file(report_path):
                raise FailureInspectionError(f"failure report hash changed: {entry['path']}")
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                raise FailureInspectionError(
                    f"failure report is invalid JSON: {entry['path']}"
                ) from error
            if (
                not isinstance(report, dict)
                or report.get("schema_version") != FAILURE_SCHEMA_VERSION
                or report.get("process_id") != process_id
            ):
                raise FailureInspectionError(f"failure report identity is invalid: {entry['path']}")
            for field in ("attempt", "phase", "category", "summary"):
                if entry.get(field) != report.get(field):
                    raise FailureInspectionError(
                        f"failure state differs from report {entry['path']}: {field}"
                    )
            reports.append(report)
        if status in {"failed", "running"} and not failures:
            relative_log = f"processes/{process_id}/process.log"
            log_candidate = root / relative_log
            log_path = (
                _safe_artifact_file(root, relative_log, "legacy process log")
                if log_candidate.exists() or log_candidate.is_symlink()
                else log_candidate
            )
            category, summary = classify_failure(
                read_log_tail(log_path),
                returncode=raw_record.get("returncode")
                if isinstance(raw_record.get("returncode"), int)
                else None,
            )
            reports.append(
                {
                    "schema_version": 0,
                    "process_id": process_id,
                    "stage": raw_record.get("stage"),
                    "mode": raw_record.get("mode"),
                    "attempt": raw_record.get("attempts"),
                    "phase": "legacy_or_interrupted",
                    "returncode": raw_record.get("returncode"),
                    "category": "interrupted_or_active" if status == "running" else category,
                    "summary": summary,
                    "log_path": relative_log,
                    "log_tail": read_log_tail(log_path),
                }
            )
    return {
        "schema_version": FAILURE_SCHEMA_VERSION,
        "artifact_root": str(root),
        "status_counts": dict(sorted(status_counts.items())),
        "failure_count": len(reports),
        "failures": reports,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    report = inspect_artifact_failures(Path(args.artifact_root))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
