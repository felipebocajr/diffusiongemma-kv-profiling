"""Orchestration for transforming raw native captures into reproducible tabular artifacts."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd

from .capture_io import (
    atomic_write_json,
    atomic_write_text,
    load_raw_segments,
    sha256_file,
    write_sha256sums,
)
from .contracts import RawSegment
from .stats import channel_stats, outlier_transitions


def _write_frame(path: Path, frame: pd.DataFrame) -> None:
    buffer = StringIO()
    frame.to_csv(buffer, index=False)
    atomic_write_text(path, buffer.getvalue())


def analyze_raw_captures(raw_root: Path, output_root: Path) -> tuple[list[RawSegment], list[Path]]:
    """Generate one channel CSV per segment and an adjacent-transition report."""
    output_root = Path(output_root)
    result_root = output_root / "results"
    result_root.mkdir(parents=True, exist_ok=True)
    segments = load_raw_segments(raw_root)
    frames: list[pd.DataFrame] = []
    paths: list[Path] = []
    for segment in segments:
        frame = channel_stats(segment)
        destination = result_root / f"kv_channel_stats_{segment.metadata.segment}.csv"
        _write_frame(destination, frame)
        paths.append(destination)
        frames.append(frame)
    transition_destination = result_root / "kv_outlier_transitions.csv"
    _write_frame(transition_destination, outlier_transitions(frames))
    paths.append(transition_destination)
    return segments, paths


def write_artifact_manifest(
    output_root: Path, artifact_paths: list[Path], extra: dict[str, object] | None = None
) -> Path:
    """Write an immutable-looking manifest after all output writes have completed."""
    output_root = Path(output_root)
    entries = []
    for path in sorted({Path(item) for item in artifact_paths}):
        entries.append(
            {
                "path": str(path.relative_to(output_root)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    destination = output_root / "results" / "artifact_manifest.json"
    payload: dict[str, object] = {"schema_version": 1, "artifacts": entries}
    if extra:
        payload.update(extra)
    atomic_write_json(destination, payload)
    write_sha256sums(output_root, [*artifact_paths, destination])
    return destination
