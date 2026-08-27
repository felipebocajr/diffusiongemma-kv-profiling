from __future__ import annotations

import pandas as pd

from dgkv.analysis import analyze_raw_captures, write_artifact_manifest
from dgkv.integrity import verify_sha256sums
from tests.helpers import write_raw_tree


def test_analysis_writes_one_csv_per_segment_and_transition_table(tmp_path) -> None:
    output_root = tmp_path / "outputs"
    raw_root = write_raw_tree(output_root / "raw")

    segments, written = analyze_raw_captures(raw_root, output_root)

    assert len(segments) == 5
    assert len(written) == 6
    csv_paths = [path for path in written if path.name.startswith("kv_channel_stats_")]
    assert len(csv_paths) == 5
    for path in csv_paths:
        frame = pd.read_csv(path)
        assert len(frame) == 1536
        assert set(["median_abs", "p99_abs", "p99_9_abs", "max_abs", "channel_index"]).issubset(
            frame.columns
        )
    assert (output_root / "results" / "kv_outlier_transitions.csv").is_file()


def test_artifact_manifest_and_checksums_cover_written_outputs(tmp_path) -> None:
    output_root = tmp_path / "outputs"
    raw_root = write_raw_tree(output_root / "raw")
    _, result_paths = analyze_raw_captures(raw_root, output_root)
    manifest = write_artifact_manifest(output_root, result_paths, extra={"test": True})

    assert manifest.is_file()
    verified = verify_sha256sums(output_root)
    assert manifest in verified
