from __future__ import annotations

import json

import pytest

from dgkv.capture_io import (
    atomic_write_text,
    load_raw_segment,
    load_raw_segments,
    raw_array_name,
    write_sha256sums,
)
from dgkv.contracts import ContractError
from dgkv.integrity import IntegrityError, verify_finalized_artifact, verify_sha256sums
from tests.helpers import write_raw_segment, write_raw_tree


def test_native_array_names_are_stable() -> None:
    assert raw_array_name(14, "key") == "layer_14_key.npy"
    assert raw_array_name(14, "value") == "layer_14_value.npy"
    assert raw_array_name(29, "key") == "layer_29_key.npy"
    assert raw_array_name(29, "value") == "layer_29_value.npy"


def test_load_raw_segment_round_trips_all_four_head_zero_arrays(tmp_path) -> None:
    path = write_raw_segment(tmp_path, "prompt", prompt_tokens=5)
    segment = load_raw_segment(path)

    assert segment.metadata.segment == "prompt"
    assert set(segment.values) == {(14, "key"), (14, "value"), (29, "key"), (29, "value")}
    assert segment.values[(14, "key")].shape == (5, 256)
    assert segment.values[(29, "value")].shape == (5, 512)


def test_load_raw_segments_requires_disjoint_contiguous_new_slices(tmp_path) -> None:
    raw_root = write_raw_tree(tmp_path / "raw")
    canvas_path = raw_root / "canvas_2" / "metadata.json"
    metadata = json.loads(canvas_path.read_text(encoding="utf-8"))
    metadata["start_token"] += 1
    metadata["end_token_exclusive"] += 1
    metadata["cache_valid_after"] += 1
    metadata["token_position_ids"] = list(
        range(metadata["start_token"], metadata["end_token_exclusive"])
    )
    canvas_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ContractError, match="expected"):
        load_raw_segments(raw_root)


def test_missing_segment_or_array_is_rejected(tmp_path) -> None:
    raw_root = write_raw_tree(tmp_path / "raw", names=("prompt",))
    with pytest.raises(ContractError, match="metadata"):
        load_raw_segments(raw_root)


def test_atomic_text_and_sha256_manifest_are_verifiable(tmp_path) -> None:
    output_root = tmp_path / "outputs"
    artifact = output_root / "results" / "table.csv"
    atomic_write_text(artifact, "column\nvalue\n")
    sums = write_sha256sums(output_root, [artifact])

    assert sums.is_file()
    assert verify_sha256sums(output_root) == [artifact]


def test_strict_checksum_verification_rejects_uncovered_h100_artifacts(tmp_path) -> None:
    output_root = tmp_path / "artifact"
    output_root.mkdir()
    artifact = output_root / "result.json"
    atomic_write_text(artifact, "{}\n")
    write_sha256sums(output_root, [artifact])
    atomic_write_text(output_root / "process.log", "closed\n")

    with pytest.raises(IntegrityError, match="cover exactly"):
        verify_sha256sums(output_root, require_complete=True)


@pytest.mark.parametrize("nested_name", (".orchestration.lock", "SHA256SUMS"))
def test_strict_checksum_verification_covers_nested_reserved_names(tmp_path, nested_name) -> None:
    """Only the root manifest and root transient lock are outside coverage."""
    output_root = tmp_path / "artifact"
    output_root.mkdir()
    artifact = output_root / "result.json"
    atomic_write_text(artifact, "{}\n")
    atomic_write_text(output_root / "processes" / "00" / nested_name, "unexpected\n")
    write_sha256sums(output_root, [artifact])

    with pytest.raises(IntegrityError, match="cover exactly"):
        verify_sha256sums(output_root, require_complete=True)


def test_finalized_artifact_rejects_non_mapping_finalization_state(tmp_path) -> None:
    output_root = tmp_path / "artifact"
    output_root.mkdir()
    atomic_write_text(output_root / "state.json", '{"finalization":[]}\n')

    with pytest.raises(IntegrityError, match="not finalized"):
        verify_finalized_artifact(output_root)
