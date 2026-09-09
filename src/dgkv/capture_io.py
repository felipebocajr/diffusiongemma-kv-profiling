"""Read and validate raw, non-cumulative slices emitted by the native profiler."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import LAYER_SPECS, SEGMENT_NAMES, ContractError, RawSegment, SegmentMetadata


def raw_array_name(layer_index: int, tensor_kind: str) -> str:
    return f"layer_{layer_index}_{tensor_kind}.npy"


def load_raw_segment(path: Path) -> RawSegment:
    path = Path(path)
    metadata_path = path / "metadata.json"
    if not metadata_path.is_file():
        raise ContractError(f"missing metadata: {metadata_path}")
    metadata = SegmentMetadata.from_mapping(json.loads(metadata_path.read_text(encoding="utf-8")))
    values: dict[tuple[int, str], np.ndarray] = {}
    for layer in LAYER_SPECS:
        for tensor_kind in ("key", "value"):
            array_path = path / raw_array_name(layer.index, tensor_kind)
            if not array_path.is_file():
                raise ContractError(f"missing raw array: {array_path}")
            values[(layer.index, tensor_kind)] = np.load(array_path, allow_pickle=False)
    segment = RawSegment(metadata=metadata, values=values, source_dir=path)
    segment.validate()
    return segment


def load_raw_segments(raw_root: Path) -> list[RawSegment]:
    raw_root = Path(raw_root)
    segments = [load_raw_segment(raw_root / name) for name in SEGMENT_NAMES]
    previous_end = 0
    for expected_order, segment in enumerate(segments):
        metadata = segment.metadata
        if metadata.segment_order != expected_order:
            raise ContractError("raw segments are not in canonical order")
        if metadata.start_token != previous_end:
            raise ContractError(
                f"{metadata.segment} begins at {metadata.start_token}; expected {previous_end}"
            )
        previous_end = metadata.end_token_exclusive
    return segments


def atomic_write_text(path: Path, content: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def atomic_write_npy(path: Path, values: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.", suffix=".npy", dir=path.parent, delete=False
    ) as handle:
        temp_name = handle.name
    try:
        np.save(temp_name, values, allow_pickle=False)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def atomic_write_npz(path: Path, values: Mapping[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.", suffix=".npz", dir=path.parent, delete=False
    ) as handle:
        temp_name = handle.name
    try:
        np.savez_compressed(temp_name, **values)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_sha256sums(root: Path, paths: Iterable[Path]) -> Path:
    root = Path(root)
    rows = []
    for path in sorted({Path(item) for item in paths}):
        rows.append(f"{sha256_file(path)}  {path.relative_to(root)}")
    destination = root / "SHA256SUMS"
    atomic_write_text(destination, "\n".join(rows) + "\n")
    return destination
