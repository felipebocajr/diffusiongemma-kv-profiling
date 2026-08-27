"""Small, deterministic raw-capture fixtures shared by the Python tests."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from dgkv.capture_io import atomic_write_json, atomic_write_npy, raw_array_name
from dgkv.contracts import LAYER_SPECS, SEGMENT_NAMES, RawSegment, SegmentMetadata


def segment_bounds(
    name: str,
    *,
    prompt_tokens: int = 3,
    canvas_tokens: int = 256,
) -> tuple[int, int]:
    """Return the canonical non-cumulative token interval for one segment."""

    order = SEGMENT_NAMES.index(name)
    if order == 0:
        return 0, prompt_tokens
    start = prompt_tokens + (order - 1) * canvas_tokens
    return start, start + canvas_tokens


def metadata_dict(
    name: str,
    *,
    prompt_tokens: int = 3,
    canvas_tokens: int = 256,
    **overrides: object,
) -> dict[str, object]:
    start, end = segment_bounds(
        name,
        prompt_tokens=prompt_tokens,
        canvas_tokens=canvas_tokens,
    )
    order = SEGMENT_NAMES.index(name)
    canvas_ids: list[int] = (
        [] if name == "prompt" else [4 if name == "remaining_canvases" else order]
    )
    data: dict[str, object] = {
        "segment": name,
        "segment_order": order,
        "canvas_ids": canvas_ids,
        "event": "causal_prefill_commit" if name == "prompt" else "causal_canvas_commit",
        "phase": "causal_prefill_append",
        "start_token": start,
        "end_token_exclusive": end,
        "batch_index": 0,
        "kv_head_index": 0,
        "cache_storage_dtype": "F16",
        "cache_valid_after": end,
        "token_position_ids": list(range(start, end)),
    }
    data.update(overrides)
    return data


def _values(token_count: int, channels: int, *, offset: float) -> np.ndarray:
    token_axis = np.arange(token_count, dtype=np.float32)[:, None] * np.float32(0.01)
    channel_axis = np.arange(channels, dtype=np.float32)[None, :] * np.float32(0.001)
    return np.asarray(token_axis + channel_axis + np.float32(offset), dtype=np.float32)


def make_raw_segment(
    name: str = "prompt",
    *,
    prompt_tokens: int = 3,
    canvas_tokens: int = 256,
    values: dict[tuple[int, str], np.ndarray] | None = None,
    **metadata_overrides: object,
) -> RawSegment:
    metadata = SegmentMetadata.from_mapping(
        metadata_dict(
            name,
            prompt_tokens=prompt_tokens,
            canvas_tokens=canvas_tokens,
            **metadata_overrides,
        )
    )
    if values is None:
        values = {
            (layer.index, tensor_kind): _values(
                metadata.token_count,
                layer.channels,
                offset=float(layer.index + (0.5 if tensor_kind == "value" else 0.0)),
            )
            for layer in LAYER_SPECS
            for tensor_kind in ("key", "value")
        }
    segment = RawSegment(metadata=metadata, values=values, source_dir=Path("fixture"))
    segment.validate()
    return segment


def write_raw_segment(
    root: Path,
    name: str,
    *,
    prompt_tokens: int = 3,
    canvas_tokens: int = 256,
    values: dict[tuple[int, str], np.ndarray] | None = None,
    **metadata_overrides: object,
) -> Path:
    """Write a complete, valid native-capture directory without a GPU."""

    raw = make_raw_segment(
        name,
        prompt_tokens=prompt_tokens,
        canvas_tokens=canvas_tokens,
        values=values,
        **metadata_overrides,
    )
    destination = Path(root) / name
    atomic_write_json(
        destination / "metadata.json",
        metadata_dict(
            name,
            prompt_tokens=prompt_tokens,
            canvas_tokens=canvas_tokens,
            **metadata_overrides,
        ),
    )
    for (layer_index, tensor_kind), array in raw.values.items():
        atomic_write_npy(destination / raw_array_name(layer_index, tensor_kind), array)
    return destination


def write_raw_tree(
    root: Path,
    *,
    prompt_tokens: int = 3,
    canvas_tokens: int = 256,
    names: Iterable[str] = SEGMENT_NAMES,
) -> Path:
    root = Path(root)
    for name in names:
        write_raw_segment(
            root,
            name,
            prompt_tokens=prompt_tokens,
            canvas_tokens=canvas_tokens,
        )
    return root


def memory_report(weights_bytes: int = 26_900_000_000) -> dict[str, object]:
    from dgkv.constants import KV_BYTES_PER_TOKEN_F16, MEMORY_CONTEXTS

    return {
        "schema_version": 1,
        "weights_bytes": weights_bytes,
        "weights_source": "llama_model_size",
        "contexts": [
            {
                "label": label,
                "context_tokens": tokens,
                "kv_cache_bytes": tokens * KV_BYTES_PER_TOKEN_F16,
                "kv_cache_source": "ggml_nbytes",
                "kv_cache_dtype": "F16",
            }
            for label, tokens in MEMORY_CONTEXTS.items()
        ],
    }
