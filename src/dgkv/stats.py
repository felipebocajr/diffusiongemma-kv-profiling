"""Channel-level statistics over complete, non-cumulative KV slices."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .contracts import LAYER_SPECS, RawSegment


def _outlier_ranks(max_abs: np.ndarray, p999_abs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rank deterministically by peak, then p99.9, then ascending channel ID."""
    channels = np.arange(max_abs.size, dtype=np.int64)
    ordered = np.lexsort((channels, -p999_abs, -max_abs))
    ranks = np.empty(max_abs.size, dtype=np.int64)
    ranks[ordered] = np.arange(1, max_abs.size + 1, dtype=np.int64)
    top_count = int(np.ceil(max_abs.size * 0.05))
    top = ranks <= top_count
    return ranks, top


def channel_stats(segment: RawSegment) -> pd.DataFrame:
    """Compute requested absolute-value statistics from every token in a segment."""
    segment.validate()
    metadata = segment.metadata
    rows: list[dict[str, object]] = []
    for layer in LAYER_SPECS:
        for tensor_kind in ("key", "value"):
            absolute = np.abs(segment.values[(layer.index, tensor_kind)])
            median_abs = np.quantile(absolute, 0.5, axis=0, method="linear")
            p99_abs = np.quantile(absolute, 0.99, axis=0, method="linear")
            p999_abs = np.quantile(absolute, 0.999, axis=0, method="linear")
            max_abs = np.max(absolute, axis=0)
            ranks, top = _outlier_ranks(max_abs, p999_abs)
            for channel in range(layer.channels):
                rows.append(
                    {
                        "segment": metadata.segment,
                        "segment_order": metadata.segment_order,
                        "canvas_ids": ";".join(str(value) for value in metadata.canvas_ids),
                        "layer_index": layer.index,
                        "layer_number": layer.number,
                        "layer_label": layer.graph_label,
                        "attention_type": layer.attention_type,
                        "tensor_kind": tensor_kind,
                        "batch_index": metadata.batch_index,
                        "kv_head_index": metadata.kv_head_index,
                        "channel_index": channel,
                        "token_count": metadata.token_count,
                        "token_position_start": metadata.start_token,
                        "token_position_end_exclusive": metadata.end_token_exclusive,
                        "median_abs": float(median_abs[channel]),
                        "p99_abs": float(p99_abs[channel]),
                        "p99_9_abs": float(p999_abs[channel]),
                        "max_abs": float(max_abs[channel]),
                        "outlier_rank": int(ranks[channel]),
                        "is_top_5pct_outlier": bool(top[channel]),
                    }
                )
    frame = pd.DataFrame(rows)
    expected_rows = 2 * sum(layer.channels for layer in LAYER_SPECS)
    if len(frame) != expected_rows:
        raise AssertionError(f"expected {expected_rows} statistics rows, got {len(frame)}")
    return frame


def outlier_transitions(stat_frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Describe membership changes in the per-segment top-5% channel sets."""
    frames = list(stat_frames)
    if len(frames) < 2:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for before, after in zip(frames, frames[1:], strict=False):
        from_segment = str(before["segment"].iloc[0])
        to_segment = str(after["segment"].iloc[0])
        for layer in LAYER_SPECS:
            for tensor_kind in ("key", "value"):
                before_set = set(
                    before.loc[
                        (before["layer_index"] == layer.index)
                        & (before["tensor_kind"] == tensor_kind)
                        & before["is_top_5pct_outlier"],
                        "channel_index",
                    ].astype(int)
                )
                after_set = set(
                    after.loc[
                        (after["layer_index"] == layer.index)
                        & (after["tensor_kind"] == tensor_kind)
                        & after["is_top_5pct_outlier"],
                        "channel_index",
                    ].astype(int)
                )
                intersection = before_set & after_set
                union = before_set | after_set
                rows.append(
                    {
                        "from_segment": from_segment,
                        "to_segment": to_segment,
                        "layer_index": layer.index,
                        "layer_number": layer.number,
                        "attention_type": layer.attention_type,
                        "tensor_kind": tensor_kind,
                        "top_channel_count": len(before_set),
                        "intersection_count": len(intersection),
                        "entered_count": len(after_set - before_set),
                        "exited_count": len(before_set - after_set),
                        "jaccard": float(len(intersection) / len(union)) if union else 1.0,
                        "entered_channel_indices": ";".join(
                            map(str, sorted(after_set - before_set))
                        ),
                        "exited_channel_indices": ";".join(
                            map(str, sorted(before_set - after_set))
                        ),
                    }
                )
    return pd.DataFrame(rows)
