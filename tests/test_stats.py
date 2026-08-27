from __future__ import annotations

import numpy as np

from dgkv.contracts import LAYER_SPECS
from dgkv.stats import channel_stats, outlier_transitions
from tests.helpers import make_raw_segment


def _segment_with_peaks(name: str, peak_channel: int):
    base = make_raw_segment(name)
    values = {key: np.zeros_like(value) for key, value in base.values.items()}
    for offset, channel in enumerate(range(peak_channel, peak_channel + 13)):
        values[(14, "key")][:3, channel] = np.asarray([-3.0, 1.0, 100.0 - offset], dtype=np.float32)
    return make_raw_segment(name, values=values)


def test_channel_stats_are_absolute_and_use_every_token() -> None:
    base = make_raw_segment("prompt", prompt_tokens=257)
    values = {key: np.zeros_like(value) for key, value in base.values.items()}
    values[(14, "key")][-1, 7] = -123.0
    segment = make_raw_segment("prompt", prompt_tokens=257, values=values)

    frame = channel_stats(segment)
    row = frame.loc[
        (frame["layer_index"] == 14)
        & (frame["tensor_kind"] == "key")
        & (frame["channel_index"] == 7)
    ].iloc[0]
    assert row["max_abs"] == 123.0
    # NumPy's linear empirical 99.9th percentile interpolates below a single final-token peak.
    assert row["p99_9_abs"] > 90.0
    assert len(frame) == 2 * sum(layer.channels for layer in LAYER_SPECS)


def test_top_five_percent_counts_and_deterministic_ranks() -> None:
    frame = channel_stats(_segment_with_peaks("prompt", 4))
    sliding = frame[(frame["layer_index"] == 14) & (frame["tensor_kind"] == "key")]
    full = frame[(frame["layer_index"] == 29) & (frame["tensor_kind"] == "key")]

    assert int(sliding["is_top_5pct_outlier"].sum()) == 13
    assert int(full["is_top_5pct_outlier"].sum()) == 26
    assert int(sliding.loc[sliding["channel_index"] == 4, "outlier_rank"].iloc[0]) == 1


def test_outlier_transition_reports_entries_exits_and_jaccard() -> None:
    # Keep distinct peaks outside the deterministic zero-value tie set.
    before = channel_stats(_segment_with_peaks("prompt", 200))
    after = channel_stats(_segment_with_peaks("canvas_1", 220))
    transitions = outlier_transitions([before, after])

    selected = transitions[
        (transitions["layer_index"] == 14) & (transitions["tensor_kind"] == "key")
    ].iloc[0]
    assert selected["from_segment"] == "prompt"
    assert selected["to_segment"] == "canvas_1"
    assert selected["entered_count"] >= 1
    assert selected["exited_count"] >= 1
    assert 0.0 <= selected["jaccard"] <= 1.0
