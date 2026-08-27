"""Token sampling used only by visualizations."""

from __future__ import annotations

import numpy as np


def uniform_token_offsets(token_count: int, limit: int = 256) -> np.ndarray:
    """Return strictly increasing offsets including both endpoints when downsampling."""
    if token_count <= 0:
        raise ValueError("token_count must be positive")
    if limit <= 0:
        raise ValueError("limit must be positive")
    if token_count <= limit:
        return np.arange(token_count, dtype=np.int64)
    offsets = np.rint(np.linspace(0, token_count - 1, num=limit)).astype(np.int64)
    if offsets.size != limit or offsets[0] != 0 or offsets[-1] != token_count - 1:
        raise AssertionError("uniform sampling lost a required endpoint")
    if not np.all(np.diff(offsets) > 0):
        raise AssertionError("uniform sampling produced duplicate token positions")
    return offsets


def sampled_token_positions(
    token_position_ids: np.ndarray, limit: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Return offsets and the corresponding absolute positions without renumbering them."""
    positions = np.asarray(token_position_ids, dtype=np.int64)
    if positions.ndim != 1 or positions.size == 0:
        raise ValueError("token_position_ids must be a non-empty rank-1 array")
    if not np.all(np.diff(positions) > 0):
        raise ValueError("token_position_ids must be strictly increasing")
    offsets = uniform_token_offsets(positions.size, limit=limit)
    return offsets, positions[offsets]
