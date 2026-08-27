from __future__ import annotations

import numpy as np
import pytest

from dgkv.sampling import sampled_token_positions, uniform_token_offsets


def test_uniform_sampling_keeps_all_short_segments() -> None:
    assert uniform_token_offsets(3, limit=256).tolist() == [0, 1, 2]


def test_uniform_sampling_uses_at_most_256_positions_and_keeps_endpoints() -> None:
    offsets = uniform_token_offsets(1_001, limit=256)
    assert offsets.size == 256
    assert offsets[0] == 0
    assert offsets[-1] == 1_000
    assert np.all(np.diff(offsets) > 0)


def test_sampled_positions_preserve_original_absolute_indices() -> None:
    positions = np.arange(1_337, 1_337 + 300, dtype=np.int64)
    offsets, sampled = sampled_token_positions(positions, limit=256)
    assert offsets.size == sampled.size == 256
    assert sampled[0] == 1_337
    assert sampled[-1] == 1_636
    np.testing.assert_array_equal(sampled, positions[offsets])


@pytest.mark.parametrize("token_count, limit", [(0, 1), (1, 0)])
def test_invalid_sampling_inputs_are_rejected(token_count: int, limit: int) -> None:
    with pytest.raises(ValueError):
        uniform_token_offsets(token_count, limit=limit)


def test_nonmonotonic_absolute_positions_are_rejected() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        sampled_token_positions(np.asarray([5, 7, 6], dtype=np.int64))
