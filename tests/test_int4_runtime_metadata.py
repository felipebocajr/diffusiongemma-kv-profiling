from __future__ import annotations

import numpy as np
import pytest

from dgkv.int4_runtime.metadata import DGKVRequestMetadata, GroupState, MetadataError


def _write_every_layer(
    metadata: DGKVRequestMetadata, slot: int, group_ids: tuple[int, ...]
) -> None:
    for group_id in group_ids:
        for layer_index in range(metadata.num_layers):
            metadata.record_layer_write(slot, group_id, layer_index)


def test_prompt_and_four_canvases_produce_twenty_explicit_groups() -> None:
    metadata = DGKVRequestMetadata(1, 20, 5120)
    prompt_groups = metadata.begin_groups(
        0,
        start_offset=0,
        valid_lengths=(256,) * 16,
    )
    _write_every_layer(metadata, 0, prompt_groups)
    metadata.commit_pending(0)

    for canvas in range(4):
        group_ids = metadata.begin_groups(
            0,
            start_offset=4096 + canvas * 256,
            valid_lengths=(256,),
        )
        _write_every_layer(metadata, 0, group_ids)
        metadata.commit_pending(0)

    assert metadata.group_count[0] == 20
    assert metadata.committed_token_count(0) == 5120
    assert metadata.lookup(0, 4096) == (16, 4096)
    assert metadata.lookup(0, 5119) == (19, 5119)
    assert np.all(metadata.group_state[0] == GroupState.COMMITTED)


def test_partial_group_uses_only_valid_original_positions() -> None:
    metadata = DGKVRequestMetadata(1, 2, 300, num_layers=1)
    group_ids = metadata.begin_groups(
        0,
        start_offset=0,
        valid_lengths=(3,),
        original_positions=np.array([100, 101, 102], dtype=np.int32),
    )
    metadata.record_layer_write(0, group_ids[0], 0)
    metadata.commit_pending(0)

    assert metadata.lookup(0, 2) == (0, 102)
    with pytest.raises(MetadataError, match="committed group"):
        metadata.lookup(0, 3)


def test_group_cannot_commit_until_all_layers_write() -> None:
    metadata = DGKVRequestMetadata(1, 1, 256, num_layers=2)
    (group_id,) = metadata.begin_groups(0, start_offset=0, valid_lengths=(256,))
    metadata.record_layer_write(0, group_id, 0)

    with pytest.raises(MetadataError, match="every layer"):
        metadata.commit_pending(0)
    assert metadata.group_count[0] == 0
    assert metadata.group_state[0, group_id] == GroupState.WRITING


def test_committed_group_is_immutable() -> None:
    metadata = DGKVRequestMetadata(1, 2, 512, num_layers=1)
    (group_id,) = metadata.begin_groups(0, start_offset=0, valid_lengths=(256,))
    metadata.record_layer_write(0, group_id, 0)
    metadata.commit_pending(0)

    with pytest.raises(MetadataError, match="only a WRITING"):
        metadata.record_layer_write(0, group_id, 0)
    with pytest.raises(MetadataError, match="committed prefix"):
        metadata.begin_groups(0, start_offset=0, valid_lengths=(256,))


def test_incomplete_write_invalidates_request_until_slot_reset() -> None:
    metadata = DGKVRequestMetadata(1, 1, 256, num_layers=2)
    metadata.begin_groups(0, start_offset=0, valid_lengths=(128,))
    metadata.record_layer_write(0, 0, 0)
    metadata.abort_slot(0)

    with pytest.raises(MetadataError, match="invalidated"):
        metadata.lookup(0, 0)
    metadata.reset_slot(0)
    assert metadata.request_valid[0]
    assert metadata.group_count[0] == 0
    assert np.all(metadata.token_to_group[0] == -1)
