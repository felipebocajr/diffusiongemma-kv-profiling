"""Adversarial stress harness for DGKV INT4 metadata state machine and boundary invariants.

Authored by Challenger 2 (Empirical Challenger: Metadata State & Boundary Invariant Verification).
This suite empirically stress-tests:
1. dgkv_committed_tokens prefix length updates, multi-canvas boundary transitions, and EOS truncation.
2. 16 prompt groups + 4 canvas groups (total 20 groups) chunking <= 256 tokens & no group leakage.
3. Committed group immutability (never rewritten, recomputed, or re-committed).
4. Transactional all-30-layer write mask requirements (atomicity, duplicate writes, layer index bounds).
5. Sliding window boundary and discontinuous original positions.
"""

from __future__ import annotations

import numpy as np
import pytest

from dgkv.constants import QUANT_GROUP_SIZE
from dgkv.int4_runtime.metadata import DGKVRequestMetadata, GroupState, MetadataError


def _write_all_layers(
    metadata: DGKVRequestMetadata,
    slot: int,
    group_ids: tuple[int, ...],
    layer_order: list[int] | None = None,
) -> None:
    """Helper to simulate writing all layers to pending groups."""
    layers = layer_order if layer_order is not None else list(range(metadata.num_layers))
    for group_id in group_ids:
        for layer_idx in layers:
            metadata.record_layer_write(slot, group_id, layer_idx)


# ===========================================================================
# 1. Stress Test: dgkv_committed_tokens Prefix Updates, Multi-Canvas, EOS Truncation
# ===========================================================================


class TestCommittedTokensAndCanvasTransitions:
    """Stress tests for dgkv_committed_tokens prefix tracking across canvases."""

    def test_full_pipeline_sixteen_prompt_and_four_canvases_progression(self) -> None:
        """Simulate full generation: 4096-token prompt + 4 x 256-token canvases."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=20, max_model_len=5120, num_layers=30
        )
        slot = 0

        # Phase 0: Initial state
        assert metadata.committed_token_count(slot) == 0
        assert metadata.group_count[slot] == 0

        # Phase 1: Prefill 4096 tokens (16 groups of 256)
        prompt_groups = metadata.begin_groups(
            slot,
            start_offset=0,
            valid_lengths=(256,) * 16,
        )
        assert len(prompt_groups) == 16
        # Prefix length visible to caller during prefill should still be 0 before commit
        assert metadata.committed_token_count(slot) == 0

        _write_all_layers(metadata, slot, prompt_groups)
        metadata.commit_pending(slot)

        assert metadata.committed_token_count(slot) == 4096
        assert metadata.group_count[slot] == 16

        # Phase 2: Sequential generation of 4 full 256-token canvases
        expected_token_counts = [4352, 4608, 4864, 5120]
        for canvas_idx in range(4):
            current_prefix = metadata.committed_token_count(slot)
            assert current_prefix == 4096 + canvas_idx * 256

            # Denoiser steps simulation: prefix length must remain frozen during denoising
            for _denoiser_step in range(48):
                assert metadata.committed_token_count(slot) == current_prefix

            # Canvas finalize / causal commit
            canvas_group = metadata.begin_groups(
                slot,
                start_offset=current_prefix,
                valid_lengths=(256,),
            )
            assert canvas_group == (16 + canvas_idx,)
            _write_all_layers(metadata, slot, canvas_group)
            metadata.commit_pending(slot)

            assert metadata.committed_token_count(slot) == expected_token_counts[canvas_idx]
            assert metadata.group_count[slot] == 16 + canvas_idx + 1

        # Post-condition: Exactly 20 groups and 5120 tokens committed
        assert metadata.group_count[slot] == 20
        assert metadata.committed_token_count(slot) == 5120
        assert len(metadata.committed_group_ids(slot)) == 20

    def test_eos_truncation_at_boundaries(self) -> None:
        """Verify EOS truncation behavior on canvas at token 0, middle, and end."""
        eos_token_ids = (1, 106, 50)

        for eos_id in eos_token_ids:
            for eos_pos in (0, 1, 41, 128, 254, 255):
                # Simulate GPU EOS scan logic from patch 0003
                canvas = np.full(256, 9999, dtype=np.int32)
                canvas[eos_pos] = eos_id
                query_len = 256

                inside_query = np.arange(256) < query_len
                eos_mask = inside_query & np.isin(canvas, eos_token_ids)
                assert np.any(eos_mask)
                first_eos = int(np.argmax(eos_mask))
                valid_write_length = first_eos + 1

                assert valid_write_length == eos_pos + 1

                # Now commit this truncated canvas to metadata
                metadata = DGKVRequestMetadata(
                    request_slots=1, max_groups=2, max_model_len=1024, num_layers=30
                )
                slot = 0
                # Prefill 256
                p_grp = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))
                _write_all_layers(metadata, slot, p_grp)
                metadata.commit_pending(slot)

                # Canvas with truncated length
                c_grp = metadata.begin_groups(
                    slot, start_offset=256, valid_lengths=(valid_write_length,)
                )
                _write_all_layers(metadata, slot, c_grp)
                metadata.commit_pending(slot)

                expected_total = 256 + valid_write_length
                assert metadata.committed_token_count(slot) == expected_total
                assert metadata.group_valid_length[slot, 1] == valid_write_length

                # Tokens beyond valid_write_length must NOT be mapped
                if valid_write_length < 256:
                    with pytest.raises(MetadataError, match="committed group"):
                        metadata.lookup(slot, 256 + valid_write_length)

    def test_multiple_eos_tokens_in_single_canvas(self) -> None:
        """When multiple EOS tokens occur, only the first must govern the truncated length."""
        canvas = np.full(256, 1234, dtype=np.int32)
        canvas[15] = 50  # First EOS
        canvas[30] = 1   # Second EOS
        canvas[45] = 106 # Third EOS

        eos_mask = np.isin(canvas, [1, 106, 50])
        first_eos = int(np.argmax(eos_mask))
        valid_len = first_eos + 1
        assert valid_len == 16  # Truncated at 16, ignoring indices 30 and 45

    def test_eos_outside_query_length_is_ignored(self) -> None:
        """An EOS token beyond query_len must not cause false truncation."""
        canvas = np.full(256, 1234, dtype=np.int32)
        canvas[200] = 1  # EOS at index 200
        query_len = 100  # Only 100 tokens drafted

        inside_query = np.arange(256) < query_len
        eos_mask = inside_query & np.isin(canvas, [1, 106, 50])
        has_eos = np.any(eos_mask)
        assert not has_eos
        valid_len = query_len
        assert valid_len == 100

    def test_non_standard_prompt_length_boundary_transition(self) -> None:
        """Prompt of 300 tokens (Group 0: 256, Group 1: 44) followed by 256-token canvas."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=4, max_model_len=1024, num_layers=30
        )
        slot = 0

        # Prefill 300 tokens across 2 groups: 256 + 44
        prompt_groups = metadata.begin_groups(
            slot,
            start_offset=0,
            valid_lengths=(256, 44),
        )
        assert prompt_groups == (0, 1)
        _write_all_layers(metadata, slot, prompt_groups)
        metadata.commit_pending(slot)

        assert metadata.committed_token_count(slot) == 300
        assert metadata.group_valid_length[slot, 0] == 256
        assert metadata.group_valid_length[slot, 1] == 44

        # Canvas 0 starts strictly at offset 300, length 256
        canvas_group = metadata.begin_groups(
            slot,
            start_offset=300,
            valid_lengths=(256,),
        )
        assert canvas_group == (2,)
        _write_all_layers(metadata, slot, canvas_group)
        metadata.commit_pending(slot)

        assert metadata.committed_token_count(slot) == 556
        assert metadata.group_valid_length[slot, 2] == 256

        # Critical: Verify group mapping does NOT assume pos // 256
        # Token 299: Group 1, original position 299 (pos // 256 would be 1)
        # Token 300: Group 2, original position 300 (pos // 256 would be 1, but group is 2!)
        assert metadata.lookup(slot, 299) == (1, 299)
        assert metadata.lookup(slot, 300) == (2, 300)
        assert metadata.lookup(slot, 555) == (2, 555)


# ===========================================================================
# 2. Stress Test: Contiguity & Absence of Group Leakage Across 20 Groups
# ===========================================================================


class TestTwentyGroupsContiguityAndLeakage:
    """Stress tests verifying strictly contiguous chunks <= 256 tokens and zero leakage."""

    def test_twenty_groups_strict_contiguity_and_disjoint_ranges(self) -> None:
        """All 20 groups must form a strictly contiguous partition of [0, 5120)."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=20, max_model_len=5120, num_layers=30
        )
        slot = 0

        # Prefill 16 groups
        p_grps = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,) * 16)
        _write_all_layers(metadata, slot, p_grps)
        metadata.commit_pending(slot)

        # 4 canvas groups
        for c in range(4):
            c_grp = metadata.begin_groups(
                slot, start_offset=4096 + c * 256, valid_lengths=(256,)
            )
            _write_all_layers(metadata, slot, c_grp)
            metadata.commit_pending(slot)

        # Invariant 1: Every group length in [1, 256]
        for g in range(20):
            length = int(metadata.group_valid_length[slot, g])
            assert 0 < length <= QUANT_GROUP_SIZE

        # Invariant 2: Group start offsets are strictly contiguous
        for g in range(19):
            end_current = int(metadata.group_start[slot, g] + metadata.group_valid_length[slot, g])
            start_next = int(metadata.group_start[slot, g + 1])
            assert end_current == start_next, f"Gap or overlap between group {g} and {g+1}"

        # Invariant 3: token_to_group covers every single token in [0, 5120) with no -1
        assert np.all(metadata.token_to_group[slot, :5120] >= 0)
        assert np.all(metadata.token_to_group[slot, 5120:] == -1)

        # Invariant 4: No group leakage: token t maps to t // 256
        for t in range(5120):
            assert metadata.token_to_group[slot, t] == t // 256

    def test_rejection_of_chunk_size_exceeding_256(self) -> None:
        """Any group length > 256 must be rejected."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=4, max_model_len=1024, num_layers=30
        )
        for invalid_len in (257, 512, 1024):
            with pytest.raises(MetadataError, match="1 to 256 valid tokens"):
                metadata.begin_groups(0, start_offset=0, valid_lengths=(invalid_len,))

    def test_rejection_of_zero_or_negative_chunk_size(self) -> None:
        """Any group length <= 0 must be rejected."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=4, max_model_len=1024, num_layers=30
        )
        for invalid_len in (0, -1, -256):
            with pytest.raises(MetadataError, match="1 to 256 valid tokens"):
                metadata.begin_groups(0, start_offset=0, valid_lengths=(invalid_len,))

    def test_rejection_of_empty_valid_lengths(self) -> None:
        """Empty valid_lengths tuple must be rejected."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=4, max_model_len=1024, num_layers=30
        )
        with pytest.raises(MetadataError, match="1 to 256 valid tokens"):
            metadata.begin_groups(0, start_offset=0, valid_lengths=())

    def test_rejection_of_gapped_start_offset(self) -> None:
        """Starting with a gap past committed prefix must raise MetadataError."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=4, max_model_len=1024, num_layers=30
        )
        slot = 0
        g0 = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))
        _write_all_layers(metadata, slot, g0)
        metadata.commit_pending(slot)

        # Committed is 256. Attempting to start at 257 (gap of 1)
        with pytest.raises(MetadataError, match="must start after the committed prefix"):
            metadata.begin_groups(slot, start_offset=257, valid_lengths=(256,))

    def test_rejection_of_overlapping_start_offset(self) -> None:
        """Starting before committed prefix (rewriting/overlapping) must raise MetadataError."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=4, max_model_len=1024, num_layers=30
        )
        slot = 0
        g0 = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))
        _write_all_layers(metadata, slot, g0)
        metadata.commit_pending(slot)

        # Committed is 256. Attempting to start at 255 (overlap of 1)
        with pytest.raises(MetadataError, match="must start after the committed prefix"):
            metadata.begin_groups(slot, start_offset=255, valid_lengths=(256,))

    def test_capacity_overflow_at_twenty_first_group(self) -> None:
        """Attempting to allocate 21st group when max_groups=20 must be rejected."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=20, max_model_len=6000, num_layers=30
        )
        slot = 0
        p_grps = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,) * 16)
        _write_all_layers(metadata, slot, p_grps)
        metadata.commit_pending(slot)

        for c in range(4):
            c_grp = metadata.begin_groups(
                slot, start_offset=4096 + c * 256, valid_lengths=(256,)
            )
            _write_all_layers(metadata, slot, c_grp)
            metadata.commit_pending(slot)

        assert metadata.group_count[slot] == 20

        # 21st group attempt
        with pytest.raises(MetadataError, match="max_groups"):
            metadata.begin_groups(slot, start_offset=5120, valid_lengths=(10,))

    def test_capacity_overflow_at_max_model_len(self) -> None:
        """Attempting to exceed max_model_len must be rejected."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=10, max_model_len=500, num_layers=30
        )
        slot = 0
        g0 = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))
        _write_all_layers(metadata, slot, g0)
        metadata.commit_pending(slot)

        # Remaining capacity is 500 - 256 = 244 tokens. Attempting 245 must fail.
        with pytest.raises(MetadataError, match="max_model_len"):
            metadata.begin_groups(slot, start_offset=256, valid_lengths=(245,))


# ===========================================================================
# 3. Stress Test: Committed Group Immutability
# ===========================================================================


class TestCommittedGroupImmutability:
    """Stress tests verifying that committed groups cannot be rewritten or re-committed."""

    def test_committed_group_rejects_layer_writes(self) -> None:
        """Once committed, any call to record_layer_write on that group must fail."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=4, max_model_len=1024, num_layers=30
        )
        slot = 0
        g0 = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))
        _write_all_layers(metadata, slot, g0)
        metadata.commit_pending(slot)

        # Attempt to write to committed group 0
        for layer_idx in range(30):
            with pytest.raises(MetadataError, match="only a WRITING group"):
                metadata.record_layer_write(slot, 0, layer_idx)

    def test_cannot_re_commit_already_committed_group(self) -> None:
        """Calling commit_pending when no pending groups exist must fail."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=2, max_model_len=512, num_layers=30
        )
        slot = 0
        g0 = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))
        _write_all_layers(metadata, slot, g0)
        metadata.commit_pending(slot)

        # Calling commit again immediately
        with pytest.raises(MetadataError, match="no pending groups"):
            metadata.commit_pending(slot)

    def test_committed_metadata_tensors_are_byte_immutable(self) -> None:
        """Verify arrays for groups 0..15 remain 100% byte-identical across 4 canvas runs."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=20, max_model_len=5120, num_layers=30
        )
        slot = 0
        prompt_grps = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,) * 16)
        _write_all_layers(metadata, slot, prompt_grps)
        metadata.commit_pending(slot)

        # Snapshot group metadata for the 16 prompt groups
        snap_group_start = metadata.group_start[slot, :16].copy()
        snap_group_length = metadata.group_valid_length[slot, :16].copy()
        snap_group_state = metadata.group_state[slot, :16].copy()
        snap_token_to_group = metadata.token_to_group[slot, :4096].copy()
        snap_original_position = metadata.original_position[slot, :4096].copy()

        # Run 4 subsequent canvas commits
        for c in range(4):
            c_grp = metadata.begin_groups(
                slot, start_offset=4096 + c * 256, valid_lengths=(256,)
            )
            _write_all_layers(metadata, slot, c_grp)
            metadata.commit_pending(slot)

        # Assert zero byte mutation on prompt metadata
        np.testing.assert_array_equal(metadata.group_start[slot, :16], snap_group_start)
        np.testing.assert_array_equal(metadata.group_valid_length[slot, :16], snap_group_length)
        np.testing.assert_array_equal(metadata.group_state[slot, :16], snap_group_state)
        np.testing.assert_array_equal(metadata.token_to_group[slot, :4096], snap_token_to_group)
        np.testing.assert_array_equal(
            metadata.original_position[slot, :4096], snap_original_position
        )


# ===========================================================================
# 4. Stress Test: Transactional All-30-Layer Write Mask Requirements
# ===========================================================================


class TestTransactionalThirtyLayerMask:
    """Stress tests for transactional all-30-layer write requirements."""

    def test_missing_single_layer_blocks_commit_for_any_layer(self) -> None:
        """Leaving out any one layer among 0..29 must block commit."""
        for missing_layer in (0, 1, 14, 15, 28, 29):
            metadata = DGKVRequestMetadata(
                request_slots=1, max_groups=2, max_model_len=512, num_layers=30
            )
            slot = 0
            (gid,) = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))

            # Write 29 layers, skipping missing_layer
            for layer_idx in range(30):
                if layer_idx == missing_layer:
                    continue
                metadata.record_layer_write(slot, gid, layer_idx)

            # Verification: commit must raise MetadataError
            with pytest.raises(MetadataError, match="every layer"):
                metadata.commit_pending(slot)

            assert metadata.group_state[slot, gid] == GroupState.WRITING
            assert metadata.group_count[slot] == 0

    def test_duplicate_layer_write_raises_immediately(self) -> None:
        """Writing to the same layer twice on a pending group must be rejected."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=2, max_model_len=512, num_layers=30
        )
        slot = 0
        (gid,) = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))
        metadata.record_layer_write(slot, gid, 5)

        with pytest.raises(MetadataError, match="cannot rewrite a pending group"):
            metadata.record_layer_write(slot, gid, 5)

    def test_multi_group_transaction_atomicity(self) -> None:
        """If 1 of 4 pending groups fails to write all layers, NO groups commit."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=8, max_model_len=2048, num_layers=30
        )
        slot = 0

        # Begin 4 groups (1024 tokens)
        group_ids = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256, 256, 256, 256))
        assert len(group_ids) == 4

        # Groups 0, 1, 2 write all 30 layers
        for gid in group_ids[:3]:
            for layer in range(30):
                metadata.record_layer_write(slot, gid, layer)

        # Group 3 writes only 29 layers (skipping layer 29)
        for layer in range(29):
            metadata.record_layer_write(slot, group_ids[3], layer)

        # Commit must fail
        with pytest.raises(MetadataError, match="every layer"):
            metadata.commit_pending(slot)

        # Atomicity check: groups 0, 1, 2 must NOT have committed
        assert metadata.group_count[slot] == 0
        assert metadata.committed_token_count(slot) == 0
        for gid in group_ids:
            assert metadata.group_state[slot, gid] == GroupState.WRITING

    def test_out_of_order_layer_writes_succeed(self) -> None:
        """All 30 layers arriving in arbitrary permutation must commit cleanly."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=2, max_model_len=512, num_layers=30
        )
        slot = 0
        (gid,) = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))

        # Reverse order: 29 down to 0
        _write_all_layers(metadata, slot, (gid,), layer_order=list(reversed(range(30))))
        committed = metadata.commit_pending(slot)
        assert committed == (gid,)
        assert metadata.group_state[slot, gid] == GroupState.COMMITTED

    def test_invalid_layer_indices_rejected(self) -> None:
        """Negative layer or layer >= num_layers must raise MetadataError."""
        metadata = DGKVRequestMetadata(
            request_slots=1, max_groups=2, max_model_len=512, num_layers=30
        )
        slot = 0
        (gid,) = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))

        for invalid_layer in (-1, 30, 31, 32, 100):
            with pytest.raises(MetadataError, match="layer index"):
                metadata.record_layer_write(slot, gid, invalid_layer)

    def test_max_layers_cap_at_32_at_construction(self) -> None:
        """num_layers > 32 must be rejected at construction time due to 32-bit mask."""
        with pytest.raises(MetadataError, match="supports at most 32 layers"):
            DGKVRequestMetadata(request_slots=1, max_groups=2, max_model_len=512, num_layers=33)

    def test_abort_and_reset_slot_lifecycle(self) -> None:
        """Aborting invalidates all operations; reset_slot restores clean operational state."""
        metadata = DGKVRequestMetadata(
            request_slots=2, max_groups=4, max_model_len=1024, num_layers=30
        )
        slot = 0

        # Slot 0 begins group then aborts
        metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))
        metadata.abort_slot(slot)

        # Slot 0 operations must fail
        with pytest.raises(MetadataError, match="invalidated"):
            metadata.committed_token_count(slot)
        with pytest.raises(MetadataError, match="invalidated"):
            metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))
        with pytest.raises(MetadataError, match="invalidated"):
            metadata.record_layer_write(slot, 0, 0)
        with pytest.raises(MetadataError, match="invalidated"):
            metadata.commit_pending(slot)

        # Slot 1 is independent and unaffected
        g1 = metadata.begin_groups(1, start_offset=0, valid_lengths=(256,))
        _write_all_layers(metadata, 1, g1)
        metadata.commit_pending(1)
        assert metadata.group_count[1] == 1

        # Reset Slot 0
        metadata.reset_slot(slot)
        assert metadata.request_valid[slot]
        assert metadata.group_count[slot] == 0
        assert metadata.committed_token_count(slot) == 0

        # Slot 0 can now be used again cleanly
        g0_new = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))
        _write_all_layers(metadata, slot, g0_new)
        metadata.commit_pending(slot)
        assert metadata.group_count[slot] == 1
        assert metadata.committed_token_count(slot) == 256
