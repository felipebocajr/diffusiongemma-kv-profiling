"""Reference state machine for request-wide ``INT4_CANVAS256`` metadata."""

from __future__ import annotations

from enum import IntEnum

import numpy as np

from dgkv.constants import QUANT_GROUP_SIZE
from dgkv.int4_runtime.layout import NUM_TEXT_LAYERS


class MetadataError(RuntimeError):
    """Raised when a request attempts an invalid group-state transition."""


class GroupState(IntEnum):
    FREE = 0
    WRITING = 1
    COMMITTED = 2


class DGKVRequestMetadata:
    """Numpy oracle for the GPU metadata owned by DiffusionGemma request states."""

    def __init__(
        self,
        request_slots: int,
        max_groups: int,
        max_model_len: int,
        *,
        num_layers: int = NUM_TEXT_LAYERS,
    ) -> None:
        if min(request_slots, max_groups, max_model_len, num_layers) <= 0:
            raise MetadataError("metadata dimensions must be positive")
        if num_layers > 32:
            raise MetadataError("the layer-write mask supports at most 32 layers")
        self.request_slots = request_slots
        self.max_groups = max_groups
        self.max_model_len = max_model_len
        self.num_layers = num_layers
        self.group_start = np.full((request_slots, max_groups), -1, dtype=np.int32)
        self.group_valid_length = np.zeros((request_slots, max_groups), dtype=np.int32)
        self.group_state = np.full(
            (request_slots, max_groups), GroupState.FREE, dtype=np.uint8
        )
        self.group_count = np.zeros(request_slots, dtype=np.int32)
        self.token_to_group = np.full(
            (request_slots, max_model_len), -1, dtype=np.int32
        )
        self.original_position = np.full(
            (request_slots, max_model_len), -1, dtype=np.int32
        )
        self.request_valid = np.ones(request_slots, dtype=np.bool_)
        self.layer_write_mask = np.zeros((request_slots, max_groups), dtype=np.int32)
        self.pending_group_start = np.full(request_slots, -1, dtype=np.int32)
        self.pending_group_count = np.zeros(request_slots, dtype=np.int32)
        self.pending_valid_tokens = np.zeros(request_slots, dtype=np.int32)

    @property
    def required_layer_mask(self) -> int:
        return (1 << self.num_layers) - 1

    def _check_slot(self, slot: int) -> None:
        if not 0 <= slot < self.request_slots:
            raise MetadataError("request slot is out of range")
        if not bool(self.request_valid[slot]):
            raise MetadataError("request slot was invalidated by an incomplete write")

    def committed_token_count(self, slot: int) -> int:
        self._check_slot(slot)
        count = int(self.group_count[slot])
        if count == 0:
            return 0
        last = count - 1
        return int(self.group_start[slot, last] + self.group_valid_length[slot, last])

    def begin_groups(
        self,
        slot: int,
        *,
        start_offset: int,
        valid_lengths: tuple[int, ...],
        original_positions: np.ndarray | None = None,
    ) -> tuple[int, ...]:
        """Create explicit WRITING groups without advancing committed group_count."""
        self._check_slot(slot)
        if int(self.pending_group_count[slot]) != 0:
            raise MetadataError("request already has groups in WRITING state")
        if not valid_lengths or any(
            length <= 0 or length > QUANT_GROUP_SIZE for length in valid_lengths
        ):
            raise MetadataError("every pending group must contain 1 to 256 valid tokens")
        expected_start = self.committed_token_count(slot)
        if start_offset != expected_start:
            raise MetadataError("new groups must start after the committed prefix")
        valid_tokens = sum(valid_lengths)
        if start_offset + valid_tokens > self.max_model_len:
            raise MetadataError("pending groups exceed max_model_len")
        first_group = int(self.group_count[slot])
        if first_group + len(valid_lengths) > self.max_groups:
            raise MetadataError("pending groups exceed max_groups")
        if original_positions is None:
            positions = np.arange(start_offset, start_offset + valid_tokens, dtype=np.int32)
        else:
            positions = np.asarray(original_positions, dtype=np.int32)
            if positions.shape != (valid_tokens,):
                raise MetadataError("original_positions must contain one value per valid token")
            if positions.size and np.any(positions < 0):
                raise MetadataError("original positions must be non-negative")

        group_ids: list[int] = []
        token_offset = 0
        for relative_group, length in enumerate(valid_lengths):
            group_id = first_group + relative_group
            if self.group_state[slot, group_id] != GroupState.FREE:
                raise MetadataError("a committed or writing group cannot be reused")
            group_start = start_offset + token_offset
            self.group_start[slot, group_id] = group_start
            self.group_valid_length[slot, group_id] = length
            self.group_state[slot, group_id] = GroupState.WRITING
            self.layer_write_mask[slot, group_id] = 0
            group_slice = slice(group_start, group_start + length)
            self.token_to_group[slot, group_slice] = group_id
            self.original_position[slot, group_slice] = positions[
                token_offset : token_offset + length
            ]
            group_ids.append(group_id)
            token_offset += length

        self.pending_group_start[slot] = first_group
        self.pending_group_count[slot] = len(group_ids)
        self.pending_valid_tokens[slot] = valid_tokens
        return tuple(group_ids)

    def record_layer_write(self, slot: int, group_id: int, layer_index: int) -> None:
        self._check_slot(slot)
        if not 0 <= layer_index < self.num_layers:
            raise MetadataError("layer index is out of range")
        if not 0 <= group_id < self.max_groups:
            raise MetadataError("group ID is out of range")
        if self.group_state[slot, group_id] != GroupState.WRITING:
            raise MetadataError("only a WRITING group can receive layer payload")
        bit = 1 << layer_index
        if self.layer_write_mask[slot, group_id] & bit:
            raise MetadataError("a layer cannot rewrite a pending group")
        self.layer_write_mask[slot, group_id] |= bit

    def commit_pending(self, slot: int) -> tuple[int, ...]:
        """Commit only after every layer wrote payload and scales for every group."""
        self._check_slot(slot)
        count = int(self.pending_group_count[slot])
        first = int(self.pending_group_start[slot])
        if count <= 0 or first < 0:
            raise MetadataError("request has no pending groups")
        group_ids = tuple(range(first, first + count))
        for group_id in group_ids:
            if int(self.layer_write_mask[slot, group_id]) != self.required_layer_mask:
                raise MetadataError("group cannot commit before every layer writes")
        for group_id in group_ids:
            self.group_state[slot, group_id] = GroupState.COMMITTED
        self.group_count[slot] += count
        self.pending_group_start[slot] = -1
        self.pending_group_count[slot] = 0
        self.pending_valid_tokens[slot] = 0
        return group_ids

    def abort_slot(self, slot: int) -> None:
        """Invalidate the complete request after any partial multi-layer write."""
        if not 0 <= slot < self.request_slots:
            raise MetadataError("request slot is out of range")
        self.request_valid[slot] = False

    def lookup(self, slot: int, logical_token: int) -> tuple[int, int]:
        """Return the committed group and original position for one logical token."""
        self._check_slot(slot)
        if not 0 <= logical_token < self.max_model_len:
            raise MetadataError("logical token is out of range")
        group_id = int(self.token_to_group[slot, logical_token])
        if group_id < 0 or self.group_state[slot, group_id] != GroupState.COMMITTED:
            raise MetadataError("logical token does not belong to a committed group")
        return group_id, int(self.original_position[slot, logical_token])

    def committed_group_ids(self, slot: int) -> tuple[int, ...]:
        self._check_slot(slot)
        return tuple(range(int(self.group_count[slot])))

    def reset_slot(self, slot: int) -> None:
        if not 0 <= slot < self.request_slots:
            raise MetadataError("request slot is out of range")
        self.group_start[slot].fill(-1)
        self.group_valid_length[slot].fill(0)
        self.group_state[slot].fill(GroupState.FREE)
        self.group_count[slot] = 0
        self.token_to_group[slot].fill(-1)
        self.original_position[slot].fill(-1)
        self.request_valid[slot] = True
        self.layer_write_mask[slot].fill(0)
        self.pending_group_start[slot] = -1
        self.pending_group_count[slot] = 0
        self.pending_valid_tokens[slot] = 0
