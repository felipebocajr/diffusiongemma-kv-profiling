"""Executable numerical oracle for the two INT4 attention read mechanisms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dgkv.int4_runtime.layout import LayerGeometry, resolve_paged_location
from dgkv.int4_runtime.metadata import DGKVRequestMetadata, GroupState, MetadataError
from dgkv.int4_runtime.telemetry import INT4Telemetry
from dgkv.quantization import pack_int4, unpack_int4


class ReferenceRuntimeError(RuntimeError):
    """Raised when the reference cache or attention inputs violate the contract."""


@dataclass(frozen=True)
class QuantizedKVGroup:
    """One immutable group with K/V payloads and independent F16 scales."""

    payload: np.ndarray
    scales: np.ndarray
    valid_length: int
    num_kv_heads: int
    head_dim: int

    def __post_init__(self) -> None:
        expected_payload = (2, self.valid_length, self.num_kv_heads, self.head_dim // 2)
        expected_scales = (2, self.num_kv_heads, self.head_dim)
        if self.payload.dtype != np.uint8 or self.payload.shape != expected_payload:
            raise ReferenceRuntimeError("packed K/V payload has an invalid shape or dtype")
        if self.scales.dtype != np.float16 or self.scales.shape != expected_scales:
            raise ReferenceRuntimeError("K/V scale bank has an invalid shape or dtype")
        if self.payload.flags.writeable or self.scales.flags.writeable:
            raise ReferenceRuntimeError("quantized group arrays must be immutable")

    def dequantize(self, kind: int, *, dtype: np.dtype = np.float16) -> np.ndarray:
        if kind not in (0, 1):
            raise ReferenceRuntimeError("kind must be 0 for K or 1 for V")
        quantized = unpack_int4(self.payload[kind], channels=self.head_dim).astype(np.float32)
        values = quantized * self.scales[kind].astype(np.float32)[None, :, :]
        return values.astype(dtype)


def _round_away_from_zero(values: np.ndarray) -> np.ndarray:
    return np.copysign(np.floor(np.abs(values) + np.float32(0.5)), values)


def _quantize_one(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source = np.asarray(values, dtype=np.float32)
    scale32 = np.max(np.abs(source), axis=0) / np.float32(7.0)
    scale16 = scale32.astype(np.float16)
    divisor = scale16.astype(np.float32)
    normalized = np.divide(
        source,
        divisor[None, :, :],
        out=np.zeros_like(source),
        where=divisor[None, :, :] != 0,
    )
    quantized = np.clip(_round_away_from_zero(normalized), -7, 7).astype(np.int8)
    return pack_int4(quantized), scale16


def quantize_kv_group(k_pre_rope: np.ndarray, value: np.ndarray) -> QuantizedKVGroup:
    """Quantize one group using FP32 amax and the F16-rounded scale as divisor."""
    k_source = np.asarray(k_pre_rope, dtype=np.float32)
    v_source = np.asarray(value, dtype=np.float32)
    if k_source.shape != v_source.shape or k_source.ndim != 3:
        raise ReferenceRuntimeError("K and V must share [token, KV head, channel] shape")
    valid_length, num_kv_heads, head_dim = k_source.shape
    if valid_length <= 0 or valid_length > 256:
        raise ReferenceRuntimeError("a quantization group must contain 1 to 256 tokens")
    if min(num_kv_heads, head_dim) <= 0 or head_dim % 2:
        raise ReferenceRuntimeError("KV heads must be positive and head_dim must be even")
    if not np.isfinite(k_source).all() or not np.isfinite(v_source).all():
        raise ReferenceRuntimeError("K/V values contain NaN or Inf")
    packed_k, scale_k = _quantize_one(k_source)
    packed_v, scale_v = _quantize_one(v_source)
    payload = np.stack((packed_k, packed_v), axis=0)
    scales = np.stack((scale_k, scale_v), axis=0)
    payload.setflags(write=False)
    scales.setflags(write=False)
    return QuantizedKVGroup(payload, scales, valid_length, num_kv_heads, head_dim)


class DGKVReferenceLayerCache:
    """Paged uint8 payload and per-request F16 scales for one model layer."""

    def __init__(
        self,
        geometry: LayerGeometry,
        *,
        num_blocks: int,
        block_size: int,
        request_slots: int,
        max_groups: int,
        max_model_len: int,
        keep_f16_shadow: bool = False,
    ) -> None:
        geometry.validate()
        if min(num_blocks, block_size, request_slots, max_groups, max_model_len) <= 0:
            raise ReferenceRuntimeError("cache dimensions must be positive")
        self.geometry = geometry
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.request_slots = request_slots
        self.max_groups = max_groups
        self.max_model_len = max_model_len
        self.payload = np.zeros(
            (
                2,
                num_blocks,
                block_size,
                geometry.num_kv_heads,
                geometry.head_dim // 2,
            ),
            dtype=np.uint8,
        )
        self.scales = np.zeros(
            (2, request_slots, max_groups, geometry.num_kv_heads, geometry.head_dim),
            dtype=np.float16,
        )
        self._scale_written = np.zeros((request_slots, max_groups), dtype=np.bool_)
        self.f16_shadow = (
            np.zeros(
                (
                    2,
                    request_slots,
                    max_model_len,
                    geometry.num_kv_heads,
                    geometry.head_dim,
                ),
                dtype=np.float16,
            )
            if keep_f16_shadow
            else None
        )

    def write_group(
        self,
        *,
        slot: int,
        group_id: int,
        k_pre_rope: np.ndarray,
        value: np.ndarray,
        physical_slots: np.ndarray,
        metadata: DGKVRequestMetadata,
    ) -> None:
        """Write one layer while the request-wide group remains WRITING."""
        if not 0 <= slot < self.request_slots or not 0 <= group_id < self.max_groups:
            raise ReferenceRuntimeError("slot or group ID is out of range")
        if metadata.group_state[slot, group_id] != GroupState.WRITING:
            raise ReferenceRuntimeError("payload writes require a WRITING group")
        if self._scale_written[slot, group_id]:
            raise ReferenceRuntimeError("a layer cannot rewrite group scales or payload")
        quantized = quantize_kv_group(k_pre_rope, value)
        expected_length = int(metadata.group_valid_length[slot, group_id])
        if quantized.valid_length != expected_length:
            raise ReferenceRuntimeError("group data does not match metadata valid_length")
        slots = np.asarray(physical_slots, dtype=np.int64)
        if slots.shape != (expected_length,) or len(np.unique(slots)) != expected_length:
            raise ReferenceRuntimeError("physical_slots must uniquely map every valid token")
        if slots.min(initial=0) < 0 or slots.max(initial=0) >= self.num_blocks * self.block_size:
            raise ReferenceRuntimeError("physical slot falls outside the paged allocation")
        for local_token, physical_slot in enumerate(slots.tolist()):
            physical_block, block_offset = divmod(physical_slot, self.block_size)
            self.payload[:, physical_block, block_offset] = quantized.payload[:, local_token]
        self.scales[:, slot, group_id] = quantized.scales
        self._scale_written[slot, group_id] = True
        if self.f16_shadow is not None:
            start = int(metadata.group_start[slot, group_id])
            stop = start + expected_length
            self.f16_shadow[0, slot, start:stop] = np.asarray(k_pre_rope, dtype=np.float16)
            self.f16_shadow[1, slot, start:stop] = np.asarray(value, dtype=np.float16)
        metadata.record_layer_write(slot, group_id, self.geometry.layer_index)

    def _read_group(
        self,
        *,
        slot: int,
        group_id: int,
        block_table: np.ndarray,
        metadata: DGKVRequestMetadata,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        if metadata.group_state[slot, group_id] != GroupState.COMMITTED:
            raise ReferenceRuntimeError("attention may read only committed groups")
        if not self._scale_written[slot, group_id]:
            raise ReferenceRuntimeError("committed metadata has no layer scales")
        start = int(metadata.group_start[slot, group_id])
        length = int(metadata.group_valid_length[slot, group_id])
        packed = np.empty(
            (2, length, self.geometry.num_kv_heads, self.geometry.head_dim // 2),
            dtype=np.uint8,
        )
        original_positions = np.empty(length, dtype=np.int32)
        for local_token in range(length):
            logical_token = start + local_token
            resolved_group, original_position = metadata.lookup(slot, logical_token)
            if resolved_group != group_id:
                raise ReferenceRuntimeError("token_to_group does not match group bounds")
            physical_block, block_offset = resolve_paged_location(
                block_table,
                request_row=0,
                logical_token=logical_token,
                block_size=self.block_size,
            )
            packed[:, local_token] = self.payload[:, physical_block, block_offset]
            original_positions[local_token] = original_position
        scales = self.scales[:, slot, group_id]
        k_quantized = unpack_int4(packed[0], channels=self.geometry.head_dim).astype(np.float32)
        v_quantized = unpack_int4(packed[1], channels=self.geometry.head_dim).astype(np.float32)
        k = (k_quantized * scales[0].astype(np.float32)[None, :, :]).astype(np.float16)
        v = (v_quantized * scales[1].astype(np.float32)[None, :, :]).astype(np.float16)
        return k, v, original_positions, packed.nbytes, scales.nbytes

    def materialize_committed_f16(
        self,
        *,
        slot: int,
        block_table: np.ndarray,
        metadata: DGKVRequestMetadata,
        telemetry: INT4Telemetry,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Dequantize the complete committed prefix to contiguous F16 tensors."""
        groups = metadata.committed_group_ids(slot)
        if not groups:
            raise ReferenceRuntimeError("the request has no committed groups")
        k_parts: list[np.ndarray] = []
        v_parts: list[np.ndarray] = []
        positions: list[np.ndarray] = []
        for group_id in groups:
            k, v, group_positions, _, _ = self._read_group(
                slot=slot,
                group_id=group_id,
                block_table=block_table,
                metadata=metadata,
            )
            k_parts.append(k)
            v_parts.append(v)
            positions.append(group_positions)
        k_all = np.concatenate(k_parts, axis=0)
        v_all = np.concatenate(v_parts, axis=0)
        telemetry.record_whole_cache_materialization(k_all.nbytes + v_all.nbytes)
        if self.f16_shadow is not None:
            committed_tokens = metadata.committed_token_count(slot)
            telemetry.f16_shadow_bytes = int(
                self.f16_shadow[:, slot, :committed_tokens].nbytes
            )
        return k_all, v_all, np.concatenate(positions, axis=0)


def apply_neox_rope(
    values: np.ndarray,
    positions: np.ndarray,
    cos_sin_cache: np.ndarray,
) -> np.ndarray:
    """Apply full-dimension NeoX RoPE using the layer's original token positions."""
    source = np.asarray(values, dtype=np.float32)
    token_positions = np.asarray(positions, dtype=np.int64)
    cache = np.asarray(cos_sin_cache, dtype=np.float32)
    if source.ndim != 3 or token_positions.shape != (source.shape[0],):
        raise ReferenceRuntimeError("RoPE requires [token, head, dim] and one position per token")
    head_dim = source.shape[-1]
    if head_dim % 2 or cache.ndim != 2 or cache.shape[1] != head_dim:
        raise ReferenceRuntimeError("cos_sin_cache must have shape [position, head_dim]")
    if token_positions.size and (
        token_positions.min(initial=0) < 0
        or token_positions.max(initial=0) >= cache.shape[0]
    ):
        raise ReferenceRuntimeError("RoPE position falls outside cos_sin_cache")
    half = head_dim // 2
    selected = cache[token_positions]
    cos = selected[:, :half, None]
    sin = selected[:, half:, None]
    first = source[..., :half].transpose(0, 2, 1)
    second = source[..., half:].transpose(0, 2, 1)
    rotated_first = first * cos - second * sin
    rotated_second = second * cos + first * sin
    return np.concatenate((rotated_first, rotated_second), axis=1).transpose(0, 2, 1)


def _attention(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    *,
    query_positions: np.ndarray,
    key_positions: np.ndarray,
    scale: float,
    logits_soft_cap: float | None,
    sliding_window: int | None,
    causal: bool,
) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(query, dtype=np.float32)
    k = np.asarray(key, dtype=np.float32)
    v = np.asarray(value, dtype=np.float32)
    if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape or q.shape[-1] != k.shape[-1]:
        raise ReferenceRuntimeError("attention tensors have incompatible shapes")
    if q.shape[1] % k.shape[1]:
        raise ReferenceRuntimeError("query heads must be divisible by KV heads")
    q_positions = np.asarray(query_positions, dtype=np.int64)
    k_positions = np.asarray(key_positions, dtype=np.int64)
    if q_positions.shape != (q.shape[0],) or k_positions.shape != (k.shape[0],):
        raise ReferenceRuntimeError("attention requires one original position per token")
    kv_for_query_head = np.arange(q.shape[1]) // (q.shape[1] // k.shape[1])
    expanded_k = k[:, kv_for_query_head]
    expanded_v = v[:, kv_for_query_head]
    logits = np.einsum("qhd,khd->qhk", q, expanded_k, dtype=np.float32) * np.float32(scale)
    if logits_soft_cap is not None and logits_soft_cap > 0:
        soft_cap = np.float32(logits_soft_cap)
        logits = np.tanh(logits / soft_cap) * soft_cap
    allowed = np.ones((q.shape[0], k.shape[0]), dtype=np.bool_)
    if causal:
        allowed &= k_positions[None, :] <= q_positions[:, None]
    if sliding_window is not None:
        allowed &= k_positions[None, :] >= q_positions[:, None] - (sliding_window - 1)
        if not causal:
            allowed &= k_positions[None, :] <= q_positions[:, None] + (sliding_window - 1)
    logits = np.where(allowed[:, None, :], logits, -np.inf)
    row_max = np.max(logits, axis=-1)
    finite = np.isfinite(row_max)
    shifted = np.where(finite[..., None], logits - row_max[..., None], -np.inf)
    exponentials = np.exp(shifted, dtype=np.float32)
    denominator = exponentials.sum(axis=-1, dtype=np.float32)
    probabilities = np.divide(
        exponentials,
        denominator[..., None],
        out=np.zeros_like(exponentials),
        where=denominator[..., None] != 0,
    )
    output = np.einsum("qhk,khd->qhd", probabilities, expanded_v, dtype=np.float32)
    lse = np.where(finite, row_max + np.log(denominator), -np.inf).astype(np.float32)
    return output, lse


def dense_attention(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    *,
    query_positions: np.ndarray,
    key_positions: np.ndarray,
    scale: float = 1.0,
    logits_soft_cap: float | None = None,
    sliding_window: int | None = None,
    causal: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Public dense-attention oracle used to verify split-attention merging."""
    return _attention(
        query,
        key,
        value,
        query_positions=query_positions,
        key_positions=key_positions,
        scale=scale,
        logits_soft_cap=logits_soft_cap,
        sliding_window=sliding_window,
        causal=causal,
    )


def merge_attention_states(
    first_output: np.ndarray,
    first_lse: np.ndarray,
    second_output: np.ndarray,
    second_lse: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge independent attention branches with stable log-sum-exp weights."""
    first = np.asarray(first_output, dtype=np.float32)
    second = np.asarray(second_output, dtype=np.float32)
    lse_a = np.asarray(first_lse, dtype=np.float32)
    lse_b = np.asarray(second_lse, dtype=np.float32)
    if first.shape != second.shape or lse_a.shape != lse_b.shape:
        raise ReferenceRuntimeError("attention branch shapes must match")
    maximum = np.maximum(lse_a, lse_b)
    weight_a = np.where(np.isfinite(lse_a), np.exp(lse_a - maximum), 0.0)
    weight_b = np.where(np.isfinite(lse_b), np.exp(lse_b - maximum), 0.0)
    denominator = weight_a + weight_b
    if np.any(denominator == 0):
        raise ReferenceRuntimeError("both attention branches are empty")
    output = (
        first * weight_a[..., None] + second * weight_b[..., None]
    ) / denominator[..., None]
    lse = maximum + np.log(denominator)
    return output.astype(np.float32), lse.astype(np.float32)


def full_dequant_prefix_attention(
    cache: DGKVReferenceLayerCache,
    *,
    metadata: DGKVRequestMetadata,
    slot: int,
    block_table: np.ndarray,
    query_post_rope: np.ndarray,
    query_positions: np.ndarray,
    cos_sin_cache: np.ndarray,
    telemetry: INT4Telemetry,
    scale: float = 1.0,
    logits_soft_cap: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Materialize every committed K/V token in F16 before attention."""
    k_pre, value, key_positions = cache.materialize_committed_f16(
        slot=slot,
        block_table=block_table,
        metadata=metadata,
        telemetry=telemetry,
    )
    key_post = apply_neox_rope(k_pre, key_positions, cos_sin_cache).astype(np.float16)
    return _attention(
        query_post_rope,
        key_post,
        value,
        query_positions=query_positions,
        key_positions=key_positions,
        scale=scale,
        logits_soft_cap=logits_soft_cap,
        sliding_window=cache.geometry.sliding_window,
        causal=False,
    )


def direct_packed_prefix_attention(
    cache: DGKVReferenceLayerCache,
    *,
    metadata: DGKVRequestMetadata,
    slot: int,
    block_table: np.ndarray,
    query_post_rope: np.ndarray,
    query_positions: np.ndarray,
    cos_sin_cache: np.ndarray,
    telemetry: INT4Telemetry,
    scale: float = 1.0,
    logits_soft_cap: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read one packed group at a time without creating a whole-cache F16 tensor."""
    merged_output: np.ndarray | None = None
    merged_lse: np.ndarray | None = None
    for group_id in metadata.committed_group_ids(slot):
        k_pre, value, key_positions, payload_bytes, scale_bytes = cache._read_group(
            slot=slot,
            group_id=group_id,
            block_table=block_table,
            metadata=metadata,
        )
        telemetry.record_packed_read(payload_bytes, scale_bytes)
        key_post = apply_neox_rope(k_pre, key_positions, cos_sin_cache).astype(np.float16)
        group_output, group_lse = _attention(
            query_post_rope,
            key_post,
            value,
            query_positions=query_positions,
            key_positions=key_positions,
            scale=scale,
            logits_soft_cap=logits_soft_cap,
            sliding_window=cache.geometry.sliding_window,
            causal=False,
        )
        if merged_output is None:
            merged_output, merged_lse = group_output, group_lse
        else:
            if merged_lse is None:
                raise AssertionError("merged_lse must accompany merged_output")
            merged_output, merged_lse = merge_attention_states(
                merged_output,
                merged_lse,
                group_output,
                group_lse,
            )
    if merged_output is None or merged_lse is None:
        raise ReferenceRuntimeError("the request has no committed groups")
    return merged_output, merged_lse


def split_attention_direct(
    cache: DGKVReferenceLayerCache,
    *,
    metadata: DGKVRequestMetadata,
    slot: int,
    block_table: np.ndarray,
    query_post_rope: np.ndarray,
    current_key_post_rope: np.ndarray,
    current_value: np.ndarray,
    current_positions: np.ndarray,
    cos_sin_cache: np.ndarray,
    telemetry: INT4Telemetry,
    current_is_causal: bool,
    scale: float = 1.0,
    logits_soft_cap: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine packed-prefix attention with dense current-token attention."""
    prefix_output, prefix_lse = direct_packed_prefix_attention(
        cache,
        metadata=metadata,
        slot=slot,
        block_table=block_table,
        query_post_rope=query_post_rope,
        query_positions=current_positions,
        cos_sin_cache=cos_sin_cache,
        telemetry=telemetry,
        scale=scale,
        logits_soft_cap=logits_soft_cap,
    )
    current_output, current_lse = _attention(
        query_post_rope,
        current_key_post_rope,
        current_value,
        query_positions=current_positions,
        key_positions=current_positions,
        scale=scale,
        logits_soft_cap=logits_soft_cap,
        sliding_window=cache.geometry.sliding_window,
        causal=current_is_causal,
    )
    return merge_attention_states(
        prefix_output,
        prefix_lse,
        current_output,
        current_lse,
    )


def commit_all_layers(metadata: DGKVRequestMetadata, slot: int, group_ids: tuple[int, ...]) -> None:
    """Test helper that records the layers not represented by one reference cache."""
    for group_id in group_ids:
        existing_mask = int(metadata.layer_write_mask[slot, group_id])
        for layer_index in range(metadata.num_layers):
            if not existing_mask & (1 << layer_index):
                metadata.record_layer_write(slot, group_id, layer_index)
    try:
        metadata.commit_pending(slot)
    except MetadataError as error:
        raise ReferenceRuntimeError("unable to complete reference group commit") from error
