"""Triton kernels for the packed ``INT4_CANVAS256`` cache.

The writer consumes normalized pre-RoPE K and normalized V, calculates one
F16-rounded scale per group/head/channel, and stores two signed values per
byte.  The direct reader applies RoPE to K after dequantization and maintains
an FP32 online-softmax state without constructing a whole-cache F16 tensor.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

GROUP_SIZE = tl.constexpr(256)
FREE = tl.constexpr(0)
WRITING = tl.constexpr(1)
COMMITTED = tl.constexpr(2)
ALL_LAYER_BITS = tl.constexpr((1 << 30) - 1)
COUNTER_COMMITTED_GROUP_REWRITES = tl.constexpr(8)
COUNTER_INVALID_NIBBLE_CODES = tl.constexpr(9)
COUNTER_DENOISER_PERSISTENT_WRITES = tl.constexpr(7)


@triton.jit
def _reserve_groups_kernel(
    request_slots_ptr,
    causal_ptr,
    group_count_ptr,
    committed_tokens_ptr,
    pending_valid_tokens_ptr,
    pending_start_ptr,
    pending_count_ptr,
    request_valid_ptr,
    max_groups: tl.constexpr,
    max_model_len: tl.constexpr,
):
    slot = tl.load(request_slots_ptr)
    causal = tl.load(causal_ptr).to(tl.int1)
    valid = tl.load(request_valid_ptr + slot).to(tl.int1)
    base = tl.load(group_count_ptr + slot)
    committed_tokens = tl.load(committed_tokens_ptr + slot)
    valid_tokens = tl.load(pending_valid_tokens_ptr + slot)
    group_count = (valid_tokens + GROUP_SIZE - 1) // GROUP_SIZE
    fits = (
        (group_count > 0)
        & (base >= 0)
        & (base + group_count <= max_groups)
        & (committed_tokens >= 0)
        & (committed_tokens <= max_model_len)
        & (valid_tokens <= max_model_len - committed_tokens)
    )
    tl.store(pending_start_ptr + slot, base, mask=causal & valid & fits)
    tl.store(pending_count_ptr + slot, group_count, mask=causal & valid & fits)
    tl.store(pending_start_ptr + slot, -1, mask=causal & valid & ~fits)
    tl.store(pending_count_ptr + slot, 0, mask=causal & valid & ~fits)
    tl.store(request_valid_ptr + slot, 0, mask=causal & valid & ~fits)


@triton.jit
def _write_group_headers_kernel(
    request_slots_ptr,
    causal_ptr,
    committed_tokens_ptr,
    pending_valid_tokens_ptr,
    pending_start_ptr,
    group_start_ptr,
    group_length_ptr,
    group_state_ptr,
    layer_mask_ptr,
    request_valid_ptr,
    max_groups: tl.constexpr,
    group_size: tl.constexpr,
    runtime_counters_ptr,
):
    local_group = tl.program_id(0)
    slot = tl.load(request_slots_ptr)
    causal = tl.load(causal_ptr).to(tl.int1)
    valid = tl.load(request_valid_ptr + slot).to(tl.int1)
    logical_start = tl.load(committed_tokens_ptr + slot)
    valid_tokens = tl.load(pending_valid_tokens_ptr + slot)
    base = tl.load(pending_start_ptr + slot)
    group_id = base + local_group
    group_offset = local_group * group_size
    length = tl.minimum(group_size, valid_tokens - group_offset)
    in_range = causal & valid & (length > 0) & (group_id >= 0) & (group_id < max_groups)
    offset = slot * max_groups + group_id
    existing_state = tl.load(group_state_ptr + offset, mask=in_range, other=FREE)
    committed_rewrite = in_range & (existing_state == COMMITTED)
    if committed_rewrite:
        tl.atomic_add(runtime_counters_ptr + COUNTER_COMMITTED_GROUP_REWRITES, 1)
        tl.store(request_valid_ptr + slot, 0)
    writable = in_range & (existing_state == FREE)
    invalid_state = in_range & ~writable
    if invalid_state:
        tl.store(request_valid_ptr + slot, 0)
    tl.store(group_start_ptr + offset, logical_start + group_offset, mask=writable)
    tl.store(group_length_ptr + offset, length, mask=writable)
    tl.store(group_state_ptr + offset, WRITING, mask=writable)
    tl.store(layer_mask_ptr + offset, 0, mask=writable)


@triton.jit
def _write_token_metadata_kernel(
    request_slots_ptr,
    causal_ptr,
    committed_tokens_ptr,
    positions_ptr,
    pending_valid_tokens_ptr,
    pending_start_ptr,
    token_to_group_ptr,
    original_position_ptr,
    request_valid_ptr,
    max_model_len: tl.constexpr,
    block_tokens: tl.constexpr,
    group_size: tl.constexpr,
):
    block = tl.program_id(0)
    local = block * block_tokens + tl.arange(0, block_tokens)
    slot = tl.load(request_slots_ptr)
    causal = tl.load(causal_ptr).to(tl.int1)
    valid = tl.load(request_valid_ptr + slot).to(tl.int1)
    logical_start = tl.load(committed_tokens_ptr + slot)
    valid_tokens = tl.load(pending_valid_tokens_ptr + slot)
    base = tl.load(pending_start_ptr + slot)
    logical = logical_start + local
    mask = causal & valid & (local < valid_tokens) & (logical < max_model_len)
    group_id = base + local // group_size
    tl.store(token_to_group_ptr + slot * max_model_len + logical, group_id, mask=mask)
    position = tl.load(positions_ptr + local, mask=mask, other=-1)
    tl.store(
        original_position_ptr + slot * max_model_len + logical,
        position,
        mask=mask,
    )
    overflow = causal & valid & (local < valid_tokens) & (logical >= max_model_len)
    if tl.max(overflow.to(tl.int32), axis=0) > 0:
        tl.store(request_valid_ptr + slot, 0)


def begin_causal_groups(layer: object, metadata: object, num_tokens: int) -> None:
    """Create explicit WRITING groups once, immediately before layer zero."""
    if num_tokens <= 0:
        return
    valid_tokens = int(num_tokens)
    num_groups = triton.cdiv(valid_tokens, GROUP_SIZE)
    _reserve_groups_kernel[(1,)](
        layer.dgkv_request_slots,
        metadata.causal,
        layer.dgkv_group_count,
        layer.dgkv_committed_tokens,
        layer.dgkv_pending_valid_tokens,
        layer.dgkv_pending_group_start,
        layer.dgkv_pending_group_count,
        layer.dgkv_request_valid,
        max_groups=layer.dgkv_group_start.shape[1],
        max_model_len=layer.dgkv_token_to_group.shape[1],
        num_warps=1,
    )
    _write_group_headers_kernel[(num_groups,)](
        layer.dgkv_request_slots,
        metadata.causal,
        layer.dgkv_committed_tokens,
        layer.dgkv_pending_valid_tokens,
        layer.dgkv_pending_group_start,
        layer.dgkv_group_start,
        layer.dgkv_group_valid_length,
        layer.dgkv_group_state,
        layer.dgkv_layer_write_mask,
        layer.dgkv_request_valid,
        max_groups=layer.dgkv_group_start.shape[1],
        group_size=GROUP_SIZE,
        runtime_counters_ptr=layer.dgkv_runtime_counters,
        num_warps=1,
    )
    _write_token_metadata_kernel[(triton.cdiv(valid_tokens, 256),)](
        layer.dgkv_request_slots,
        metadata.causal,
        layer.dgkv_committed_tokens,
        metadata.positions,
        layer.dgkv_pending_valid_tokens,
        layer.dgkv_pending_group_start,
        layer.dgkv_token_to_group,
        layer.dgkv_original_position,
        layer.dgkv_request_valid,
        max_model_len=layer.dgkv_token_to_group.shape[1],
        block_tokens=256,
        group_size=GROUP_SIZE,
        num_warps=4,
    )


@triton.jit
def _quantize_store_kernel(
    key_ptr,
    value_ptr,
    slot_mapping_ptr,
    request_slots_ptr,
    causal_ptr,
    pending_valid_tokens_ptr,
    pending_start_ptr,
    pending_count_ptr,
    group_start_ptr,
    group_state_ptr,
    scale_ptr,
    payload_ptr,
    shadow_ptr,
    request_valid_ptr,
    runtime_counters_ptr,
    stride_x_t: tl.constexpr,
    stride_x_h: tl.constexpr,
    stride_x_d: tl.constexpr,
    stride_p_kind: tl.constexpr,
    stride_p_block: tl.constexpr,
    stride_p_token: tl.constexpr,
    stride_p_head: tl.constexpr,
    stride_p_pair: tl.constexpr,
    stride_s_kind: tl.constexpr,
    stride_s_slot: tl.constexpr,
    stride_s_group: tl.constexpr,
    stride_s_head: tl.constexpr,
    stride_s_dim: tl.constexpr,
    stride_sh_kind: tl.constexpr,
    stride_sh_slot: tl.constexpr,
    stride_sh_token: tl.constexpr,
    stride_sh_head: tl.constexpr,
    stride_sh_dim: tl.constexpr,
    num_tokens: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    num_blocks: tl.constexpr,
    block_size: tl.constexpr,
    max_groups: tl.constexpr,
    max_model_len: tl.constexpr,
    block_pairs: tl.constexpr,
    keep_shadow: tl.constexpr,
):
    kind_and_head = tl.program_id(0)
    kind = kind_and_head // num_kv_heads
    kv_head = kind_and_head % num_kv_heads
    local_group = tl.program_id(1)
    pair_block = tl.program_id(2)
    pair = pair_block * block_pairs + tl.arange(0, block_pairs)
    channel0 = pair * 2
    channel1 = channel0 + 1
    token = tl.arange(0, GROUP_SIZE)
    slot = tl.load(request_slots_ptr)
    causal = tl.load(causal_ptr).to(tl.int1)
    valid = tl.load(request_valid_ptr + slot).to(tl.int1)
    valid_tokens = tl.load(pending_valid_tokens_ptr + slot)
    group_begin = local_group * GROUP_SIZE
    group_length = tl.minimum(GROUP_SIZE, valid_tokens - group_begin)
    group_id = tl.load(pending_start_ptr + slot) + local_group
    pending_count = tl.load(pending_count_ptr + slot)
    state_offset = slot * max_groups + group_id
    state = tl.load(
        group_state_ptr + state_offset,
        mask=(group_id >= 0) & (group_id < max_groups),
        other=FREE,
    )
    committed_rewrite = causal & valid & (group_length > 0) & (state == COMMITTED)
    if committed_rewrite:
        tl.atomic_add(runtime_counters_ptr + COUNTER_COMMITTED_GROUP_REWRITES, 1)
        tl.store(request_valid_ptr + slot, 0)
    # The writer is launched for every forward, including transient denoising
    # forwards.  Its stores are causally masked below.  A non-causal forward
    # with a live pending group would therefore indicate an impossible state
    # that could otherwise make a persistent write reachable: record and
    # invalidate it before any payload store is enabled.
    noncausal_pending = (causal == 0) & valid & (pending_count > 0)
    launch_leader = (kind_and_head == 0) & (local_group == 0) & (pair_block == 0)
    if noncausal_pending & launch_leader:
        tl.atomic_add(runtime_counters_ptr + COUNTER_DENOISER_PERSISTENT_WRITES, 1)
        tl.store(request_valid_ptr + slot, 0)
    pair_mask = channel1 < head_dim
    token_mask = token < group_length
    source_token = group_begin + token[:, None]
    token_in_bounds = (source_token < num_tokens) & token_mask[:, None]
    matrix_mask = causal & valid & (state == WRITING) & token_in_bounds & pair_mask[None, :]
    offset0 = (
        source_token * stride_x_t
        + kv_head * stride_x_h
        + channel0[None, :] * stride_x_d
    )
    offset1 = (
        source_token * stride_x_t
        + kv_head * stride_x_h
        + channel1[None, :] * stride_x_d
    )
    k0 = tl.load(key_ptr + offset0, mask=matrix_mask, other=0.0).to(tl.float32)
    k1 = tl.load(key_ptr + offset1, mask=matrix_mask, other=0.0).to(tl.float32)
    v0 = tl.load(value_ptr + offset0, mask=matrix_mask, other=0.0).to(tl.float32)
    v1 = tl.load(value_ptr + offset1, mask=matrix_mask, other=0.0).to(tl.float32)
    x0 = tl.where(kind == 0, k0, v0)
    x1 = tl.where(kind == 0, k1, v1)
    invalid_values = matrix_mask & (
        (x0 != x0)
        | (x1 != x1)
        | (tl.abs(x0) > 65504.0)
        | (tl.abs(x1) > 65504.0)
    )
    invalid_pairs = tl.max(invalid_values.to(tl.int32), axis=0)
    if tl.max(invalid_pairs, axis=0) > 0:
        tl.store(request_valid_ptr + slot, 0)

    scale0_f16 = (tl.max(tl.abs(x0), axis=0) / 7.0).to(tl.float16)
    scale1_f16 = (tl.max(tl.abs(x1), axis=0) / 7.0).to(tl.float16)
    scale0_f64 = scale0_f16.to(tl.float64)
    scale1_f64 = scale1_f16.to(tl.float64)
    normalized0 = tl.where(
        scale0_f64[None, :] > 0,
        (x0.to(tl.float64) / scale0_f64[None, :]).to(tl.float32),
        0.0,
    )
    normalized1 = tl.where(
        scale1_f64[None, :] > 0,
        (x1.to(tl.float64) / scale1_f64[None, :]).to(tl.float32),
        0.0,
    )
    magnitude0 = tl.floor(tl.abs(normalized0) + 0.5)
    magnitude1 = tl.floor(tl.abs(normalized1) + 0.5)
    quant0 = tl.where(normalized0 < 0, -magnitude0, magnitude0)
    quant1 = tl.where(normalized1 < 0, -magnitude1, magnitude1)
    quant0 = tl.minimum(tl.maximum(quant0, -7.0), 7.0).to(tl.int32)
    quant1 = tl.minimum(tl.maximum(quant1, -7.0), 7.0).to(tl.int32)
    packed = (quant0 & 15) | ((quant1 & 15) << 4)

    scale_base = (
        kind * stride_s_kind
        + slot * stride_s_slot
        + group_id * stride_s_group
        + kv_head * stride_s_head
    )
    scale_mask = causal & valid & (state == WRITING) & pair_mask
    tl.store(scale_ptr + scale_base + channel0 * stride_s_dim, scale0_f16, mask=scale_mask)
    tl.store(scale_ptr + scale_base + channel1 * stride_s_dim, scale1_f16, mask=scale_mask)

    physical_slot = tl.load(
        slot_mapping_ptr + group_begin + token,
        mask=token_mask & (group_begin + token < num_tokens),
        other=-1,
    )
    physical_slot_valid = (physical_slot >= 0) & (
        physical_slot < num_blocks * block_size
    )
    invalid_slot = causal & valid & token_mask & ~physical_slot_valid
    if tl.max(invalid_slot.to(tl.int32), axis=0) > 0:
        tl.store(request_valid_ptr + slot, 0)
    safe_physical_slot = tl.minimum(
        tl.maximum(physical_slot, 0), num_blocks * block_size - 1
    )
    physical_block = safe_physical_slot // block_size
    block_offset = safe_physical_slot % block_size
    payload_offset = (
        kind * stride_p_kind
        + physical_block[:, None] * stride_p_block
        + block_offset[:, None] * stride_p_token
        + kv_head * stride_p_head
        + pair[None, :] * stride_p_pair
    )
    payload_mask = matrix_mask & physical_slot_valid[:, None]
    tl.store(payload_ptr + payload_offset, packed.to(tl.uint8), mask=payload_mask)

    if keep_shadow:
        logical_group_start = tl.load(
            group_start_ptr + state_offset,
            mask=(group_id >= 0) & (group_id < max_groups),
            other=0,
        )
        logical_token = logical_group_start + token[:, None]
        shadow_offset0 = (
            kind * stride_sh_kind
            + slot * stride_sh_slot
            + logical_token * stride_sh_token
            + kv_head * stride_sh_head
            + channel0[None, :] * stride_sh_dim
        )
        shadow_offset1 = (
            kind * stride_sh_kind
            + slot * stride_sh_slot
            + logical_token * stride_sh_token
            + kv_head * stride_sh_head
            + channel1[None, :] * stride_sh_dim
        )
        tl.store(shadow_ptr + shadow_offset0, x0.to(tl.float16), mask=matrix_mask)
        tl.store(shadow_ptr + shadow_offset1, x1.to(tl.float16), mask=matrix_mask)

    invalid_state = causal & valid & (group_length > 0) & (state != WRITING)
    if invalid_state:
        tl.store(request_valid_ptr + slot, 0)


@triton.jit
def _record_layer_write_kernel(
    request_slots_ptr,
    causal_ptr,
    pending_valid_tokens_ptr,
    pending_start_ptr,
    pending_count_ptr,
    group_state_ptr,
    layer_mask_ptr,
    request_valid_ptr,
    runtime_counters_ptr,
    layer_index: tl.constexpr,
    num_groups: tl.constexpr,
    max_groups: tl.constexpr,
):
    local_group = tl.program_id(0)
    slot = tl.load(request_slots_ptr)
    causal = tl.load(causal_ptr).to(tl.int1)
    valid = tl.load(request_valid_ptr + slot).to(tl.int1)
    valid_tokens = tl.load(pending_valid_tokens_ptr + slot)
    pending_count = tl.load(pending_count_ptr + slot)
    group_id = tl.load(pending_start_ptr + slot) + local_group
    offset = slot * max_groups + group_id
    state = tl.load(
        group_state_ptr + offset,
        mask=(group_id >= 0) & (group_id < max_groups),
        other=FREE,
    )
    active = (
        causal
        & valid
        & (local_group < num_groups)
        & (local_group < pending_count)
        & (valid_tokens - local_group * GROUP_SIZE > 0)
    )
    old = tl.atomic_or(layer_mask_ptr + offset, 1 << layer_index, mask=active & (state == WRITING))
    duplicate = active & (state == WRITING) & ((old & (1 << layer_index)) != 0)
    bad_state = active & (state != WRITING)
    committed_rewrite = active & (state == COMMITTED)
    if committed_rewrite:
        tl.atomic_add(runtime_counters_ptr + COUNTER_COMMITTED_GROUP_REWRITES, 1)
    if duplicate | bad_state:
        tl.store(request_valid_ptr + slot, 0)


@triton.jit
def _commit_groups_kernel(
    request_slots_ptr,
    causal_ptr,
    pending_start_ptr,
    pending_count_ptr,
    pending_valid_tokens_ptr,
    committed_tokens_ptr,
    group_count_ptr,
    group_state_ptr,
    layer_mask_ptr,
    request_valid_ptr,
    max_groups: tl.constexpr,
    max_model_len: tl.constexpr,
    num_groups: tl.constexpr,
):
    slot = tl.load(request_slots_ptr)
    causal = tl.load(causal_ptr).to(tl.int1)
    base = tl.load(pending_start_ptr + slot)
    pending_count = tl.load(pending_count_ptr + slot)
    valid_tokens = tl.load(pending_valid_tokens_ptr + slot)
    old_committed = tl.load(committed_tokens_ptr + slot)
    valid = tl.load(request_valid_ptr + slot).to(tl.int1)
    within_model_len = (
        (old_committed >= 0)
        & (old_committed <= max_model_len)
        & (valid_tokens >= 0)
        & (valid_tokens <= max_model_len - old_committed)
    )
    all_complete = valid & within_model_len
    for local_group in range(0, num_groups):
        group_id = base + local_group
        offset = slot * max_groups + group_id
        in_range = (group_id >= 0) & (group_id < max_groups)
        state = tl.load(group_state_ptr + offset, mask=in_range, other=FREE)
        mask = tl.load(layer_mask_ptr + offset, mask=in_range, other=0)
        active_group = local_group < pending_count
        complete = ~active_group | ((state == WRITING) & (mask == ALL_LAYER_BITS))
        all_complete &= complete
    # Decide every group first.  Committing while this scan is still in
    # progress could make an early group persistent before a later group is
    # found incomplete, which violates the all-or-nothing causal append
    # contract on a failed request.
    for local_group in range(0, num_groups):
        group_id = base + local_group
        offset = slot * max_groups + group_id
        in_range = (group_id >= 0) & (group_id < max_groups)
        active_group = local_group < pending_count
        tl.store(
            group_state_ptr + offset,
            COMMITTED,
            mask=causal & all_complete & active_group & in_range,
        )
    tl.store(
        committed_tokens_ptr + slot,
        old_committed + valid_tokens,
        mask=causal & all_complete,
    )
    tl.store(group_count_ptr + slot, base + pending_count, mask=causal & all_complete)
    tl.store(request_valid_ptr + slot, 0, mask=causal & ~all_complete)
    tl.store(pending_start_ptr + slot, -1, mask=causal)
    tl.store(pending_count_ptr + slot, 0, mask=causal)


def quantize_store_groups(
    layer: object,
    metadata: object,
    key: torch.Tensor,
    value: torch.Tensor,
    payload: torch.Tensor,
    *,
    keep_shadow: bool,
) -> None:
    """Quantize all causal groups for one layer and finalize the layer bit."""
    valid_upper_bound = key.shape[0]
    if valid_upper_bound <= 0:
        return
    num_groups = triton.cdiv(valid_upper_bound, GROUP_SIZE)
    head_dim = key.shape[-1]
    grid = (2 * key.shape[1], num_groups, triton.cdiv(head_dim // 2, 32))
    shadow = layer.dgkv_f16_shadow if keep_shadow else layer.dgkv_scale_bank
    _quantize_store_kernel[grid](
        key,
        value,
        metadata.slot_mapping,
        layer.dgkv_request_slots,
        metadata.causal,
        layer.dgkv_pending_valid_tokens,
        layer.dgkv_pending_group_start,
        layer.dgkv_pending_group_count,
        layer.dgkv_group_start,
        layer.dgkv_group_state,
        layer.dgkv_scale_bank,
        payload,
        shadow,
        layer.dgkv_request_valid,
        layer.dgkv_runtime_counters,
        stride_x_t=key.stride(0),
        stride_x_h=key.stride(1),
        stride_x_d=key.stride(2),
        stride_p_kind=payload.stride(0),
        stride_p_block=payload.stride(1),
        stride_p_token=payload.stride(2),
        stride_p_head=payload.stride(3),
        stride_p_pair=payload.stride(4),
        stride_s_kind=layer.dgkv_scale_bank.stride(0),
        stride_s_slot=layer.dgkv_scale_bank.stride(1),
        stride_s_group=layer.dgkv_scale_bank.stride(2),
        stride_s_head=layer.dgkv_scale_bank.stride(3),
        stride_s_dim=layer.dgkv_scale_bank.stride(4),
        stride_sh_kind=shadow.stride(0),
        stride_sh_slot=shadow.stride(1),
        stride_sh_token=shadow.stride(2),
        stride_sh_head=shadow.stride(3),
        stride_sh_dim=shadow.stride(4),
        num_tokens=key.shape[0],
        num_kv_heads=key.shape[1],
        head_dim=head_dim,
        num_blocks=payload.shape[1],
        block_size=payload.shape[2],
        max_groups=layer.dgkv_group_start.shape[1],
        max_model_len=layer.dgkv_token_to_group.shape[1],
        block_pairs=32,
        keep_shadow=keep_shadow,
        num_warps=8,
    )
    _record_layer_write_kernel[(num_groups,)](
        layer.dgkv_request_slots,
        metadata.causal,
        layer.dgkv_pending_valid_tokens,
        layer.dgkv_pending_group_start,
        layer.dgkv_pending_group_count,
        layer.dgkv_group_state,
        layer.dgkv_layer_write_mask,
        layer.dgkv_request_valid,
        layer.dgkv_runtime_counters,
        layer_index=layer.dgkv_layer_index,
        num_groups=num_groups,
        max_groups=layer.dgkv_group_start.shape[1],
        num_warps=1,
    )
    if layer.dgkv_layer_index == 29:
        _commit_groups_kernel[(1,)](
            layer.dgkv_request_slots,
            metadata.causal,
            layer.dgkv_pending_group_start,
            layer.dgkv_pending_group_count,
            layer.dgkv_pending_valid_tokens,
            layer.dgkv_committed_tokens,
            layer.dgkv_group_count,
            layer.dgkv_group_state,
            layer.dgkv_layer_write_mask,
            layer.dgkv_request_valid,
            max_groups=layer.dgkv_group_start.shape[1],
            max_model_len=layer.dgkv_token_to_group.shape[1],
            num_groups=num_groups,
            num_warps=1,
        )


@triton.jit
def _rope_current_kernel(
    source_ptr,
    positions_ptr,
    cos_sin_ptr,
    output_ptr,
    stride_t: tl.constexpr,
    stride_h: tl.constexpr,
    stride_d: tl.constexpr,
    stride_cs_p: tl.constexpr,
    stride_cs_d: tl.constexpr,
    num_tokens: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_dim: tl.constexpr,
    max_position: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    channel = tl.arange(0, block_dim)
    half = head_dim // 2
    valid = channel < head_dim
    pair = tl.where(channel < half, channel + half, channel - half)
    base = token * stride_t + head * stride_h
    value = tl.load(source_ptr + base + channel * stride_d, mask=valid, other=0.0)
    paired = tl.load(source_ptr + base + pair * stride_d, mask=valid, other=0.0)
    position = tl.load(positions_ptr + token)
    position_valid = (position >= 0) & (position < max_position)
    rotary_channel = tl.where(channel < half, channel, channel - half)
    cos = tl.load(
        cos_sin_ptr + position * stride_cs_p + rotary_channel * stride_cs_d,
        mask=valid & position_valid,
        other=0.0,
    )
    sin = tl.load(
        cos_sin_ptr + position * stride_cs_p + (half + rotary_channel) * stride_cs_d,
        mask=valid & position_valid,
        other=0.0,
    )
    rotated = tl.where(channel < half, value * cos - paired * sin, value * cos + paired * sin)
    tl.store(output_ptr + base + channel * stride_d, rotated, mask=valid)


def apply_current_rope(
    source: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    output: torch.Tensor,
) -> None:
    if source.shape[0] <= 0:
        return
    block_dim = triton.next_power_of_2(source.shape[-1])
    _rope_current_kernel[(source.shape[0], source.shape[1])](
        source,
        positions,
        cos_sin_cache,
        output,
        stride_t=source.stride(0),
        stride_h=source.stride(1),
        stride_d=source.stride(2),
        stride_cs_p=cos_sin_cache.stride(0),
        stride_cs_d=cos_sin_cache.stride(1),
        num_tokens=source.shape[0],
        num_heads=source.shape[1],
        head_dim=source.shape[2],
        block_dim=block_dim,
        max_position=cos_sin_cache.shape[0],
        num_warps=8,
    )


@triton.jit
def _load_signed_nibble(
    payload_ptr,
    physical_block,
    block_offset,
    kv_head,
    channel,
    active,
    stride_p_kind: tl.constexpr,
    stride_p_block: tl.constexpr,
    stride_p_token: tl.constexpr,
    stride_p_head: tl.constexpr,
    stride_p_pair: tl.constexpr,
    kind: tl.constexpr,
):
    byte = tl.load(
        payload_ptr
        + kind * stride_p_kind
        + physical_block * stride_p_block
        + block_offset * stride_p_token
        + kv_head * stride_p_head
        + (channel // 2) * stride_p_pair,
        mask=active,
        other=0,
    ).to(tl.int32)
    nibble = tl.where((channel & 1) == 0, byte & 15, (byte >> 4) & 15)
    return tl.where(nibble >= 8, nibble - 16, nibble)


@triton.jit
def _direct_prefix_attention_kernel(
    query_ptr,
    query_positions_ptr,
    seq_lens_ptr,
    query_start_ptr,
    committed_tokens_ptr,
    block_table_ptr,
    request_slots_ptr,
    token_to_group_ptr,
    original_position_ptr,
    group_state_ptr,
    scale_ptr,
    payload_ptr,
    cos_sin_ptr,
    request_valid_ptr,
    runtime_counters_ptr,
    output_ptr,
    lse_ptr,
    stride_q_t: tl.constexpr,
    stride_q_h: tl.constexpr,
    stride_q_d: tl.constexpr,
    stride_bt_row: tl.constexpr,
    stride_bt_block: tl.constexpr,
    stride_p_kind: tl.constexpr,
    stride_p_block: tl.constexpr,
    stride_p_token: tl.constexpr,
    stride_p_head: tl.constexpr,
    stride_p_pair: tl.constexpr,
    stride_s_kind: tl.constexpr,
    stride_s_slot: tl.constexpr,
    stride_s_group: tl.constexpr,
    stride_s_head: tl.constexpr,
    stride_s_dim: tl.constexpr,
    stride_cs_p: tl.constexpr,
    stride_cs_d: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_o_h: tl.constexpr,
    stride_o_d: tl.constexpr,
    stride_lse_h: tl.constexpr,
    stride_lse_t: tl.constexpr,
    max_groups: tl.constexpr,
    max_model_len: tl.constexpr,
    num_blocks: tl.constexpr,
    max_position: tl.constexpr,
    block_size: tl.constexpr,
    num_query_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    sliding_window: tl.constexpr,
    softmax_scale: tl.constexpr,
    logits_soft_cap: tl.constexpr,
    block_n: tl.constexpr,
    block_d: tl.constexpr,
):
    query_token = tl.program_id(0)
    query_head = tl.program_id(1)
    channel = tl.arange(0, block_d)
    channel_mask = channel < head_dim
    query = tl.load(
        query_ptr
        + query_token * stride_q_t
        + query_head * stride_q_h
        + channel * stride_q_d,
        mask=channel_mask,
        other=0.0,
    ).to(tl.float32)
    query_position = tl.load(query_positions_ptr + query_token)
    slot = tl.load(request_slots_ptr)
    prefix_len = tl.load(committed_tokens_ptr + slot)
    prefix_in_bounds = (prefix_len >= 0) & (prefix_len <= max_model_len)
    if not prefix_in_bounds:
        tl.store(request_valid_ptr + slot, 0)
    prefix_len = tl.minimum(tl.maximum(prefix_len, 0), max_model_len)
    kv_head = query_head // (num_query_heads // num_kv_heads)
    half = head_dim // 2
    paired_channel = tl.where(channel < half, channel + half, channel - half)
    rotary_channel = tl.where(channel < half, channel, channel - half)
    running_max = -float("inf")
    running_sum = 0.0
    accumulator = tl.zeros((block_d,), dtype=tl.float32)

    # ``prefix_len`` is a device value.  Triton's dynamic ``while`` avoids the
    # old statically-unrolled max-model-length scan: a zero prefix takes no
    # loop iterations or packed-payload loads, while short prefixes visit only
    # their committed tiles.  Do not replace this with a Python ``range`` or a
    # max-model-length ``tl.range``; either would make the timed DIRECT path
    # pay for absent prefix tokens.
    start = 0
    while start < prefix_len:
        logical = start + tl.arange(0, block_n)
        token_mask = logical < prefix_len
        group_id = tl.load(
            token_to_group_ptr + slot * max_model_len + logical,
            mask=token_mask,
            other=-1,
        )
        group_in_range = (group_id >= 0) & (group_id < max_groups)
        safe_group = tl.minimum(tl.maximum(group_id, 0), max_groups - 1)
        state = tl.load(
            group_state_ptr + slot * max_groups + safe_group,
            mask=token_mask & group_in_range,
            other=FREE,
        )
        key_position = tl.load(
            original_position_ptr + slot * max_model_len + logical,
            mask=token_mask,
            other=-1,
        )
        position_in_range = (key_position >= 0) & (key_position < max_position)
        metadata_valid = group_in_range & (state == COMMITTED) & position_in_range
        metadata_invalid = token_mask & ~metadata_valid
        if tl.max(metadata_invalid.to(tl.int32), axis=0) > 0:
            tl.store(request_valid_ptr + slot, 0)
        active_token = token_mask & metadata_valid
        if sliding_window > 0:
            active_token &= key_position >= query_position - (sliding_window - 1)
        logical_block = logical // block_size
        physical_block_raw = tl.load(
            block_table_ptr + slot * stride_bt_row + logical_block * stride_bt_block,
            mask=active_token,
            other=0,
        )
        block_in_range = (physical_block_raw >= 0) & (physical_block_raw < num_blocks)
        invalid_block = active_token & ~block_in_range
        if tl.max(invalid_block.to(tl.int32), axis=0) > 0:
            tl.store(request_valid_ptr + slot, 0)
        active_token &= block_in_range
        physical_block = tl.minimum(tl.maximum(physical_block_raw, 0), num_blocks - 1)
        block_offset = logical % block_size
        matrix_active = active_token[:, None] & channel_mask[None, :]
        signed_k = _load_signed_nibble(
            payload_ptr,
            physical_block[:, None],
            block_offset[:, None],
            kv_head,
            channel[None, :],
            matrix_active,
            stride_p_kind,
            stride_p_block,
            stride_p_token,
            stride_p_head,
            stride_p_pair,
            kind=0,
        )
        signed_pair = _load_signed_nibble(
            payload_ptr,
            physical_block[:, None],
            block_offset[:, None],
            kv_head,
            paired_channel[None, :],
            matrix_active,
            stride_p_kind,
            stride_p_block,
            stride_p_token,
            stride_p_head,
            stride_p_pair,
            kind=0,
        )
        scale_base = (
            slot * stride_s_slot
            + safe_group[:, None] * stride_s_group
            + kv_head * stride_s_head
        )
        scale_k = tl.load(
            scale_ptr + scale_base + channel[None, :] * stride_s_dim,
            mask=matrix_active,
            other=0.0,
        ).to(tl.float32)
        scale_pair = tl.load(
            scale_ptr + scale_base + paired_channel[None, :] * stride_s_dim,
            mask=matrix_active,
            other=0.0,
        ).to(tl.float32)
        key_value = (signed_k.to(tl.float32) * scale_k).to(tl.float16).to(tl.float32)
        key_pair = (signed_pair.to(tl.float32) * scale_pair).to(tl.float16).to(tl.float32)
        cos = tl.load(
            cos_sin_ptr
            + key_position[:, None] * stride_cs_p
            + rotary_channel[None, :] * stride_cs_d,
            mask=matrix_active,
            other=0.0,
        ).to(tl.float32)
        sin = tl.load(
            cos_sin_ptr
            + key_position[:, None] * stride_cs_p
            + (half + rotary_channel[None, :]) * stride_cs_d,
            mask=matrix_active,
            other=0.0,
        ).to(tl.float32)
        key_rotated = tl.where(
            channel[None, :] < half,
            key_value * cos - key_pair * sin,
            key_value * cos + key_pair * sin,
        )
        signed_v = _load_signed_nibble(
            payload_ptr,
            physical_block[:, None],
            block_offset[:, None],
            kv_head,
            channel[None, :],
            matrix_active,
            stride_p_kind,
            stride_p_block,
            stride_p_token,
            stride_p_head,
            stride_p_pair,
            kind=1,
        )
        scale_v = tl.load(
            scale_ptr
            + stride_s_kind
            + scale_base
            + channel[None, :] * stride_s_dim,
            mask=matrix_active,
            other=0.0,
        ).to(tl.float32)
        values = (signed_v.to(tl.float32) * scale_v).to(tl.float16).to(tl.float32)
        invalid = active_token & (tl.max((signed_k == -8).to(tl.int32), axis=1) > 0)
        invalid |= active_token & (tl.max((signed_v == -8).to(tl.int32), axis=1) > 0)
        if tl.max(invalid.to(tl.int32), axis=0) > 0:
            tl.atomic_add(runtime_counters_ptr + COUNTER_INVALID_NIBBLE_CODES, 1)
            tl.store(request_valid_ptr + slot, 0)
        scores = tl.sum(query[None, :] * key_rotated, axis=1) * softmax_scale
        if logits_soft_cap > 0:
            x = scores / logits_soft_cap
            scores = logits_soft_cap * (2.0 * tl.sigmoid(2.0 * x) - 1.0)
        scores = tl.where(active_token, scores, -float("inf"))
        tile_has_tokens = tl.max(active_token.to(tl.int32), axis=0) > 0
        tile_max = tl.max(scores, axis=0)
        next_max = tl.where(tile_has_tokens, tl.maximum(running_max, tile_max), running_max)
        old_weight = tl.where(running_sum > 0, tl.exp(running_max - next_max), 0.0)
        probabilities = tl.where(active_token, tl.exp(scores - next_max), 0.0)
        next_sum = running_sum * old_weight + tl.sum(probabilities, axis=0)
        accumulator = accumulator * old_weight + tl.sum(
            probabilities[:, None] * values,
            axis=0,
        )
        running_max = next_max
        running_sum = next_sum
        start += block_n

    output_value = tl.where(running_sum > 0, accumulator / running_sum, 0.0)
    request_valid = tl.load(request_valid_ptr + slot).to(tl.int1)
    output_value = tl.where(request_valid, output_value, float("nan"))
    tl.store(
        output_ptr
        + query_token * stride_o_t
        + query_head * stride_o_h
        + channel * stride_o_d,
        output_value,
        mask=channel_mask,
    )
    lse = tl.where(running_sum > 0, running_max + tl.log(running_sum), -float("inf"))
    tl.store(lse_ptr + query_head * stride_lse_h + query_token * stride_lse_t, lse)


def direct_prefix_attention(
    layer: object,
    metadata: object,
    query: torch.Tensor,
    payload: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
    *,
    scale: float,
    sliding_window: int | None,
    logits_soft_cap: float,
    prefix_len_cpu: int | None = None,
) -> None:
    """Run packed-prefix attention without allocating a whole-cache F16 tensor."""
    if query.shape[0] <= 0:
        return
    max_model_len = int(layer.dgkv_token_to_group.shape[1])
    if prefix_len_cpu is not None and not 0 <= int(prefix_len_cpu) <= max_model_len:
        raise ValueError(
            f"DIRECT scheduler prefix length {prefix_len_cpu} exceeds max_model_len {max_model_len}"
        )
    block_d = triton.next_power_of_2(query.shape[-1])
    _direct_prefix_attention_kernel[(query.shape[0], query.shape[1])](
        query,
        metadata.positions,
        metadata.seq_lens,
        metadata.query_start_loc,
        layer.dgkv_committed_tokens,
        metadata.block_table,
        layer.dgkv_request_slots,
        layer.dgkv_token_to_group,
        layer.dgkv_original_position,
        layer.dgkv_group_state,
        layer.dgkv_scale_bank,
        payload,
        layer.dgkv_rope_cos_sin_cache,
        layer.dgkv_request_valid,
        layer.dgkv_runtime_counters,
        output,
        lse,
        stride_q_t=query.stride(0),
        stride_q_h=query.stride(1),
        stride_q_d=query.stride(2),
        stride_bt_row=metadata.block_table.stride(0),
        stride_bt_block=metadata.block_table.stride(1),
        stride_p_kind=payload.stride(0),
        stride_p_block=payload.stride(1),
        stride_p_token=payload.stride(2),
        stride_p_head=payload.stride(3),
        stride_p_pair=payload.stride(4),
        stride_s_kind=layer.dgkv_scale_bank.stride(0),
        stride_s_slot=layer.dgkv_scale_bank.stride(1),
        stride_s_group=layer.dgkv_scale_bank.stride(2),
        stride_s_head=layer.dgkv_scale_bank.stride(3),
        stride_s_dim=layer.dgkv_scale_bank.stride(4),
        stride_cs_p=layer.dgkv_rope_cos_sin_cache.stride(0),
        stride_cs_d=layer.dgkv_rope_cos_sin_cache.stride(1),
        stride_o_t=output.stride(0),
        stride_o_h=output.stride(1),
        stride_o_d=output.stride(2),
        stride_lse_h=lse.stride(0),
        stride_lse_t=lse.stride(1),
        max_groups=layer.dgkv_group_start.shape[1],
        max_model_len=max_model_len,
        num_blocks=payload.shape[1],
        max_position=layer.dgkv_rope_cos_sin_cache.shape[0],
        block_size=payload.shape[2],
        num_query_heads=query.shape[1],
        num_kv_heads=layer.dgkv_scale_bank.shape[3],
        head_dim=query.shape[2],
        sliding_window=sliding_window or 0,
        softmax_scale=scale,
        logits_soft_cap=logits_soft_cap,
        block_n=16,
        block_d=block_d,
        num_warps=8,
    )


@triton.jit
def _materialize_prefix_kernel(
    block_table_ptr,
    request_slots_ptr,
    token_to_group_ptr,
    original_position_ptr,
    group_state_ptr,
    scale_ptr,
    payload_ptr,
    cos_sin_ptr,
    request_valid_ptr,
    runtime_counters_ptr,
    key_output_ptr,
    value_output_ptr,
    stride_bt_row: tl.constexpr,
    stride_bt_block: tl.constexpr,
    stride_p_kind: tl.constexpr,
    stride_p_block: tl.constexpr,
    stride_p_token: tl.constexpr,
    stride_p_head: tl.constexpr,
    stride_p_pair: tl.constexpr,
    stride_s_kind: tl.constexpr,
    stride_s_slot: tl.constexpr,
    stride_s_group: tl.constexpr,
    stride_s_head: tl.constexpr,
    stride_s_dim: tl.constexpr,
    stride_cs_p: tl.constexpr,
    stride_cs_d: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_o_h: tl.constexpr,
    stride_o_d: tl.constexpr,
    prefix_len: tl.constexpr,
    max_groups: tl.constexpr,
    max_model_len: tl.constexpr,
    num_blocks: tl.constexpr,
    max_position: tl.constexpr,
    block_size: tl.constexpr,
    head_dim: tl.constexpr,
    block_tokens: tl.constexpr,
    block_dim: tl.constexpr,
):
    token_block = tl.program_id(0)
    kv_head = tl.program_id(1)
    token = token_block * block_tokens + tl.arange(0, block_tokens)
    channel = tl.arange(0, block_dim)
    slot = tl.load(request_slots_ptr)
    token_mask = token < prefix_len
    channel_mask = channel < head_dim
    group_id = tl.load(
        token_to_group_ptr + slot * max_model_len + token,
        mask=token_mask,
        other=-1,
    )
    group_in_range = (group_id >= 0) & (group_id < max_groups)
    safe_group = tl.minimum(tl.maximum(group_id, 0), max_groups - 1)
    state = tl.load(
        group_state_ptr + slot * max_groups + safe_group,
        mask=token_mask & group_in_range,
        other=FREE,
    )
    position = tl.load(
        original_position_ptr + slot * max_model_len + token,
        mask=token_mask,
        other=-1,
    )
    position_in_range = (position >= 0) & (position < max_position)
    metadata_valid = group_in_range & (state == COMMITTED) & position_in_range
    metadata_invalid = token_mask & ~metadata_valid
    if tl.max(metadata_invalid.to(tl.int32), axis=0) > 0:
        tl.store(request_valid_ptr + slot, 0)
    active_token = token_mask & metadata_valid
    physical_block_raw = tl.load(
        block_table_ptr + slot * stride_bt_row + (token // block_size) * stride_bt_block,
        mask=active_token,
        other=0,
    )
    block_in_range = (physical_block_raw >= 0) & (physical_block_raw < num_blocks)
    invalid_block = active_token & ~block_in_range
    if tl.max(invalid_block.to(tl.int32), axis=0) > 0:
        tl.store(request_valid_ptr + slot, 0)
    active_token &= block_in_range
    physical_block = tl.minimum(tl.maximum(physical_block_raw, 0), num_blocks - 1)
    matrix_mask = active_token[:, None] & channel_mask[None, :]
    block_offset = token % block_size
    signed_k = _load_signed_nibble(
        payload_ptr,
        physical_block[:, None],
        block_offset[:, None],
        kv_head,
        channel[None, :],
        matrix_mask,
        stride_p_kind,
        stride_p_block,
        stride_p_token,
        stride_p_head,
        stride_p_pair,
        kind=0,
    )
    signed_v = _load_signed_nibble(
        payload_ptr,
        physical_block[:, None],
        block_offset[:, None],
        kv_head,
        channel[None, :],
        matrix_mask,
        stride_p_kind,
        stride_p_block,
        stride_p_token,
        stride_p_head,
        stride_p_pair,
        kind=1,
    )
    scale_base = (
        slot * stride_s_slot
        + safe_group[:, None] * stride_s_group
        + kv_head * stride_s_head
        + channel[None, :] * stride_s_dim
    )
    scale_k = tl.load(scale_ptr + scale_base, mask=matrix_mask, other=0.0).to(tl.float32)
    scale_v = tl.load(
        scale_ptr + stride_s_kind + scale_base,
        mask=matrix_mask,
        other=0.0,
    ).to(tl.float32)
    k = (signed_k.to(tl.float32) * scale_k).to(tl.float16).to(tl.float32)
    v = (signed_v.to(tl.float32) * scale_v).to(tl.float16).to(tl.float32)
    half = head_dim // 2
    paired_channel = tl.where(channel < half, channel + half, channel - half)
    signed_pair = _load_signed_nibble(
        payload_ptr,
        physical_block[:, None],
        block_offset[:, None],
        kv_head,
        paired_channel[None, :],
        matrix_mask,
        stride_p_kind,
        stride_p_block,
        stride_p_token,
        stride_p_head,
        stride_p_pair,
        kind=0,
    )
    pair_scale = tl.load(
        scale_ptr
        + slot * stride_s_slot
        + safe_group[:, None] * stride_s_group
        + kv_head * stride_s_head
        + paired_channel[None, :] * stride_s_dim,
        mask=matrix_mask,
        other=0.0,
    ).to(tl.float32)
    paired = (signed_pair.to(tl.float32) * pair_scale).to(tl.float16).to(tl.float32)
    rotary_channel = tl.where(channel < half, channel, channel - half)
    cos = tl.load(
        cos_sin_ptr
        + position[:, None] * stride_cs_p
        + rotary_channel[None, :] * stride_cs_d,
        mask=matrix_mask,
        other=0.0,
    )
    sin = tl.load(
        cos_sin_ptr
        + position[:, None] * stride_cs_p
        + (half + rotary_channel[None, :]) * stride_cs_d,
        mask=matrix_mask,
        other=0.0,
    )
    k_rotated = tl.where(channel[None, :] < half, k * cos - paired * sin, k * cos + paired * sin)
    output_offset = token[:, None] * stride_o_t + kv_head * stride_o_h + channel[None, :] * stride_o_d
    tl.store(key_output_ptr + output_offset, k_rotated, mask=matrix_mask)
    tl.store(value_output_ptr + output_offset, v, mask=matrix_mask)
    invalid = active_token & (tl.max((signed_k == -8).to(tl.int32), axis=1) > 0)
    invalid |= active_token & (tl.max((signed_v == -8).to(tl.int32), axis=1) > 0)
    if tl.max(invalid.to(tl.int32), axis=0) > 0:
        tl.atomic_add(runtime_counters_ptr + COUNTER_INVALID_NIBBLE_CODES, 1)
        tl.store(request_valid_ptr + slot, 0)


def materialize_prefix_f16(
    layer: object,
    metadata: object,
    payload: torch.Tensor,
    key_output: torch.Tensor,
    value_output: torch.Tensor,
    *,
    prefix_len: int,
) -> None:
    """Dequantize the complete committed prefix and apply K RoPE."""
    if prefix_len <= 0:
        return
    max_model_len = layer.dgkv_token_to_group.shape[1]
    if prefix_len > max_model_len:
        raise ValueError(
            f"prefix_len {prefix_len} exceeds max_model_len {max_model_len}"
        )
    head_dim = key_output.shape[-1]
    block_dim = triton.next_power_of_2(head_dim)
    _materialize_prefix_kernel[(triton.cdiv(prefix_len, 8), key_output.shape[1])](
        metadata.block_table,
        layer.dgkv_request_slots,
        layer.dgkv_token_to_group,
        layer.dgkv_original_position,
        layer.dgkv_group_state,
        layer.dgkv_scale_bank,
        payload,
        layer.dgkv_rope_cos_sin_cache,
        layer.dgkv_request_valid,
        layer.dgkv_runtime_counters,
        key_output,
        value_output,
        stride_bt_row=metadata.block_table.stride(0),
        stride_bt_block=metadata.block_table.stride(1),
        stride_p_kind=payload.stride(0),
        stride_p_block=payload.stride(1),
        stride_p_token=payload.stride(2),
        stride_p_head=payload.stride(3),
        stride_p_pair=payload.stride(4),
        stride_s_kind=layer.dgkv_scale_bank.stride(0),
        stride_s_slot=layer.dgkv_scale_bank.stride(1),
        stride_s_group=layer.dgkv_scale_bank.stride(2),
        stride_s_head=layer.dgkv_scale_bank.stride(3),
        stride_s_dim=layer.dgkv_scale_bank.stride(4),
        stride_cs_p=layer.dgkv_rope_cos_sin_cache.stride(0),
        stride_cs_d=layer.dgkv_rope_cos_sin_cache.stride(1),
        stride_o_t=key_output.stride(0),
        stride_o_h=key_output.stride(1),
        stride_o_d=key_output.stride(2),
        prefix_len=prefix_len,
        max_groups=layer.dgkv_group_start.shape[1],
        max_model_len=max_model_len,
        num_blocks=payload.shape[1],
        max_position=layer.dgkv_rope_cos_sin_cache.shape[0],
        block_size=payload.shape[2],
        head_dim=head_dim,
        block_tokens=8,
        block_dim=block_dim,
        num_warps=8,
    )
