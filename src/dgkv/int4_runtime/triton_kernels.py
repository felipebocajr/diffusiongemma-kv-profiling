"""Triton kernels for the packed ``INT4_CANVAS256`` cache.

The writer consumes normalized pre-RoPE K and normalized V in the model's
activation dtype, calculates one F16-rounded scale per group/head/channel, and
stores two signed values per byte.  The direct reader applies RoPE to K after
dequantization and maintains an FP32 online-softmax state without constructing
a whole-cache dense tensor.  Dequantized values are rounded to the activation
dtype of the output buffer, exactly as the materialized validation path stores
them, so the two readers see the same K/V.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from vllm.triton_utils import tl, triton

GROUP_SIZE = tl.constexpr(256)
FREE = tl.constexpr(0)
WRITING = tl.constexpr(1)
COMMITTED = tl.constexpr(2)
ALL_LAYER_BITS = tl.constexpr((1 << 30) - 1)
# Largest magnitude whose F16 scale (amax / 7) stays finite.  Activations are
# bfloat16, so values above the F16 maximum are representable; only the scale
# format bounds what the writer can store.
MAX_SCALED_MAGNITUDE = tl.constexpr(7.0 * 65504.0)
COUNTER_COMMITTED_GROUP_REWRITES = tl.constexpr(8)
COUNTER_INVALID_NIBBLE_CODES = tl.constexpr(9)
COUNTER_DENOISER_PERSISTENT_WRITES = tl.constexpr(7)
# Per-request quantities -- token and group counts, prefix lengths, and
# strides that follow them -- are runtime arguments excluded from
# specialization.  As ``tl.constexpr`` each distinct prompt length compiled
# new kernel variants, 7-9 s of every GSM8K and HumanEval prefill; so did the
# page count of a cache allocation.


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


@triton.jit(do_not_specialize=["num_tokens", "num_blocks"])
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
    num_tokens,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    num_blocks,
    block_size: tl.constexpr,
    max_groups: tl.constexpr,
    max_model_len: tl.constexpr,
    block_pairs: tl.constexpr,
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
        | (tl.abs(x0) > MAX_SCALED_MAGNITUDE)
        | (tl.abs(x1) > MAX_SCALED_MAGNITUDE)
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

    invalid_state = causal & valid & (group_length > 0) & (state != WRITING)
    if invalid_state:
        tl.store(request_valid_ptr + slot, 0)


@triton.jit(do_not_specialize=["num_groups"])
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
    num_groups,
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


@triton.jit(do_not_specialize=["num_groups"])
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
    num_groups,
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
) -> None:
    """Quantize all causal groups for one layer and finalize the layer bit."""
    valid_upper_bound = key.shape[0]
    if valid_upper_bound <= 0:
        return
    num_groups = triton.cdiv(valid_upper_bound, GROUP_SIZE)
    head_dim = key.shape[-1]
    grid = (2 * key.shape[1], num_groups, triton.cdiv(head_dim // 2, 32))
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
        num_tokens=key.shape[0],
        num_kv_heads=key.shape[1],
        head_dim=head_dim,
        num_blocks=payload.shape[1],
        block_size=payload.shape[2],
        max_groups=layer.dgkv_group_start.shape[1],
        max_model_len=layer.dgkv_token_to_group.shape[1],
        block_pairs=32,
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
    value = tl.load(source_ptr + base + channel * stride_d, mask=valid, other=0.0).to(tl.float32)
    paired = tl.load(source_ptr + base + pair * stride_d, mask=valid, other=0.0).to(tl.float32)
    position = tl.load(positions_ptr + token)
    position_valid = (position >= 0) & (position < max_position)
    rotary_channel = tl.where(channel < half, channel, channel - half)
    cos = tl.load(
        cos_sin_ptr + position * stride_cs_p + rotary_channel * stride_cs_d,
        mask=valid & position_valid,
        other=0.0,
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_ptr + position * stride_cs_p + (half + rotary_channel) * stride_cs_d,
        mask=valid & position_valid,
        other=0.0,
    ).to(tl.float32)
    # One rounding to the activation dtype, as vLLM's own rotary kernel does.
    rotated = tl.where(channel < half, value * cos - paired * sin, value * cos + paired * sin)
    tl.store(
        output_ptr + base + channel * stride_d,
        rotated.to(output_ptr.dtype.element_ty),
        mask=valid,
    )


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


@dataclass(frozen=True)
class DirectReaderLaunch:
    """Tile shape and register budget of the packed reader for one geometry."""

    block_m: int
    block_n: int
    rows: int
    num_warps: int
    maxnreg: int | None


def direct_reader_launch(head_dim: int, group_heads: int) -> DirectReaderLaunch:
    """Return how the packed reader is launched for one attention geometry.

    ``scripts/audit_triton_kernel_resources.py`` compiles the reader with
    exactly these values under the image's Triton and fails when its key-tile
    loop spills beyond budget; change them only together with that audit.
    """
    # 32 (token, head) rows per program keep the fp32 accumulator in
    # registers for head_dim 512 while still feeding tensor-core tiles.
    block_m = max(1, 32 // group_heads)
    return DirectReaderLaunch(
        block_m=block_m,
        # Each [block_n, head_dim] tile an iteration holds costs
        # block_n * head_dim / 256 registers per thread.  Timed on the H100
        # (diagnostics/packed-reader-20260921T163013Z), 16-key tiles beat
        # 32-key tiles by 26% on the global layers and 10% on the sliding
        # ones: they spill least, which outweighs repeating the per-tile work
        # twice as often.  64-key tiles were slower still.
        block_n=16,
        rows=block_m * group_heads,
        num_warps=8,
        # Left alone, ptxas held the head_dim 512 reader to 32 registers and
        # spilled everything else.  The grid places one 256-thread program on
        # each SM, so the full per-thread register file costs no occupancy.
        maxnreg=255,
    )


@triton.jit(do_not_specialize=["num_query_tokens", "stride_lse_h", "num_blocks"])
def _direct_prefix_attention_kernel(
    query_ptr,
    query_positions_ptr,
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
    num_query_tokens,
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
    stride_lse_h,
    stride_lse_t: tl.constexpr,
    max_groups: tl.constexpr,
    max_model_len: tl.constexpr,
    num_blocks,
    max_position: tl.constexpr,
    block_size: tl.constexpr,
    group_heads: tl.constexpr,
    head_dim: tl.constexpr,
    sliding_window: tl.constexpr,
    softmax_scale: tl.constexpr,
    logits_soft_cap: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    rows: tl.constexpr,
):
    # One program owns ``block_m`` query tokens and every query head that
    # shares this KV head.  Each packed K/V tile is dequantized and rotated
    # once for all of those rows, and both products run on tensor cores.
    query_block = tl.program_id(0)
    kv_head = tl.program_id(1)
    # Dequantized K/V are rounded to the activation dtype before use, matching
    # the dense tensors the validation reader materializes.
    activation = output_ptr.dtype.element_ty
    row = tl.arange(0, rows)
    query_token = query_block * block_m + row // group_heads
    query_head = kv_head * group_heads + row % group_heads
    row_valid = query_token < num_query_tokens
    channel = tl.arange(0, head_dim)
    # NeoX RoPE rotates channel c together with channel c + head_dim / 2.
    # Holding K as its two halves rotates every pair from one load of each
    # half; a second, permuted gather of the whole row doubled the live K tile.
    low = tl.arange(0, head_dim // 2)
    high = low + head_dim // 2
    query_row = query_ptr + query_token[:, None] * stride_q_t + query_head[:, None] * stride_q_h
    query_low = tl.load(
        query_row + low[None, :] * stride_q_d,
        mask=row_valid[:, None],
        other=0.0,
    ).to(activation)
    query_high = tl.load(
        query_row + high[None, :] * stride_q_d,
        mask=row_valid[:, None],
        other=0.0,
    ).to(activation)
    query_position = tl.load(query_positions_ptr + query_token, mask=row_valid, other=0)
    slot = tl.load(request_slots_ptr)
    prefix_len = tl.load(committed_tokens_ptr + slot)
    prefix_in_bounds = (prefix_len >= 0) & (prefix_len <= max_model_len)
    if not prefix_in_bounds:
        tl.store(request_valid_ptr + slot, 0)
    prefix_len = tl.minimum(tl.maximum(prefix_len, 0), max_model_len)

    running_max = tl.full((rows,), -float("inf"), dtype=tl.float32)
    running_sum = tl.zeros((rows,), dtype=tl.float32)
    accumulator = tl.zeros((rows, head_dim), dtype=tl.float32)
    # Invariant violations accumulate per key slot and are reduced once after
    # the loop instead of on every tile; ``key_active`` still keeps every
    # invalid key out of the softmax.
    bad_metadata = tl.zeros((block_n,), dtype=tl.int1)
    bad_nibble = tl.zeros((block_n,), dtype=tl.int1)

    # ``prefix_len`` is a device value.  Triton's dynamic ``while`` avoids a
    # statically-unrolled max-model-length scan: a zero prefix takes no loop
    # iterations or packed-payload loads, while short prefixes visit only
    # their committed tiles.  Do not replace this with a Python ``range`` or a
    # max-model-length ``tl.range``; either would make the timed DIRECT path
    # pay for absent prefix tokens.
    start = 0
    if sliding_window > 0:
        # Tiles wholly before the earliest row's window hold only masked keys:
        # skipping them leaves the online-softmax state unchanged and spares
        # sliding layers the scan of the whole committed prefix.  Logical
        # index equals original position for this model; the validation
        # reader's window alignment relies on the same identity.
        earliest = tl.min(tl.where(row_valid, query_position, max_position), axis=0)
        window_start = tl.maximum(earliest - (sliding_window - 1), 0).to(tl.int32)
        start = (window_start // block_n) * block_n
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
        bad_metadata |= token_mask & ~metadata_valid
        key_active = token_mask & metadata_valid
        physical_block_raw = tl.load(
            block_table_ptr + slot * stride_bt_row + (logical // block_size) * stride_bt_block,
            mask=key_active,
            other=0,
        )
        block_in_range = (physical_block_raw >= 0) & (physical_block_raw < num_blocks)
        bad_metadata |= key_active & ~block_in_range
        key_active &= block_in_range
        physical_block = tl.minimum(tl.maximum(physical_block_raw, 0), num_blocks - 1)
        block_offset = logical % block_size
        matrix_active = key_active[:, None]
        key_low = _load_signed_nibble(
            payload_ptr,
            physical_block[:, None],
            block_offset[:, None],
            kv_head,
            low[None, :],
            matrix_active,
            stride_p_kind,
            stride_p_block,
            stride_p_token,
            stride_p_head,
            stride_p_pair,
            kind=0,
        )
        key_high = _load_signed_nibble(
            payload_ptr,
            physical_block[:, None],
            block_offset[:, None],
            kv_head,
            high[None, :],
            matrix_active,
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
            matrix_active,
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
        )
        scale_low = tl.load(
            scale_ptr + scale_base + low[None, :] * stride_s_dim,
            mask=matrix_active,
            other=0.0,
        ).to(tl.float32)
        scale_high = tl.load(
            scale_ptr + scale_base + high[None, :] * stride_s_dim,
            mask=matrix_active,
            other=0.0,
        ).to(tl.float32)
        scale_v = tl.load(
            scale_ptr + stride_s_kind + scale_base + channel[None, :] * stride_s_dim,
            mask=matrix_active,
            other=0.0,
        ).to(tl.float32)
        key_value_low = (key_low.to(tl.float32) * scale_low).to(activation).to(tl.float32)
        key_value_high = (key_high.to(tl.float32) * scale_high).to(activation).to(tl.float32)
        rope_row = cos_sin_ptr + key_position[:, None] * stride_cs_p
        cos = tl.load(
            rope_row + low[None, :] * stride_cs_d,
            mask=matrix_active,
            other=0.0,
        ).to(tl.float32)
        sin = tl.load(
            rope_row + high[None, :] * stride_cs_d,
            mask=matrix_active,
            other=0.0,
        ).to(tl.float32)
        key_rotated_low = (key_value_low * cos - key_value_high * sin).to(activation)
        key_rotated_high = (key_value_high * cos + key_value_low * sin).to(activation)
        values = (signed_v.to(tl.float32) * scale_v).to(activation)
        key_code_invalid = tl.max(((key_low == -8) | (key_high == -8)).to(tl.int32), axis=1) > 0
        value_code_invalid = tl.max((signed_v == -8).to(tl.int32), axis=1) > 0
        bad_nibble |= key_active & (key_code_invalid | value_code_invalid)

        scores = (
            tl.dot(
                query_high,
                tl.trans(key_rotated_high),
                acc=tl.dot(query_low, tl.trans(key_rotated_low)),
            )
            * softmax_scale
        )
        if logits_soft_cap > 0:
            x = scores / logits_soft_cap
            scores = logits_soft_cap * (2.0 * tl.sigmoid(2.0 * x) - 1.0)
        allowed = row_valid[:, None] & key_active[None, :]
        if sliding_window > 0:
            allowed &= key_position[None, :] >= query_position[:, None] - (sliding_window - 1)
        scores = tl.where(allowed, scores, -float("inf"))
        next_max = tl.maximum(running_max, tl.max(scores, axis=1))
        # Rows that have seen no admissible key keep a -inf maximum; shift
        # them by zero so exp() stays 0 instead of producing NaN.
        shift = tl.where(next_max == -float("inf"), 0.0, next_max)
        old_weight = tl.exp(running_max - shift)
        probabilities = tl.exp(scores - shift[:, None])
        running_sum = running_sum * old_weight + tl.sum(probabilities, axis=1)
        accumulator = accumulator * old_weight[:, None] + tl.dot(
            probabilities.to(activation), values
        )
        running_max = next_max
        start += block_n

    if tl.max(bad_metadata.to(tl.int32), axis=0) > 0:
        tl.store(request_valid_ptr + slot, 0)
    # Counted once per program that read an invalid code, not once per tile.
    if tl.max(bad_nibble.to(tl.int32), axis=0) > 0:
        tl.atomic_add(runtime_counters_ptr + COUNTER_INVALID_NIBBLE_CODES, 1)
        tl.store(request_valid_ptr + slot, 0)

    output_value = tl.where(
        running_sum[:, None] > 0, accumulator / running_sum[:, None], 0.0
    )
    request_valid = tl.load(request_valid_ptr + slot).to(tl.int1)
    output_value = tl.where(request_valid, output_value, float("nan"))
    tl.store(
        output_ptr
        + query_token[:, None] * stride_o_t
        + query_head[:, None] * stride_o_h
        + channel[None, :] * stride_o_d,
        output_value.to(activation),
        mask=row_valid[:, None],
    )
    lse = tl.where(running_sum > 0, running_max + tl.log(running_sum), -float("inf"))
    tl.store(
        lse_ptr + query_head * stride_lse_h + query_token * stride_lse_t,
        lse,
        mask=row_valid,
    )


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
) -> object | None:
    """Run packed-prefix attention without allocating a whole-cache dense tensor.

    Returns Triton's compiled-kernel handle, whose ``n_regs`` and ``n_spills``
    report the registers and local memory the compiler chose, or ``None`` when
    there is no query to attend.
    """
    num_query_tokens = query.shape[0]
    if num_query_tokens <= 0:
        return None
    max_model_len = int(layer.dgkv_token_to_group.shape[1])
    if prefix_len_cpu is not None and not 0 <= int(prefix_len_cpu) <= max_model_len:
        raise ValueError(
            f"DIRECT scheduler prefix length {prefix_len_cpu} exceeds max_model_len {max_model_len}"
        )
    head_dim = query.shape[-1]
    num_query_heads = query.shape[1]
    num_kv_heads = layer.dgkv_scale_bank.shape[3]
    if head_dim & (head_dim - 1) or num_query_heads % num_kv_heads:
        raise ValueError("direct reader requires a power-of-two head_dim and whole GQA groups")
    group_heads = num_query_heads // num_kv_heads
    launch = direct_reader_launch(head_dim, group_heads)
    grid = (triton.cdiv(num_query_tokens, launch.block_m), num_kv_heads)
    return _direct_prefix_attention_kernel[grid](
        query,
        metadata.positions,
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
        num_query_tokens,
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
        group_heads=group_heads,
        head_dim=head_dim,
        sliding_window=sliding_window or 0,
        softmax_scale=scale,
        logits_soft_cap=logits_soft_cap,
        block_m=launch.block_m,
        block_n=launch.block_n,
        rows=launch.rows,
        num_warps=launch.num_warps,
        maxnreg=launch.maxnreg,
    )


@triton.jit(do_not_specialize=["prefix_len", "num_blocks"])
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
    prefix_len,
    max_groups: tl.constexpr,
    max_model_len: tl.constexpr,
    num_blocks,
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
    activation = key_output_ptr.dtype.element_ty
    k = (signed_k.to(tl.float32) * scale_k).to(activation).to(tl.float32)
    v = (signed_v.to(tl.float32) * scale_v).to(activation).to(tl.float32)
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
    paired = (signed_pair.to(tl.float32) * pair_scale).to(activation).to(tl.float32)
    rotary_channel = tl.where(channel < half, channel, channel - half)
    cos = tl.load(
        cos_sin_ptr
        + position[:, None] * stride_cs_p
        + rotary_channel[None, :] * stride_cs_d,
        mask=matrix_mask,
        other=0.0,
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_ptr
        + position[:, None] * stride_cs_p
        + (half + rotary_channel[None, :]) * stride_cs_d,
        mask=matrix_mask,
        other=0.0,
    ).to(tl.float32)
    k_rotated = tl.where(channel[None, :] < half, k * cos - paired * sin, k * cos + paired * sin)
    output_offset = token[:, None] * stride_o_t + kv_head * stride_o_h + channel[None, :] * stride_o_d
    tl.store(key_output_ptr + output_offset, k_rotated.to(activation), mask=matrix_mask)
    tl.store(value_output_ptr + output_offset, v.to(activation), mask=matrix_mask)
    invalid = active_token & (tl.max((signed_k == -8).to(tl.int32), axis=1) > 0)
    invalid |= active_token & (tl.max((signed_v == -8).to(tl.int32), axis=1) > 0)
    if tl.max(invalid.to(tl.int32), axis=0) > 0:
        tl.atomic_add(runtime_counters_ptr + COUNTER_INVALID_NIBBLE_CODES, 1)
        tl.store(request_valid_ptr + slot, 0)


def materialize_prefix_dense(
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


# Workspace rows each rebuild program writes.  The workspace row counts,
# 2048 and 1024, are multiples of it.
REBUILD_BLOCK_TOKENS = 8


@triton.jit(do_not_specialize=["num_blocks", "chunk_index", "num_chunks", "num_query_tokens"])
def _rebuild_prefix_chunk_kernel(
    block_table_ptr,
    request_slots_ptr,
    committed_tokens_ptr,
    query_positions_ptr,
    token_to_group_ptr,
    original_position_ptr,
    group_state_ptr,
    group_start_ptr,
    group_count_ptr,
    scale_ptr,
    payload_ptr,
    cos_sin_ptr,
    request_valid_ptr,
    runtime_counters_ptr,
    key_output_ptr,
    value_output_ptr,
    key_count_ptr,
    chunk_index,
    num_chunks,
    num_query_tokens,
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
    max_groups: tl.constexpr,
    max_model_len: tl.constexpr,
    num_blocks,
    max_position: tl.constexpr,
    block_size: tl.constexpr,
    head_dim: tl.constexpr,
    sliding_window: tl.constexpr,
    workspace_rows: tl.constexpr,
    block_tokens: tl.constexpr,
):
    # One program owns ``block_tokens`` workspace rows of one KV head and
    # writes every one of them on every call: rebuilt keys below the chunk
    # length, zeros above it.  FlashAttention-4 reads whole key tiles past the
    # length it is given, and one workspace serves all 30 layers, so no row
    # may keep another chunk's or another layer's values.
    row_block = tl.program_id(0)
    kv_head = tl.program_id(1)
    activation = key_output_ptr.dtype.element_ty
    row = row_block * block_tokens + tl.arange(0, block_tokens)
    in_workspace = row < workspace_rows
    low = tl.arange(0, head_dim // 2)
    high = low + head_dim // 2
    channel = tl.arange(0, head_dim)

    # The chunk range comes from the GPU commit count, never from a host
    # mirror: the needed keys -- all committed keys, or a sliding layer's
    # window -- split evenly over ``num_chunks`` so that no chunk is empty.
    slot = tl.load(request_slots_ptr)
    committed = tl.load(committed_tokens_ptr + slot)
    prefix_in_bounds = (committed >= 0) & (committed <= max_model_len)
    committed = tl.minimum(tl.maximum(committed, 0), max_model_len)
    lo = tl.maximum(committed - (sliding_window - 1), 0) if sliding_window > 0 else committed * 0
    total = committed - lo
    length = (total + num_chunks - 1) // num_chunks
    begin = tl.minimum(lo + chunk_index * length, committed)
    end = tl.minimum(begin + length, committed)
    count = end - begin
    # FlashAttention aligns a window to the end of the keys, so the chunks
    # must end where the queries begin; and they must hold every needed key.
    first_query_position = tl.load(query_positions_ptr)
    # One exception, and it is not a fault: vLLM schedules the next canvas's
    # first denoise step before it learns that the canvas just committed
    # stopped at EOS.  That step's queries begin one canvas after the
    # truncated canvas -- the last committed group -- began, past the
    # committed prefix, and its output is discarded
    # (diagnostics/quality-invalidation-20260922T105628Z).  It attends the
    # committed prefix as a step that followed it would.
    last_group = tl.load(group_count_ptr + slot) - 1
    last_group_start = tl.load(group_start_ptr + slot * max_groups + tl.maximum(last_group, 0))
    after_eos = (
        (last_group >= 0)
        & (committed > last_group_start)
        & (first_query_position > committed)
        & (first_query_position - num_query_tokens == last_group_start)
    )
    placement_valid = (
        prefix_in_bounds
        & ((first_query_position == committed) | after_eos)
        & (total <= num_chunks * workspace_rows)
    )
    if not placement_valid:
        tl.store(request_valid_ptr + slot, 0)
    if (row_block == 0) & (kv_head == 0):
        tl.store(key_count_ptr, count * 0)
        # Too few chunks make ``count`` exceed the workspace; FlashAttention
        # would read past it, so the invalidated request attends what exists.
        tl.store(key_count_ptr + 1, tl.minimum(count, workspace_rows))

    active = row < count
    logical = begin + row
    group_id = tl.load(
        token_to_group_ptr + slot * max_model_len + logical,
        mask=active,
        other=-1,
    )
    group_in_range = (group_id >= 0) & (group_id < max_groups)
    safe_group = tl.minimum(tl.maximum(group_id, 0), max_groups - 1)
    state = tl.load(
        group_state_ptr + slot * max_groups + safe_group,
        mask=active & group_in_range,
        other=FREE,
    )
    position = tl.load(
        original_position_ptr + slot * max_model_len + logical,
        mask=active,
        other=-1,
    )
    position_in_range = (position >= 0) & (position < max_position)
    metadata_valid = group_in_range & (state == COMMITTED) & position_in_range
    physical_block_raw = tl.load(
        block_table_ptr + slot * stride_bt_row + (logical // block_size) * stride_bt_block,
        mask=active & metadata_valid,
        other=0,
    )
    block_in_range = (physical_block_raw >= 0) & (physical_block_raw < num_blocks)
    key_valid = active & metadata_valid & block_in_range
    physical_block = tl.minimum(tl.maximum(physical_block_raw, 0), num_blocks - 1)
    block_offset = logical % block_size
    load_mask = key_valid[:, None]
    key_low = _load_signed_nibble(
        payload_ptr,
        physical_block[:, None],
        block_offset[:, None],
        kv_head,
        low[None, :],
        load_mask,
        stride_p_kind,
        stride_p_block,
        stride_p_token,
        stride_p_head,
        stride_p_pair,
        kind=0,
    )
    key_high = _load_signed_nibble(
        payload_ptr,
        physical_block[:, None],
        block_offset[:, None],
        kv_head,
        high[None, :],
        load_mask,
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
        load_mask,
        stride_p_kind,
        stride_p_block,
        stride_p_token,
        stride_p_head,
        stride_p_pair,
        kind=1,
    )
    scale_base = slot * stride_s_slot + safe_group[:, None] * stride_s_group + kv_head * stride_s_head
    scale_low = tl.load(
        scale_ptr + scale_base + low[None, :] * stride_s_dim, mask=load_mask, other=0.0
    ).to(tl.float32)
    scale_high = tl.load(
        scale_ptr + scale_base + high[None, :] * stride_s_dim, mask=load_mask, other=0.0
    ).to(tl.float32)
    scale_v = tl.load(
        scale_ptr + stride_s_kind + scale_base + channel[None, :] * stride_s_dim,
        mask=load_mask,
        other=0.0,
    ).to(tl.float32)
    # The same arithmetic as the packed reader and the materialized reference:
    # round the dequantized value to the activation dtype, rotate in fp32, and
    # round the rotated key.
    key_value_low = (key_low.to(tl.float32) * scale_low).to(activation).to(tl.float32)
    key_value_high = (key_high.to(tl.float32) * scale_high).to(activation).to(tl.float32)
    rope_row = cos_sin_ptr + position[:, None] * stride_cs_p
    cos = tl.load(rope_row + low[None, :] * stride_cs_d, mask=load_mask, other=0.0).to(tl.float32)
    sin = tl.load(rope_row + high[None, :] * stride_cs_d, mask=load_mask, other=0.0).to(tl.float32)
    key_rotated_low = (key_value_low * cos - key_value_high * sin).to(activation)
    key_rotated_high = (key_value_high * cos + key_value_low * sin).to(activation)
    values = (signed_v.to(tl.float32) * scale_v).to(activation)

    bad_metadata = active & ~key_valid
    if tl.max(bad_metadata.to(tl.int32), axis=0) > 0:
        tl.store(request_valid_ptr + slot, 0)
    code_invalid = key_valid & (
        (tl.max(((key_low == -8) | (key_high == -8)).to(tl.int32), axis=1) > 0)
        | (tl.max((signed_v == -8).to(tl.int32), axis=1) > 0)
    )
    # Counted once per program that read an invalid code, as in the reader.
    if tl.max(code_invalid.to(tl.int32), axis=0) > 0:
        tl.atomic_add(runtime_counters_ptr + COUNTER_INVALID_NIBBLE_CODES, 1)
        tl.store(request_valid_ptr + slot, 0)
    # An invalid request must never look like a valid result, so its rows
    # carry NaN -- in V only, with a zero key.  FlashAttention-4 finalizes a
    # split whose softmax sum is NaN with LSE -inf and its combine drops that
    # split, so a NaN key silently removes every key beside it; a NaN value
    # behind a finite key reaches the output through P @ V with any split
    # count (diagnostics/prefix-fail-closed-20260922T095413Z).  Placement is
    # this program's own result: another thread's store to ``request_valid``
    # is not ordered before this load, which only adds faults found earlier.
    request_valid = tl.load(request_valid_ptr + slot).to(tl.int1)
    poison = active & (~key_valid | code_invalid | ~placement_valid | ~request_valid)
    keep = active & ~poison
    key_low_out = tl.where(keep[:, None], key_rotated_low.to(tl.float32), 0.0)
    key_high_out = tl.where(keep[:, None], key_rotated_high.to(tl.float32), 0.0)
    value_out = tl.where(
        poison[:, None],
        float("nan"),
        tl.where(keep[:, None], values.to(tl.float32), 0.0),
    )
    output_row = row[:, None] * stride_o_t + kv_head * stride_o_h
    store_mask = in_workspace[:, None]
    tl.store(
        key_output_ptr + output_row + low[None, :] * stride_o_d,
        key_low_out.to(activation),
        mask=store_mask,
    )
    tl.store(
        key_output_ptr + output_row + high[None, :] * stride_o_d,
        key_high_out.to(activation),
        mask=store_mask,
    )
    tl.store(
        value_output_ptr + output_row + channel[None, :] * stride_o_d,
        value_out.to(activation),
        mask=store_mask,
    )


def rebuild_prefix_chunk(
    layer: object,
    metadata: object,
    payload: torch.Tensor,
    key_workspace: torch.Tensor,
    value_workspace: torch.Tensor,
    key_count: torch.Tensor,
    *,
    chunk_index: int,
    num_chunks: int,
    sliding_window: int | None,
) -> object | None:
    """Rebuild one chunk of the committed prefix into the BF16 workspace.

    Writes every workspace row -- the chunk's rotated K and V, then zeros --
    and ``key_count = [0, rows rebuilt]`` for FlashAttention's
    ``cu_seqlens_k``.  A key that fails validation, and every key of an
    invalidated request, is written as a zero K row and a NaN V row.  The
    chunk range is computed on the GPU from the commit count; ``num_chunks``
    comes from ``layout.prefix_chunk_count``.  Returns Triton's
    compiled-kernel handle, or ``None`` when there is nothing to do.
    """
    if num_chunks <= 0 or metadata.positions.numel() <= 0:
        return None
    max_model_len = int(layer.dgkv_token_to_group.shape[1])
    if not 0 <= int(metadata.prefix_len_cpu) <= max_model_len:
        raise ValueError(
            f"DIRECT scheduler prefix length {metadata.prefix_len_cpu} exceeds "
            f"max_model_len {max_model_len}"
        )
    if not 0 <= chunk_index < num_chunks:
        raise ValueError(f"chunk {chunk_index} is outside [0, {num_chunks})")
    rows, num_kv_heads, head_dim = key_workspace.shape
    if value_workspace.shape != key_workspace.shape or rows % REBUILD_BLOCK_TOKENS:
        raise ValueError("K and V workspaces must match and hold whole row blocks")
    return _rebuild_prefix_chunk_kernel[(rows // REBUILD_BLOCK_TOKENS, num_kv_heads)](
        metadata.block_table,
        layer.dgkv_request_slots,
        layer.dgkv_committed_tokens,
        metadata.positions,
        layer.dgkv_token_to_group,
        layer.dgkv_original_position,
        layer.dgkv_group_state,
        layer.dgkv_group_start,
        layer.dgkv_group_count,
        layer.dgkv_scale_bank,
        payload,
        layer.dgkv_rope_cos_sin_cache,
        layer.dgkv_request_valid,
        layer.dgkv_runtime_counters,
        key_workspace,
        value_workspace,
        key_count,
        chunk_index,
        num_chunks,
        int(metadata.positions.numel()),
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
        stride_o_t=key_workspace.stride(0),
        stride_o_h=key_workspace.stride(1),
        stride_o_d=key_workspace.stride(2),
        max_groups=layer.dgkv_group_start.shape[1],
        max_model_len=max_model_len,
        num_blocks=payload.shape[1],
        max_position=layer.dgkv_rope_cos_sin_cache.shape[0],
        block_size=payload.shape[2],
        head_dim=head_dim,
        sliding_window=sliding_window or 0,
        workspace_rows=rows,
        block_tokens=REBUILD_BLOCK_TOKENS,
        num_warps=8,
    )
