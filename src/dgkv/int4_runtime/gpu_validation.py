"""H100 compilation and numerical gates for the project Triton kernels."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np

from dgkv.int4_runtime.config import H100INT4Config
from dgkv.int4_runtime.layout import diffusion_gemma_layer_geometry
from dgkv.int4_runtime.reference import apply_neox_rope, dense_attention, quantize_kv_group
from dgkv.int4_runtime.triton_kernels import (
    begin_causal_groups,
    direct_prefix_attention,
    materialize_prefix_f16,
    quantize_store_groups,
)
from dgkv.quantization import unpack_int4

# The H100 gate is deliberately non-timed.  It compiles the actual packed
# kernels through the full 20-group / 5,120-token contract before any memory
# or throughput process can run.
VALIDATION_LENGTHS = (1, 15, 16, 17, 255, 256, 257, 1024, 4096, 5120)
VALIDATION_LAYERS = (14, 29)


class GPUValidationError(RuntimeError):
    """Raised when an H100 kernel differs from the Python reference."""


def _rope_cache(max_position: int, head_dim: int) -> np.ndarray:
    half = head_dim // 2
    positions = np.arange(max_position, dtype=np.float32)[:, None]
    frequencies = np.power(
        np.float32(10000.0),
        -np.arange(half, dtype=np.float32)[None, :] / np.float32(half),
    )
    angles = positions * frequencies
    return np.concatenate((np.cos(angles), np.sin(angles)), axis=1).astype(np.float32)


def _layer_state(
    torch: Any,
    *,
    layer_index: int,
    length: int,
    num_kv_heads: int,
    head_dim: int,
    include_shadow: bool = True,
) -> SimpleNamespace:
    max_groups = (length + 255) // 256
    state: dict[str, Any] = {
        "dgkv_layer_index": layer_index,
        "dgkv_request_slots": torch.zeros(1, dtype=torch.int32, device="cuda"),
        "dgkv_group_start": torch.full(
            (1, max_groups), -1, dtype=torch.int32, device="cuda"
        ),
        "dgkv_group_valid_length": torch.zeros(
            (1, max_groups), dtype=torch.int32, device="cuda"
        ),
        "dgkv_group_state": torch.zeros(
            (1, max_groups), dtype=torch.uint8, device="cuda"
        ),
        "dgkv_group_count": torch.zeros(1, dtype=torch.int32, device="cuda"),
        "dgkv_committed_tokens": torch.zeros(1, dtype=torch.int32, device="cuda"),
        "dgkv_token_to_group": torch.full(
            (1, length), -1, dtype=torch.int32, device="cuda"
        ),
        "dgkv_original_position": torch.full(
            (1, length), -1, dtype=torch.int32, device="cuda"
        ),
        "dgkv_request_valid": torch.ones(1, dtype=torch.bool, device="cuda"),
        "dgkv_layer_write_mask": torch.zeros(
            (1, max_groups), dtype=torch.int32, device="cuda"
        ),
        "dgkv_pending_group_start": torch.full(
            (1,), -1, dtype=torch.int32, device="cuda"
        ),
        "dgkv_pending_group_count": torch.zeros(1, dtype=torch.int32, device="cuda"),
        "dgkv_pending_valid_tokens": torch.full(
            (1,), length, dtype=torch.int32, device="cuda"
        ),
        "dgkv_scale_bank": torch.empty(
            2,
            1,
            max_groups,
            num_kv_heads,
            head_dim,
            dtype=torch.float16,
            device="cuda",
        ),
        "dgkv_runtime_counters": torch.zeros(12, dtype=torch.int64, device="cuda"),
    }
    if include_shadow:
        state["dgkv_f16_shadow"] = torch.empty(
            2,
            1,
            length,
            num_kv_heads,
            head_dim,
            dtype=torch.float16,
            device="cuda",
        )
    return SimpleNamespace(**state)


def _extract_dequantized(
    payload: np.ndarray,
    scales: np.ndarray,
    *,
    length: int,
    block_size: int,
    head_dim: int,
    block_table: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    packed = np.empty(
        (2, length, payload.shape[3], head_dim // 2), dtype=np.uint8
    )
    for token in range(length):
        logical_block, offset = divmod(token, block_size)
        physical_block = int(block_table[0, logical_block])
        packed[:, token] = payload[:, physical_block, offset]
    k = np.empty((length, payload.shape[3], head_dim), dtype=np.float16)
    v = np.empty_like(k)
    for group_id, start in enumerate(range(0, length, 256)):
        stop = min(start + 256, length)
        for kind, destination in ((0, k), (1, v)):
            quantized = unpack_int4(packed[kind, start:stop], channels=head_dim)
            destination[start:stop] = (
                quantized.astype(np.float32)
                * scales[kind, group_id].astype(np.float32)[None, :, :]
            ).astype(np.float16)
    return k, v


def _validate_case(
    torch: Any,
    config: H100INT4Config,
    *,
    layer_index: int,
    length: int,
) -> dict[str, Any]:
    geometry = diffusion_gemma_layer_geometry(layer_index)
    rng = np.random.default_rng(config.seed + layer_index * 10_000 + length)
    key = rng.normal(
        size=(length, geometry.num_kv_heads, geometry.head_dim)
    ).astype(np.float16)
    value = rng.normal(size=key.shape).astype(np.float16)
    key_gpu = torch.from_numpy(key).cuda()
    value_gpu = torch.from_numpy(value).cuda()
    num_blocks = (length + config.block_size - 1) // config.block_size
    logical_blocks = np.arange(num_blocks, dtype=np.int32)
    physical_blocks = (
        np.roll(logical_blocks, 1) if num_blocks > 1 else logical_blocks.copy()
    )
    block_table = physical_blocks.reshape(1, -1)
    logical_tokens = np.arange(length, dtype=np.int64)
    slot_mapping = (
        physical_blocks[logical_tokens // config.block_size].astype(np.int64)
        * config.block_size
        + logical_tokens % config.block_size
    )
    payload_gpu = torch.empty(
        2,
        num_blocks,
        config.block_size,
        geometry.num_kv_heads,
        geometry.head_dim // 2,
        dtype=torch.uint8,
        device="cuda",
    )
    layer = _layer_state(
        torch,
        layer_index=layer_index,
        length=length,
        num_kv_heads=geometry.num_kv_heads,
        head_dim=geometry.head_dim,
    )
    rope = _rope_cache(length + 8, geometry.head_dim)
    layer.dgkv_rope_cos_sin_cache = torch.from_numpy(rope).cuda()
    metadata = SimpleNamespace(
        causal=torch.ones(1, dtype=torch.bool, device="cuda"),
        seq_lens=torch.tensor([length], dtype=torch.int32, device="cuda"),
        query_start_loc=torch.tensor([0, length], dtype=torch.int32, device="cuda"),
        positions=torch.arange(length, dtype=torch.int32, device="cuda"),
        slot_mapping=torch.from_numpy(slot_mapping).cuda(),
        block_table=torch.from_numpy(block_table).cuda(),
    )
    begin_causal_groups(layer, metadata, length)
    # The synthetic state supplies every other layer bit, but the layer under
    # test must itself run the writer.  For a non-final layer, subsequently
    # run layer 29 only to perform the real all-layer commit transition.
    full_mask = (1 << 30) - 1
    missing_bits = 1 << layer_index
    if layer_index != 29:
        missing_bits |= 1 << 29
    layer.dgkv_layer_write_mask.fill_(full_mask ^ missing_bits)
    quantize_store_groups(
        layer,
        metadata,
        key_gpu,
        value_gpu,
        payload_gpu,
        keep_shadow=True,
    )
    if layer_index != 29:
        layer.dgkv_layer_index = 29
        quantize_store_groups(
            layer,
            metadata,
            key_gpu,
            value_gpu,
            payload_gpu,
            keep_shadow=True,
        )
    torch.cuda.synchronize()
    if not bool(layer.dgkv_request_valid.item()):
        raise GPUValidationError("writer invalidated a valid request")
    if int(layer.dgkv_group_count.item()) != (length + 255) // 256:
        raise GPUValidationError("writer did not commit every explicit group")
    if int(layer.dgkv_committed_tokens.item()) != length:
        raise GPUValidationError("writer did not track committed tokens")

    payload = payload_gpu.cpu().numpy()
    scales = layer.dgkv_scale_bank[:, 0].cpu().numpy()
    for group_id, start in enumerate(range(0, length, 256)):
        stop = min(start + 256, length)
        reference = quantize_kv_group(key[start:stop], value[start:stop])
        actual_payload = np.stack(
            [
                np.stack(
                    [
                        payload[
                            :,
                            physical_blocks[token // config.block_size],
                            token % config.block_size,
                        ]
                        for token in range(start, stop)
                    ],
                    axis=1,
                )
            ],
            axis=0,
        )[0]
        np.testing.assert_array_equal(actual_payload, reference.payload)
        np.testing.assert_array_equal(scales[:, group_id], reference.scales)
    np.testing.assert_array_equal(
        layer.dgkv_f16_shadow[0, 0].cpu().numpy(), key
    )
    np.testing.assert_array_equal(
        layer.dgkv_f16_shadow[1, 0].cpu().numpy(), value
    )

    key_dequant, value_dequant = _extract_dequantized(
        payload,
        scales,
        length=length,
        block_size=config.block_size,
        head_dim=geometry.head_dim,
        block_table=block_table,
    )
    key_post = apply_neox_rope(
        key_dequant,
        np.arange(length, dtype=np.int32),
        rope,
    ).astype(np.float16)
    key_materialized = torch.empty_like(key_gpu)
    value_materialized = torch.empty_like(value_gpu)
    materialize_prefix_f16(
        layer,
        metadata,
        payload_gpu,
        key_materialized,
        value_materialized,
        prefix_len=length,
    )
    torch.cuda.synchronize()
    np.testing.assert_allclose(
        key_materialized.cpu().numpy(),
        key_post,
        rtol=config.dequant_rtol,
        atol=config.dequant_atol,
    )
    np.testing.assert_allclose(
        value_materialized.cpu().numpy(),
        value_dequant,
        rtol=config.dequant_rtol,
        atol=config.dequant_atol,
    )
    key_materialized_cpu = key_materialized.cpu().numpy().astype(np.float32)
    value_materialized_cpu = value_materialized.cpu().numpy().astype(np.float32)
    key_post_f32 = key_post.astype(np.float32)
    value_dequant_f32 = value_dequant.astype(np.float32)
    key_reconstruction_error = key_dequant.astype(np.float32) - key.astype(np.float32)
    value_reconstruction_error = value_dequant_f32 - value.astype(np.float32)

    query_count = min(3, length)
    query = rng.normal(
        size=(query_count, geometry.num_query_heads, geometry.head_dim)
    ).astype(np.float16)
    query_positions = np.arange(length, length + query_count, dtype=np.int32)
    metadata.positions = torch.from_numpy(query_positions).cuda()
    metadata.seq_lens = torch.tensor([length + query_count], dtype=torch.int32, device="cuda")
    metadata.query_start_loc = torch.tensor([0, query_count], dtype=torch.int32, device="cuda")
    query_gpu = torch.from_numpy(query).cuda()
    direct_output = torch.empty_like(query_gpu)
    direct_lse = torch.empty(
        geometry.num_query_heads,
        query_count,
        dtype=torch.float32,
        device="cuda",
    )
    direct_prefix_attention(
        layer,
        metadata,
        query_gpu,
        payload_gpu,
        direct_output,
        direct_lse,
        scale=1.0 / math.sqrt(geometry.head_dim),
        sliding_window=geometry.sliding_window,
        logits_soft_cap=0.0,
        prefix_len_cpu=length,
    )
    expected_output, expected_lse = dense_attention(
        query,
        key_post,
        value_dequant,
        query_positions=query_positions,
        key_positions=np.arange(length, dtype=np.int32),
        scale=1.0 / math.sqrt(geometry.head_dim),
        sliding_window=geometry.sliding_window,
    )
    torch.cuda.synchronize()
    actual_output = direct_output.cpu().numpy().astype(np.float32)
    actual_lse = direct_lse.cpu().numpy().T
    np.testing.assert_allclose(
        actual_output,
        expected_output,
        rtol=config.direct_attention_rtol,
        atol=config.direct_attention_atol,
    )
    lse_error = float(np.max(np.abs(actual_lse - expected_lse)))
    if lse_error > config.lse_max_abs_error:
        raise GPUValidationError(
            f"layer {layer_index} length {length} LSE error {lse_error} exceeds tolerance"
        )
    return {
        "layer_index": layer_index,
        "tokens": length,
        "num_kv_heads": geometry.num_kv_heads,
        "head_dim": geometry.head_dim,
        "max_attention_abs_error": float(
            np.max(np.abs(actual_output - expected_output))
        ),
        "max_lse_abs_error": lse_error,
        "key_reconstruction_max_abs_error": float(
            np.max(np.abs(key_reconstruction_error))
        ),
        "key_reconstruction_mean_abs_error": float(
            np.mean(np.abs(key_reconstruction_error), dtype=np.float64)
        ),
        "value_reconstruction_max_abs_error": float(
            np.max(np.abs(value_reconstruction_error))
        ),
        "value_reconstruction_mean_abs_error": float(
            np.mean(np.abs(value_reconstruction_error), dtype=np.float64)
        ),
        "materialized_key_max_abs_error": float(
            np.max(np.abs(key_materialized_cpu - key_post_f32))
        ),
        "materialized_value_max_abs_error": float(
            np.max(np.abs(value_materialized_cpu - value_dequant_f32))
        ),
        "payload_and_scales_bit_identical": True,
        "complete_cache_f16_materialization_checked": True,
        "direct_packed_attention_checked": True,
        "noncontiguous_physical_blocks_checked": num_blocks > 1,
    }


def _noncontiguous_mapping(
    *,
    capacity: int,
    block_size: int,
    logical_start: int,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a non-contiguous block table and slots for one causal append."""
    num_blocks = (capacity + block_size - 1) // block_size
    physical_blocks = np.roll(np.arange(num_blocks, dtype=np.int32), 1)
    logical = np.arange(logical_start, logical_start + count, dtype=np.int64)
    slot_mapping = (
        physical_blocks[logical // block_size].astype(np.int64) * block_size
        + logical % block_size
    )
    return physical_blocks.reshape(1, -1), slot_mapping


def _validate_eos_intra_canvas_case(torch: Any, config: H100INT4Config) -> dict[str, Any]:
    """Exercise an EOS-truncated canvas append after a committed prompt."""
    capacity = config.max_model_len
    prompt_tokens = config.input_tokens
    eos_valid_tokens = 42
    geometry = diffusion_gemma_layer_geometry(14)
    layer = _layer_state(
        torch,
        # The final layer commits after the synthetic 30-layer write mask; its
        # geometry remains the sliding-attention geometry under test.
        layer_index=29,
        length=capacity,
        num_kv_heads=geometry.num_kv_heads,
        head_dim=geometry.head_dim,
    )
    num_blocks = (capacity + config.block_size - 1) // config.block_size
    payload = torch.empty(
        2,
        num_blocks,
        config.block_size,
        geometry.num_kv_heads,
        geometry.head_dim // 2,
        dtype=torch.uint8,
        device="cuda",
    )
    layer.dgkv_rope_cos_sin_cache = torch.from_numpy(
        _rope_cache(capacity + 8, geometry.head_dim)
    ).cuda()
    layer.dgkv_committed_tokens.fill_(prompt_tokens)
    layer.dgkv_group_count.fill_(prompt_tokens // 256)
    layer.dgkv_pending_valid_tokens.fill_(eos_valid_tokens)
    block_table, slot_mapping = _noncontiguous_mapping(
        capacity=capacity,
        block_size=config.block_size,
        logical_start=prompt_tokens,
        count=eos_valid_tokens,
    )
    metadata = SimpleNamespace(
        causal=torch.ones(1, dtype=torch.bool, device="cuda"),
        positions=torch.arange(
            prompt_tokens, prompt_tokens + eos_valid_tokens, dtype=torch.int32, device="cuda"
        ),
        slot_mapping=torch.from_numpy(slot_mapping).cuda(),
        block_table=torch.from_numpy(block_table).cuda(),
    )
    key = torch.zeros(
        eos_valid_tokens, geometry.num_kv_heads, geometry.head_dim, dtype=torch.float16, device="cuda"
    )
    value = torch.zeros_like(key)
    begin_causal_groups(layer, metadata, eos_valid_tokens)
    layer.dgkv_layer_write_mask.fill_((1 << 29) - 1)
    quantize_store_groups(layer, metadata, key, value, payload, keep_shadow=False)
    torch.cuda.synchronize()
    group = prompt_tokens // 256
    if not bool(layer.dgkv_request_valid.item()):
        raise GPUValidationError("EOS-truncated canvas invalidated a valid request")
    if int(layer.dgkv_group_start[0, group].item()) != prompt_tokens:
        raise GPUValidationError("EOS canvas has an incorrect logical start")
    if int(layer.dgkv_group_valid_length[0, group].item()) != eos_valid_tokens:
        raise GPUValidationError("EOS canvas did not preserve its valid length")
    if int(layer.dgkv_group_count.item()) != group + 1:
        raise GPUValidationError("EOS canvas did not add exactly one group")
    if int(layer.dgkv_committed_tokens.item()) != prompt_tokens + eos_valid_tokens:
        raise GPUValidationError("EOS canvas committed an incorrect token count")
    if not bool(torch.all(layer.dgkv_token_to_group[0, prompt_tokens : prompt_tokens + eos_valid_tokens] == group)):
        raise GPUValidationError("EOS canvas token-to-group mapping is invalid")
    if int(layer.dgkv_token_to_group[0, prompt_tokens + eos_valid_tokens].item()) != -1:
        raise GPUValidationError("tokens after intra-canvas EOS became persistent")
    return {
        "case": "eos_intra_canvas",
        "passed": True,
        "prompt_tokens": prompt_tokens,
        "eos_valid_tokens": eos_valid_tokens,
        "committed_tokens": prompt_tokens + eos_valid_tokens,
        "noncontiguous_physical_blocks_checked": True,
    }


def _reset_validation_slot(layer: Any) -> None:
    """Mirror the vLLM request-slot reset before a second synthetic request."""
    layer.dgkv_group_start.fill_(-1)
    layer.dgkv_group_valid_length.zero_()
    layer.dgkv_group_state.zero_()
    layer.dgkv_group_count.zero_()
    layer.dgkv_committed_tokens.zero_()
    layer.dgkv_token_to_group.fill_(-1)
    layer.dgkv_original_position.fill_(-1)
    layer.dgkv_request_valid.fill_(True)
    layer.dgkv_layer_write_mask.zero_()
    layer.dgkv_pending_group_start.fill_(-1)
    layer.dgkv_pending_group_count.zero_()
    layer.dgkv_pending_valid_tokens.zero_()
    layer.dgkv_runtime_counters.zero_()


def _validate_slot_reuse_case(torch: Any, config: H100INT4Config) -> dict[str, Any]:
    """Prove a recycled request slot cannot retain prior committed metadata."""
    capacity = 512
    geometry = diffusion_gemma_layer_geometry(14)
    layer = _layer_state(
        torch,
        layer_index=29,
        length=capacity,
        num_kv_heads=geometry.num_kv_heads,
        head_dim=geometry.head_dim,
    )
    layer.dgkv_rope_cos_sin_cache = torch.from_numpy(_rope_cache(capacity + 8, geometry.head_dim)).cuda()
    payload = torch.empty(
        2,
        capacity // config.block_size,
        config.block_size,
        geometry.num_kv_heads,
        geometry.head_dim // 2,
        dtype=torch.uint8,
        device="cuda",
    )

    def commit(count: int) -> None:
        block_table, slot_mapping = _noncontiguous_mapping(
            capacity=capacity,
            block_size=config.block_size,
            logical_start=0,
            count=count,
        )
        metadata = SimpleNamespace(
            causal=torch.ones(1, dtype=torch.bool, device="cuda"),
            positions=torch.arange(count, dtype=torch.int32, device="cuda"),
            slot_mapping=torch.from_numpy(slot_mapping).cuda(),
            block_table=torch.from_numpy(block_table).cuda(),
        )
        layer.dgkv_pending_valid_tokens.fill_(count)
        key = torch.zeros(
            count, geometry.num_kv_heads, geometry.head_dim, dtype=torch.float16, device="cuda"
        )
        begin_causal_groups(layer, metadata, count)
        layer.dgkv_layer_write_mask.fill_((1 << 29) - 1)
        quantize_store_groups(layer, metadata, key, torch.zeros_like(key), payload, keep_shadow=False)

    commit(256)
    torch.cuda.synchronize()
    if int(layer.dgkv_committed_tokens.item()) != 256:
        raise GPUValidationError("first synthetic request did not commit its canvas")
    _reset_validation_slot(layer)
    commit(17)
    torch.cuda.synchronize()
    if not bool(layer.dgkv_request_valid.item()):
        raise GPUValidationError("reused request slot was invalid")
    if int(layer.dgkv_committed_tokens.item()) != 17 or int(layer.dgkv_group_count.item()) != 1:
        raise GPUValidationError("reused request slot retained committed-prefix state")
    if int(layer.dgkv_group_valid_length[0, 0].item()) != 17:
        raise GPUValidationError("reused request slot retained group metadata")
    return {
        "case": "sequential_slot_reuse",
        "passed": True,
        "first_request_committed_tokens": 256,
        "second_request_committed_tokens": 17,
    }


def _direct_fixture_without_shadow(
    torch: Any,
    config: H100INT4Config,
    *,
    capacity: int | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Create one genuinely committed direct-reader fixture with no F16 shadow."""
    length = 17
    allocation_capacity = length if capacity is None else capacity
    if allocation_capacity < length:
        raise GPUValidationError("DIRECT fixture capacity cannot be smaller than its committed prefix")
    geometry = diffusion_gemma_layer_geometry(14)
    layer = _layer_state(
        torch,
        layer_index=29,
        length=allocation_capacity,
        num_kv_heads=geometry.num_kv_heads,
        head_dim=geometry.head_dim,
        include_shadow=False,
    )
    layer.dgkv_rope_cos_sin_cache = torch.from_numpy(
        _rope_cache(length + 8, geometry.head_dim)
    ).cuda()
    num_blocks = (allocation_capacity + config.block_size - 1) // config.block_size
    payload = torch.zeros(
        2,
        num_blocks,
        config.block_size,
        geometry.num_kv_heads,
        geometry.head_dim // 2,
        dtype=torch.uint8,
        device="cuda",
    )
    block_table, slot_mapping = _noncontiguous_mapping(
        capacity=allocation_capacity,
        block_size=config.block_size,
        logical_start=0,
        count=length,
    )
    metadata = SimpleNamespace(
        causal=torch.ones(1, dtype=torch.bool, device="cuda"),
        positions=torch.arange(length, dtype=torch.int32, device="cuda"),
        seq_lens=torch.tensor([length], dtype=torch.int32, device="cuda"),
        query_start_loc=torch.tensor([0, length], dtype=torch.int32, device="cuda"),
        slot_mapping=torch.from_numpy(slot_mapping).cuda(),
        block_table=torch.from_numpy(block_table).cuda(),
    )
    key = torch.zeros(
        length, geometry.num_kv_heads, geometry.head_dim, dtype=torch.float16, device="cuda"
    )
    layer.dgkv_pending_valid_tokens.fill_(length)
    begin_causal_groups(layer, metadata, length)
    layer.dgkv_layer_write_mask.fill_((1 << 29) - 1)
    quantize_store_groups(layer, metadata, key, torch.zeros_like(key), payload, keep_shadow=False)
    torch.cuda.synchronize()
    if not bool(layer.dgkv_request_valid.item()) or int(layer.dgkv_committed_tokens.item()) != length:
        raise GPUValidationError("direct no-shadow fixture did not commit")
    query = torch.zeros(
        1, geometry.num_query_heads, geometry.head_dim, dtype=torch.float16, device="cuda"
    )
    metadata.positions = torch.tensor([length], dtype=torch.int32, device="cuda")
    metadata.seq_lens = torch.tensor([length + 1], dtype=torch.int32, device="cuda")
    metadata.query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    return layer, metadata, payload, query


def _run_direct_reader(
    torch: Any,
    layer: Any,
    metadata: Any,
    payload: Any,
    query: Any,
    *,
    prefix_len_cpu: int,
) -> None:
    geometry = diffusion_gemma_layer_geometry(14)
    output = torch.empty_like(query)
    lse = torch.empty(geometry.num_query_heads, query.shape[0], dtype=torch.float32, device="cuda")
    direct_prefix_attention(
        layer,
        metadata,
        query,
        payload,
        output,
        lse,
        scale=1.0 / math.sqrt(geometry.head_dim),
        sliding_window=geometry.sliding_window,
        logits_soft_cap=0.0,
        prefix_len_cpu=prefix_len_cpu,
    )


def _validate_direct_mechanism_cases(torch: Any, config: H100INT4Config) -> list[dict[str, Any]]:
    """Compile fault paths and prove the normal packed reader has no hidden F16 route."""
    normal_layer, normal_metadata, normal_payload, normal_query = _direct_fixture_without_shadow(
        torch, config
    )
    if hasattr(normal_layer, "dgkv_f16_shadow"):
        raise GPUValidationError("DIRECT gate fixture allocated an F16 shadow")
    _run_direct_reader(
        torch,
        normal_layer,
        normal_metadata,
        normal_payload,
        normal_query,
        prefix_len_cpu=17,
    )
    torch.cuda.synchronize()
    forbidden_slots = {
        "whole_cache_f16_materializations": 3,
        "whole_cache_f16_bytes": 4,
        "f16_shadow_allocated_bytes": 5,
        "attention_fallbacks": 6,
        "denoiser_persistent_writes": 7,
        "committed_group_rewrites": 8,
        "invalid_nibble_codes": 9,
    }
    counters = normal_layer.dgkv_runtime_counters.cpu().tolist()
    if any(int(counters[slot]) != 0 for slot in forbidden_slots.values()):
        raise GPUValidationError("normal DIRECT reader recorded a prohibited mechanism counter")
    cases = [
        {
            "case": "direct_no_f16_shadow_or_fallback",
            "passed": True,
            "prohibited_counters": {name: int(counters[slot]) for name, slot in forbidden_slots.items()},
        }
    ]

    nibble_layer, nibble_metadata, nibble_payload, nibble_query = _direct_fixture_without_shadow(
        torch, config
    )
    nibble_payload[0, 0, 0, 0, 0] = 8
    _run_direct_reader(
        torch, nibble_layer, nibble_metadata, nibble_payload, nibble_query, prefix_len_cpu=17
    )
    torch.cuda.synchronize()
    if bool(nibble_layer.dgkv_request_valid.item()) or int(nibble_layer.dgkv_runtime_counters[9].item()) <= 0:
        raise GPUValidationError("invalid signed nibble did not fail closed")
    cases.append({"case": "invalid_nibble_fault", "passed": True})

    rewrite_layer, rewrite_metadata, _, _ = _direct_fixture_without_shadow(torch, config)
    rewrite_layer.dgkv_group_count.zero_()
    rewrite_layer.dgkv_committed_tokens.zero_()
    rewrite_layer.dgkv_pending_valid_tokens.fill_(1)
    begin_causal_groups(rewrite_layer, rewrite_metadata, 1)
    torch.cuda.synchronize()
    if bool(rewrite_layer.dgkv_request_valid.item()) or int(rewrite_layer.dgkv_runtime_counters[8].item()) <= 0:
        raise GPUValidationError("committed-group rewrite did not fail closed")
    cases.append({"case": "committed_group_rewrite_fault", "passed": True})

    geometry = diffusion_gemma_layer_geometry(14)
    noncausal_layer = _layer_state(
        torch,
        layer_index=29,
        length=1,
        num_kv_heads=geometry.num_kv_heads,
        head_dim=geometry.head_dim,
        include_shadow=False,
    )
    noncausal_layer.dgkv_pending_group_start.zero_()
    noncausal_layer.dgkv_pending_group_count.fill_(1)
    noncausal_layer.dgkv_pending_valid_tokens.fill_(1)
    noncausal_layer.dgkv_group_state[0, 0] = 1
    noncausal_metadata = SimpleNamespace(
        causal=torch.zeros(1, dtype=torch.bool, device="cuda"),
        positions=torch.zeros(1, dtype=torch.int32, device="cuda"),
        slot_mapping=torch.zeros(1, dtype=torch.int64, device="cuda"),
        block_table=torch.zeros((1, 1), dtype=torch.int32, device="cuda"),
    )
    noncausal_payload = torch.zeros(
        2,
        1,
        config.block_size,
        geometry.num_kv_heads,
        geometry.head_dim // 2,
        dtype=torch.uint8,
        device="cuda",
    )
    before_payload = noncausal_payload.clone()
    key = torch.zeros(
        1, geometry.num_kv_heads, geometry.head_dim, dtype=torch.float16, device="cuda"
    )
    quantize_store_groups(
        noncausal_layer,
        noncausal_metadata,
        key,
        torch.zeros_like(key),
        noncausal_payload,
        keep_shadow=False,
    )
    torch.cuda.synchronize()
    if (
        bool(noncausal_layer.dgkv_request_valid.item())
        or int(noncausal_layer.dgkv_runtime_counters[7].item()) <= 0
        or not bool(torch.equal(before_payload, noncausal_payload))
    ):
        raise GPUValidationError("non-causal persistent-write fault did not fail closed")
    cases.append({"case": "noncausal_persistent_write_fault", "passed": True})

    prefix_layer, prefix_metadata, prefix_payload, prefix_query = _direct_fixture_without_shadow(
        torch,
        config,
        # The actual H100 gate must exercise the configured scheduler bound,
        # not merely the small no-shadow fixture's committed-token length.
        capacity=config.max_model_len,
    )
    try:
        _run_direct_reader(
            torch,
            prefix_layer,
            prefix_metadata,
            prefix_payload,
            prefix_query,
            prefix_len_cpu=config.max_model_len + 1,
        )
    except ValueError:
        pass
    else:
        raise GPUValidationError("out-of-range DIRECT prefix was not rejected before kernel launch")
    cases.append({"case": "prefix_length_prelaunch_fault", "passed": True})
    return cases


def run_gpu_kernel_validation(config: H100INT4Config) -> dict[str, Any]:
    """Compile and compare every required boundary case on one H100."""
    import torch

    if not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) != (9, 0):
        raise GPUValidationError("kernel validation requires one sm_90 H100")
    if str(torch.__version__) != config.torch_version:
        raise GPUValidationError(
            f"expected PyTorch {config.torch_version}; found {torch.__version__}"
        )
    if str(torch.version.cuda) != config.torch_cuda_version:
        raise GPUValidationError(
            f"expected CUDA {config.torch_cuda_version}; found {torch.version.cuda}"
        )
    cases = [
        _validate_case(torch, config, layer_index=layer, length=length)
        for layer in VALIDATION_LAYERS
        for length in VALIDATION_LENGTHS
    ]
    mechanism_cases = [
        _validate_eos_intra_canvas_case(torch, config),
        _validate_slot_reuse_case(torch, config),
    ] + _validate_direct_mechanism_cases(torch, config)
    return {
        "schema_version": 1,
        "stage": "kernels",
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": "9.0",
        "torch_version": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "lengths": list(VALIDATION_LENGTHS),
        "layers": list(VALIDATION_LAYERS),
        "cases": cases,
        "mechanism_cases": mechanism_cases,
        "all_cases_passed": True,
    }
