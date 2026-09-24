"""H100 compilation and numerical gates for the project Triton kernels."""

from __future__ import annotations

import functools
import math
from types import SimpleNamespace
from typing import Any

import numpy as np

from dgkv.int4_runtime.config import H100INT4Config
from dgkv.int4_runtime.layout import (
    diffusion_gemma_layer_geometry,
    prefix_chunk_bounds,
    prefix_chunk_count,
    prefix_rebuild_rows,
    validation_prefix_window,
)
from dgkv.int4_runtime.prefix_attention import (
    PrefixWorkspace,
    allocate_prefix_workspace,
    flash_prefix_attention,
    packed_prefix_attention,
)
from dgkv.int4_runtime.reference import (
    apply_neox_rope,
    dense_attention,
    quantize_kv_group,
    round_to_bfloat16,
)
from dgkv.int4_runtime.triton_kernels import (
    begin_causal_groups,
    direct_prefix_attention,
    materialize_prefix_dense,
    quantize_store_groups,
    rebuild_prefix_chunk,
)
from dgkv.quantization import unpack_int4

# The H100 gate is deliberately non-timed.  It compiles the actual packed
# kernels through the full 20-group / 5,120-token contract before any memory
# or throughput process can run.
VALIDATION_LENGTHS = (1, 15, 16, 17, 255, 256, 257, 1024, 4096, 5120)
VALIDATION_LAYERS = (14, 29)
# Committed prefixes around the 2048-key rebuild chunk and at the PG-19
# lengths, each read at the exact bound and one canvas ahead of it.
REBUILD_BOUNDARY_LENGTHS = (1, 17, 2047, 2048, 2049, 4096, 4864)
CANVAS_TOKENS = 256


class GPUValidationError(RuntimeError):
    """Raised when an H100 kernel differs from the Python reference."""


def _bf16_normal(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Draw activations the way the model presents them: bf16-representable values."""
    return round_to_bfloat16(rng.normal(size=shape).astype(np.float32))


def _to_bf16(torch: Any, values: np.ndarray) -> Any:
    """Move bf16-representable float32 values to the GPU without a rounding step."""
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).cuda().to(torch.bfloat16)


def _from_gpu(tensor: Any) -> np.ndarray:
    return tensor.float().cpu().numpy()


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
    k = np.empty((length, payload.shape[3], head_dim), dtype=np.float32)
    v = np.empty_like(k)
    for group_id, start in enumerate(range(0, length, 256)):
        stop = min(start + 256, length)
        for kind, destination in ((0, k), (1, v)):
            quantized = unpack_int4(packed[kind, start:stop], channels=head_dim)
            destination[start:stop] = round_to_bfloat16(
                quantized.astype(np.float32)
                * scales[kind, group_id].astype(np.float32)[None, :, :]
            )
    return k, v


def _rebuilt_prefix(
    torch: Any,
    layer: Any,
    metadata: Any,
    payload: Any,
    query: Any,
    geometry: Any,
    workspace: PrefixWorkspace,
    *,
    bound: int,
) -> tuple[Any, Any, Any] | None:
    """The timed prefix read exactly as the backend runs it: rebuild, FA4, merge."""
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    metadata.prefix_len_cpu = bound
    metadata.max_query_len = int(query.shape[0])
    scale = 1.0 / math.sqrt(geometry.head_dim)

    def attend(key: Any, value: Any, key_count: Any, max_seqlen_k: int, window: list[int], output: Any) -> Any:
        return flash_prefix_attention(
            flash_attn_varlen_func,
            query,
            key,
            value,
            cu_seqlens_q=metadata.query_start_loc,
            cu_seqlens_k=key_count,
            max_seqlen_q=metadata.max_query_len,
            max_seqlen_k=max_seqlen_k,
            window=window,
            output=output,
            softmax_scale=scale,
            softcap=0.0,
            prefix_causal=workspace.prefix_causal,
        )

    return packed_prefix_attention(
        metadata,
        query,
        geometry.num_kv_heads,
        workspace,
        sliding_window=geometry.sliding_window,
        rebuild=functools.partial(
            rebuild_prefix_chunk, layer, metadata, payload, sliding_window=geometry.sliding_window
        ),
        attend=attend,
        merge=merge_attn_states,
        output=torch.empty_like(query),
    )


def _materialized_prefix(
    torch: Any,
    layer: Any,
    metadata: Any,
    payload: Any,
    query: Any,
    geometry: Any,
    workspace: PrefixWorkspace,
    *,
    length: int,
) -> tuple[Any, Any]:
    """The validation mode's reference: the whole prefix, one FA4 call."""
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

    key = torch.empty(length, geometry.num_kv_heads, geometry.head_dim, dtype=query.dtype, device="cuda")
    value = torch.empty_like(key)
    materialize_prefix_dense(layer, metadata, payload, key, value, prefix_len=length)
    output = torch.empty_like(query)
    lse = flash_prefix_attention(
        flash_attn_varlen_func,
        query,
        key,
        value,
        cu_seqlens_q=metadata.query_start_loc,
        cu_seqlens_k=torch.tensor([0, length], dtype=torch.int32, device="cuda"),
        max_seqlen_q=int(query.shape[0]),
        max_seqlen_k=length,
        window=validation_prefix_window(geometry.sliding_window, int(query.shape[0])),
        output=output,
        softmax_scale=1.0 / math.sqrt(geometry.head_dim),
        softcap=0.0,
        prefix_causal=workspace.prefix_causal,
    )
    return output, lse


def _check_rebuilt_rows(
    torch: Any,
    config: H100INT4Config,
    layer: Any,
    metadata: Any,
    payload: Any,
    workspace: PrefixWorkspace,
    geometry: Any,
    key_post: np.ndarray,
    value_dequant: np.ndarray,
) -> tuple[float, float, int]:
    """Rebuild every chunk into a NaN-poisoned workspace and read it back.

    Each chunk must equal the NumPy oracle's rows the layout assigns it, and
    every workspace row past it must be zero: FlashAttention-4 reads past
    the key length, so no row may keep another chunk's or layer's values.
    """
    length = int(layer.dgkv_committed_tokens.item())
    chunks = prefix_chunk_count(int(metadata.prefix_len_cpu), geometry.sliding_window)
    bounds = prefix_chunk_bounds(length, int(metadata.positions[0].item()), chunks, geometry.sliding_window)
    key, value = workspace.views(
        prefix_rebuild_rows(geometry.sliding_window), geometry.num_kv_heads, geometry.head_dim
    )
    key_error = value_error = 0.0
    for index, (begin, end) in enumerate(bounds):
        workspace.key.fill_(float("nan"))
        workspace.value.fill_(float("nan"))
        rebuild_prefix_chunk(
            layer,
            metadata,
            payload,
            key,
            value,
            workspace.key_count,
            chunk_index=index,
            num_chunks=chunks,
            sliding_window=geometry.sliding_window,
        )
        torch.cuda.synchronize()
        count = end - begin
        if workspace.key_count.cpu().tolist() != [0, count]:
            raise GPUValidationError(f"chunk {index} reported {workspace.key_count.tolist()} keys, not {count}")
        rebuilt_key = _from_gpu(key[:count])
        rebuilt_value = _from_gpu(value[:count])
        np.testing.assert_allclose(
            rebuilt_key, key_post[begin:end], rtol=config.dequant_rtol, atol=config.dequant_atol
        )
        np.testing.assert_array_equal(rebuilt_value, value_dequant[begin:end])
        if not bool((key[count:] == 0).all()) or not bool((value[count:] == 0).all()):
            raise GPUValidationError(f"chunk {index} left workspace rows past its keys unwritten")
        key_error = max(key_error, float(np.max(np.abs(rebuilt_key - key_post[begin:end]), initial=0.0)))
        value_error = max(value_error, float(np.max(np.abs(rebuilt_value - value_dequant[begin:end]), initial=0.0)))
    if not bool(layer.dgkv_request_valid.item()):
        raise GPUValidationError("the prefix rebuild invalidated a valid request")
    return key_error, value_error, chunks


def _committed_fixture(
    torch: Any,
    config: H100INT4Config,
    *,
    layer_index: int,
    length: int,
    queries: int,
    rng: np.random.Generator,
) -> tuple[Any, Any, Any, Any, Any]:
    """Commit ``length`` random tokens into a ``max_model_len`` cache.

    The payload is laid out as vLLM lays out the paged cache, with
    non-contiguous pages, and ``queries`` query tokens follow the prefix.
    """
    geometry = diffusion_gemma_layer_geometry(layer_index)
    capacity = config.max_model_len
    layer = _layer_state(
        torch,
        layer_index=29,
        length=capacity,
        num_kv_heads=geometry.num_kv_heads,
        head_dim=geometry.head_dim,
    )
    layer.dgkv_rope_cos_sin_cache = torch.from_numpy(
        _rope_cache(capacity + queries + 8, geometry.head_dim)
    ).cuda()
    num_blocks = (capacity + config.block_size - 1) // config.block_size
    # vLLM stores each page as [block, kind, token, head, pair] behind the
    # logical (kind, block, ...) view: DGKVInt4Backend.get_kv_cache_stride_order.
    payload = torch.zeros(
        num_blocks,
        2,
        config.block_size,
        geometry.num_kv_heads,
        geometry.head_dim // 2,
        dtype=torch.uint8,
        device="cuda",
    ).permute(1, 0, 2, 3, 4)
    block_table, slot_mapping = _noncontiguous_mapping(
        capacity=capacity, block_size=config.block_size, logical_start=0, count=length
    )
    metadata = SimpleNamespace(
        causal=torch.ones(1, dtype=torch.int32, device="cuda"),
        positions=torch.arange(length, dtype=torch.int64, device="cuda"),
        seq_lens=torch.tensor([length], dtype=torch.int32, device="cuda"),
        query_start_loc=torch.tensor([0, length], dtype=torch.int32, device="cuda"),
        slot_mapping=torch.from_numpy(slot_mapping).cuda(),
        block_table=torch.from_numpy(block_table).cuda(),
    )
    shape = (length, geometry.num_kv_heads, geometry.head_dim)
    layer.dgkv_pending_valid_tokens.fill_(length)
    begin_causal_groups(layer, metadata, length)
    layer.dgkv_layer_write_mask.fill_((1 << 29) - 1)
    quantize_store_groups(
        layer,
        metadata,
        _to_bf16(torch, _bf16_normal(rng, shape)),
        _to_bf16(torch, _bf16_normal(rng, shape)),
        payload,
    )
    torch.cuda.synchronize()
    if not bool(layer.dgkv_request_valid.item()) or int(layer.dgkv_committed_tokens.item()) != length:
        raise GPUValidationError(f"the writer did not commit {length} tokens")
    query = _to_bf16(torch, _bf16_normal(rng, (queries, geometry.num_query_heads, geometry.head_dim)))
    metadata.positions = torch.arange(length, length + queries, dtype=torch.int64, device="cuda")
    metadata.seq_lens = torch.tensor([length + queries], dtype=torch.int32, device="cuda")
    metadata.query_start_loc = torch.tensor([0, queries], dtype=torch.int32, device="cuda")
    metadata.max_query_len = queries
    metadata.prefix_len_cpu = length
    return layer, metadata, payload, query, geometry


def _validate_case(
    torch: Any,
    config: H100INT4Config,
    *,
    layer_index: int,
    length: int,
    workspace: PrefixWorkspace,
) -> dict[str, Any]:
    geometry = diffusion_gemma_layer_geometry(layer_index)
    rng = np.random.default_rng(config.seed + layer_index * 10_000 + length)
    key = _bf16_normal(rng, (length, geometry.num_kv_heads, geometry.head_dim))
    value = _bf16_normal(rng, key.shape)
    key_gpu = _to_bf16(torch, key)
    value_gpu = _to_bf16(torch, value)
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
        causal=torch.ones(1, dtype=torch.int32, device="cuda"),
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
    )
    if layer_index != 29:
        layer.dgkv_layer_index = 29
        quantize_store_groups(
            layer,
            metadata,
            key_gpu,
            value_gpu,
            payload_gpu,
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

    key_dequant, value_dequant = _extract_dequantized(
        payload,
        scales,
        length=length,
        block_size=config.block_size,
        head_dim=geometry.head_dim,
        block_table=block_table,
    )
    key_post = round_to_bfloat16(
        apply_neox_rope(
            key_dequant,
            np.arange(length, dtype=np.int32),
            rope,
        )
    )
    key_materialized = torch.empty_like(key_gpu)
    value_materialized = torch.empty_like(value_gpu)
    materialize_prefix_dense(
        layer,
        metadata,
        payload_gpu,
        key_materialized,
        value_materialized,
        prefix_len=length,
    )
    torch.cuda.synchronize()
    key_materialized_cpu = _from_gpu(key_materialized)
    value_materialized_cpu = _from_gpu(value_materialized)
    # The rotated key may differ from NumPy by one bf16 ulp where the GPU fuses
    # a multiply-add before rounding; the unrotated value must match exactly.
    np.testing.assert_allclose(
        key_materialized_cpu,
        key_post,
        rtol=config.dequant_rtol,
        atol=config.dequant_atol,
    )
    np.testing.assert_array_equal(value_materialized_cpu, value_dequant)
    key_reconstruction_error = key_dequant - key
    value_reconstruction_error = value_dequant - value

    query_count = min(3, length)
    query = _bf16_normal(rng, (query_count, geometry.num_query_heads, geometry.head_dim))
    query_positions = np.arange(length, length + query_count, dtype=np.int32)
    metadata.positions = torch.from_numpy(query_positions).cuda()
    metadata.seq_lens = torch.tensor([length + query_count], dtype=torch.int32, device="cuda")
    metadata.query_start_loc = torch.tensor([0, query_count], dtype=torch.int32, device="cuda")
    query_gpu = _to_bf16(torch, query)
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
    actual_output = _from_gpu(direct_output)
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

    # The timed path against the same oracle: every rebuilt row, then the
    # attention FA4 computes over the rebuilt chunks.
    metadata.prefix_len_cpu = length
    metadata.max_query_len = query_count
    rebuilt_key_error, rebuilt_value_error, rebuilt_chunks = _check_rebuilt_rows(
        torch, config, layer, metadata, payload_gpu, workspace, geometry, key_post, value_dequant
    )
    rebuilt = _rebuilt_prefix(
        torch, layer, metadata, payload_gpu, query_gpu, geometry, workspace, bound=length
    )
    torch.cuda.synchronize()
    if rebuilt is None or not bool(layer.dgkv_request_valid.item()):
        raise GPUValidationError("the rebuilt prefix path did not read a valid committed prefix")
    rebuilt_output = _from_gpu(rebuilt[0])
    rebuilt_lse = rebuilt[1].cpu().numpy().T
    np.testing.assert_allclose(
        rebuilt_output,
        expected_output,
        rtol=config.direct_attention_rtol,
        atol=config.direct_attention_atol,
    )
    rebuilt_lse_error = float(np.max(np.abs(rebuilt_lse - expected_lse)))
    if rebuilt_lse_error > config.lse_max_abs_error:
        raise GPUValidationError(
            f"layer {layer_index} length {length} rebuilt LSE error {rebuilt_lse_error} "
            "exceeds tolerance"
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
            np.max(np.abs(key_materialized_cpu - key_post))
        ),
        "materialized_value_max_abs_error": float(
            np.max(np.abs(value_materialized_cpu - value_dequant))
        ),
        "rebuilt_key_max_abs_error": rebuilt_key_error,
        "rebuilt_value_max_abs_error": rebuilt_value_error,
        "rebuilt_attention_max_abs_error": float(
            np.max(np.abs(rebuilt_output - expected_output))
        ),
        "rebuilt_lse_max_abs_error": rebuilt_lse_error,
        "rebuilt_prefix_chunks": rebuilt_chunks,
        "payload_and_scales_bit_identical": True,
        "complete_cache_dense_materialization_checked": True,
        "direct_packed_attention_checked": True,
        "rebuilt_prefix_attention_checked": True,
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
        causal=torch.ones(1, dtype=torch.int32, device="cuda"),
        positions=torch.arange(
            prompt_tokens, prompt_tokens + eos_valid_tokens, dtype=torch.int32, device="cuda"
        ),
        slot_mapping=torch.from_numpy(slot_mapping).cuda(),
        block_table=torch.from_numpy(block_table).cuda(),
    )
    key = torch.zeros(
        eos_valid_tokens, geometry.num_kv_heads, geometry.head_dim, dtype=torch.bfloat16, device="cuda"
    )
    value = torch.zeros_like(key)
    begin_causal_groups(layer, metadata, eos_valid_tokens)
    layer.dgkv_layer_write_mask.fill_((1 << 29) - 1)
    quantize_store_groups(layer, metadata, key, value, payload)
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
            causal=torch.ones(1, dtype=torch.int32, device="cuda"),
            positions=torch.arange(count, dtype=torch.int32, device="cuda"),
            slot_mapping=torch.from_numpy(slot_mapping).cuda(),
            block_table=torch.from_numpy(block_table).cuda(),
        )
        layer.dgkv_pending_valid_tokens.fill_(count)
        key = torch.zeros(
            count, geometry.num_kv_heads, geometry.head_dim, dtype=torch.bfloat16, device="cuda"
        )
        begin_causal_groups(layer, metadata, count)
        layer.dgkv_layer_write_mask.fill_((1 << 29) - 1)
        quantize_store_groups(layer, metadata, key, torch.zeros_like(key), payload)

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
        causal=torch.ones(1, dtype=torch.int32, device="cuda"),
        positions=torch.arange(length, dtype=torch.int32, device="cuda"),
        seq_lens=torch.tensor([length], dtype=torch.int32, device="cuda"),
        query_start_loc=torch.tensor([0, length], dtype=torch.int32, device="cuda"),
        slot_mapping=torch.from_numpy(slot_mapping).cuda(),
        block_table=torch.from_numpy(block_table).cuda(),
    )
    key = torch.zeros(
        length, geometry.num_kv_heads, geometry.head_dim, dtype=torch.bfloat16, device="cuda"
    )
    layer.dgkv_pending_valid_tokens.fill_(length)
    begin_causal_groups(layer, metadata, length)
    layer.dgkv_layer_write_mask.fill_((1 << 29) - 1)
    quantize_store_groups(layer, metadata, key, torch.zeros_like(key), payload)
    torch.cuda.synchronize()
    if not bool(layer.dgkv_request_valid.item()) or int(layer.dgkv_committed_tokens.item()) != length:
        raise GPUValidationError("direct no-shadow fixture did not commit")
    query = torch.zeros(
        1, geometry.num_query_heads, geometry.head_dim, dtype=torch.bfloat16, device="cuda"
    )
    metadata.positions = torch.tensor([length], dtype=torch.int32, device="cuda")
    metadata.seq_lens = torch.tensor([length + 1], dtype=torch.int32, device="cuda")
    metadata.query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    return layer, metadata, payload, query


def _run_rebuilt_prefix(
    torch: Any,
    layer: Any,
    metadata: Any,
    payload: Any,
    query: Any,
    workspace: PrefixWorkspace,
    *,
    prefix_len_cpu: int,
) -> tuple[Any, Any, Any] | None:
    geometry = diffusion_gemma_layer_geometry(14)
    return _rebuilt_prefix(
        torch, layer, metadata, payload, query, geometry, workspace, bound=prefix_len_cpu
    )


def _validate_direct_mechanism_cases(
    torch: Any, config: H100INT4Config, workspace: PrefixWorkspace
) -> list[dict[str, Any]]:
    """Compile fault paths and prove the timed prefix read has no hidden F16 route."""
    normal_layer, normal_metadata, normal_payload, normal_query = _direct_fixture_without_shadow(
        torch, config
    )
    if hasattr(normal_layer, "dgkv_f16_shadow"):
        raise GPUValidationError("DIRECT gate fixture allocated an F16 shadow")
    _run_rebuilt_prefix(
        torch,
        normal_layer,
        normal_metadata,
        normal_payload,
        normal_query,
        workspace,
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
            # The only dense K/V state: one fixed staging workspace per device.
            "rebuild_workspace_bytes": workspace.nbytes,
        }
    ]

    nibble_layer, nibble_metadata, nibble_payload, nibble_query = _direct_fixture_without_shadow(
        torch, config
    )
    nibble_payload[0, 0, 0, 0, 0] = 8
    nibble_output = _run_rebuilt_prefix(
        torch,
        nibble_layer,
        nibble_metadata,
        nibble_payload,
        nibble_query,
        workspace,
        prefix_len_cpu=17,
    )
    torch.cuda.synchronize()
    if bool(nibble_layer.dgkv_request_valid.item()) or int(nibble_layer.dgkv_runtime_counters[9].item()) <= 0:
        raise GPUValidationError("invalid signed nibble did not fail closed")
    # The corrupted byte is in physical block 0, offset 0, KV head 0.  Its row
    # must hold a zero key and a NaN value: FA4 drops a split whose softmax
    # sum is NaN, so a NaN key would vanish instead of poisoning the output.
    geometry = diffusion_gemma_layer_geometry(14)
    poisoned_token = int((nibble_metadata.block_table[0] == 0).nonzero()[0].item()) * config.block_size
    rebuilt_key, rebuilt_value = workspace.views(
        prefix_rebuild_rows(geometry.sliding_window), geometry.num_kv_heads, geometry.head_dim
    )
    if not bool(torch.isnan(rebuilt_value[poisoned_token, 0].float()).all()) or bool(
        rebuilt_key[poisoned_token, 0].any()
    ):
        raise GPUValidationError("invalid signed nibble did not rebuild a zero key and a NaN value")
    if nibble_output is None or bool(torch.isfinite(nibble_output[0]).all()):
        raise GPUValidationError("invalid signed nibble left the prefix attention finite")
    cases.append({"case": "invalid_nibble_fault", "passed": True, "poisoned_token": poisoned_token})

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
    )
    noncausal_layer.dgkv_pending_group_start.zero_()
    noncausal_layer.dgkv_pending_group_count.fill_(1)
    noncausal_layer.dgkv_pending_valid_tokens.fill_(1)
    noncausal_layer.dgkv_group_state[0, 0] = 1
    noncausal_metadata = SimpleNamespace(
        causal=torch.zeros(1, dtype=torch.int32, device="cuda"),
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
        1, geometry.num_kv_heads, geometry.head_dim, dtype=torch.bfloat16, device="cuda"
    )
    quantize_store_groups(
        noncausal_layer,
        noncausal_metadata,
        key,
        torch.zeros_like(key),
        noncausal_payload,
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
        _run_rebuilt_prefix(
            torch,
            prefix_layer,
            prefix_metadata,
            prefix_payload,
            prefix_query,
            workspace,
            prefix_len_cpu=config.max_model_len + 1,
        )
    except ValueError:
        pass
    else:
        raise GPUValidationError("out-of-range DIRECT prefix was not rejected before kernel launch")
    cases.append({"case": "prefix_length_prelaunch_fault", "passed": True})
    cases.extend(_validate_rebuilt_prefix_cases(torch, config, workspace))
    return cases


def _validate_rebuilt_prefix_cases(
    torch: Any, config: H100INT4Config, workspace: PrefixWorkspace
) -> list[dict[str, Any]]:
    """The rebuilt prefix read at its chunk boundaries and its edges."""
    rng = np.random.default_rng(config.seed + 77)
    boundary_rows = []
    for layer_index in VALIDATION_LAYERS:
        for length in REBUILD_BOUNDARY_LENGTHS:
            layer, metadata, payload, query, geometry = _committed_fixture(
                torch, config, layer_index=layer_index, length=length, queries=CANVAS_TOKENS, rng=rng
            )
            reference, reference_lse = _materialized_prefix(
                torch, layer, metadata, payload, query, geometry, workspace, length=length
            )
            for bound in sorted({length, min(length + CANVAS_TOKENS, config.max_model_len)}):
                rebuilt = _rebuilt_prefix(
                    torch, layer, metadata, payload, query, geometry, workspace, bound=bound
                )
                torch.cuda.synchronize()
                if rebuilt is None or not bool(layer.dgkv_request_valid.item()):
                    raise GPUValidationError(f"layer {layer_index} length {length} bound {bound} failed")
                error = (rebuilt[0].float() - reference.float()).abs()
                tolerance = config.direct_attention_atol + config.direct_attention_rtol * reference.float().abs()
                lse_error = float((rebuilt[1] - reference_lse).abs().max())
                row = {
                    "layer": layer_index,
                    "prefix_tokens": length,
                    "scheduler_bound": bound,
                    "chunks": prefix_chunk_count(bound, geometry.sliding_window),
                    "output_max_abs_error": float(error.max()),
                    "output_violations": int((error > tolerance).sum()),
                    "lse_max_abs_error": lse_error,
                }
                if row["output_violations"] or lse_error > config.lse_max_abs_error:
                    raise GPUValidationError(f"rebuilt prefix differs from the materialized reference: {row}")
                boundary_rows.append(row)
    cases: list[dict[str, Any]] = [
        {"case": "rebuilt_prefix_boundaries", "passed": True, "comparisons": boundary_rows}
    ]

    # Every call rewrites every row it may read: a NaN-poisoned workspace and
    # a zeroed one give bitwise-identical, finite results.
    layer, metadata, payload, query, geometry = _committed_fixture(
        torch, config, layer_index=29, length=4096, queries=CANVAS_TOKENS, rng=rng
    )
    results = []
    for fill in (0.0, float("nan")):
        workspace.key.fill_(fill)
        workspace.value.fill_(fill)
        rebuilt = _rebuilt_prefix(
            torch, layer, metadata, payload, query, geometry, workspace, bound=4096 + CANVAS_TOKENS
        )
        results.append((rebuilt[0].clone(), rebuilt[1].clone()))
    torch.cuda.synchronize()
    if not (
        bool(torch.isfinite(results[1][0]).all())
        and bool(torch.equal(results[0][0], results[1][0]))
        and bool(torch.equal(results[0][1], results[1][1]))
    ):
        raise GPUValidationError("the rebuilt prefix read a workspace row it did not write")
    workspace.key.zero_()
    workspace.value.zero_()
    cases.append({"case": "rebuilt_workspace_rewritten_every_call", "passed": True})

    # FlashAttention-4 over no keys: zeros and a -inf LSE, which merges away.
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

    empty_output = torch.full_like(query, float("nan"))
    key, value = workspace.views(prefix_rebuild_rows(None), geometry.num_kv_heads, geometry.head_dim)
    empty_lse = flash_prefix_attention(
        flash_attn_varlen_func,
        query,
        key,
        value,
        cu_seqlens_q=metadata.query_start_loc,
        cu_seqlens_k=torch.zeros(2, dtype=torch.int32, device="cuda"),
        max_seqlen_q=CANVAS_TOKENS,
        max_seqlen_k=prefix_rebuild_rows(None),
        window=[-1, -1],
        output=empty_output,
        softmax_scale=1.0 / math.sqrt(geometry.head_dim),
        softcap=0.0,
        prefix_causal=workspace.prefix_causal,
    )
    torch.cuda.synchronize()
    if not bool((empty_output == 0).all()) or not bool((empty_lse == float("-inf")).all()):
        raise GPUValidationError("FA4 over an empty key range did not return zeros and a -inf LSE")
    cases.append({"case": "fa4_zero_length_chunk", "passed": True})

    # Chunks must end where the queries begin, or the window alignment and the
    # key set are wrong: the request fails closed with NaN attention.
    layer, metadata, payload, query, geometry = _committed_fixture(
        torch, config, layer_index=14, length=300, queries=8, rng=rng
    )
    metadata.positions = torch.arange(301, 309, dtype=torch.int64, device="cuda")
    misplaced = _rebuilt_prefix(torch, layer, metadata, payload, query, geometry, workspace, bound=300)
    torch.cuda.synchronize()
    if bool(layer.dgkv_request_valid.item()) or misplaced is None or bool(
        torch.isfinite(misplaced[0]).all()
    ):
        raise GPUValidationError("queries that do not follow the prefix did not fail closed")
    # Every program finds a placement fault itself, so every row is poisoned.
    rebuilt_key, rebuilt_value = workspace.views(
        prefix_rebuild_rows(geometry.sliding_window), geometry.num_kv_heads, geometry.head_dim
    )
    if not bool(torch.isnan(rebuilt_value[:300].float()).all()) or bool(rebuilt_key[:300].any()):
        raise GPUValidationError("a placement fault left a rebuilt row unpoisoned")
    cases.append({"case": "rebuilt_prefix_placement_fault", "passed": True})
    cases.append(_after_eos_step_case(torch, config, workspace, rng))

    cases.append(
        {
            "case": "rebuilt_prefix_invalid_code_reaches_output",
            "passed": True,
            "comparisons": [
                # Inside a trimmed sliding window, and in the first of two
                # global chunks, so the NaN also crosses a chunk merge.
                _invalid_code_reaches_output(
                    torch, config, workspace, layer_index=14, length=1500, token=1200, rng=rng
                ),
                _invalid_code_reaches_output(
                    torch, config, workspace, layer_index=29, length=3000, token=700, rng=rng
                ),
            ],
        }
    )

    # Too few chunks for the committed keys: the request fails closed, and
    # FlashAttention is never told to read past the workspace.
    layer, metadata, payload, _, geometry = _committed_fixture(
        torch, config, layer_index=29, length=3000, queries=8, rng=rng
    )
    rows = prefix_rebuild_rows(geometry.sliding_window)
    rebuilt_key, rebuilt_value = workspace.views(rows, geometry.num_kv_heads, geometry.head_dim)
    rebuild_prefix_chunk(
        layer,
        metadata,
        payload,
        rebuilt_key,
        rebuilt_value,
        workspace.key_count,
        chunk_index=0,
        num_chunks=1,
        sliding_window=geometry.sliding_window,
    )
    torch.cuda.synchronize()
    key_count = workspace.key_count.cpu().tolist()
    if (
        bool(layer.dgkv_request_valid.item())
        or key_count != [0, rows]
        or not bool(torch.isnan(rebuilt_value.float()).all())
    ):
        raise GPUValidationError(f"too few chunks did not fail closed within the workspace: {key_count}")
    cases.append({"case": "rebuilt_prefix_too_few_chunks_fault", "passed": True, "key_count": key_count})
    return cases


def _after_eos_step_case(
    torch: Any, config: H100INT4Config, workspace: PrefixWorkspace, rng: np.random.Generator
) -> dict[str, Any]:
    """vLLM's step after an EOS-truncated canvas is no fault; a lookalike is.

    vLLM schedules the next canvas's first denoise step before it learns that
    the canvas just committed stopped at EOS, so the step's queries start one
    canvas after the truncated canvas began.  Every INT4 GSM8K and HumanEval
    request of smoke run h100-fp8-int4-smoke-20260922T102120230213Z was
    invalidated there (diagnostics/quality-invalidation-20260922T105628Z).
    """
    prompt, eos_valid = 1500, 42
    layer, metadata, payload, query, geometry = _committed_fixture(
        torch, config, layer_index=14, length=prompt, queries=CANVAS_TOKENS, rng=rng
    )
    block_table, slot_mapping = _noncontiguous_mapping(
        capacity=config.max_model_len,
        block_size=config.block_size,
        logical_start=prompt,
        count=eos_valid,
    )
    canvas = SimpleNamespace(
        causal=torch.ones(1, dtype=torch.int32, device="cuda"),
        positions=torch.arange(prompt, prompt + eos_valid, dtype=torch.int64, device="cuda"),
        seq_lens=torch.tensor([prompt + eos_valid], dtype=torch.int32, device="cuda"),
        query_start_loc=torch.tensor([0, eos_valid], dtype=torch.int32, device="cuda"),
        slot_mapping=torch.from_numpy(slot_mapping).cuda(),
        block_table=torch.from_numpy(block_table).cuda(),
    )
    shape = (eos_valid, geometry.num_kv_heads, geometry.head_dim)
    layer.dgkv_pending_valid_tokens.fill_(eos_valid)
    begin_causal_groups(layer, canvas, eos_valid)
    layer.dgkv_layer_write_mask.fill_((1 << 29) - 1)
    quantize_store_groups(
        layer, canvas, _to_bf16(torch, _bf16_normal(rng, shape)), _to_bf16(torch, _bf16_normal(rng, shape)), payload
    )
    torch.cuda.synchronize()
    committed = prompt + eos_valid
    if not bool(layer.dgkv_request_valid.item()) or int(layer.dgkv_committed_tokens.item()) != committed:
        raise GPUValidationError("the EOS-truncated canvas did not commit")

    def attend(first_query: int) -> tuple[bool, Any, Any]:
        layer.dgkv_request_valid.fill_(True)
        metadata.positions = torch.arange(
            first_query, first_query + CANVAS_TOKENS, dtype=torch.int64, device="cuda"
        )
        rebuilt = _rebuilt_prefix(
            torch, layer, metadata, payload, query, geometry, workspace, bound=first_query
        )
        torch.cuda.synchronize()
        if rebuilt is None:
            raise GPUValidationError(f"queries at {first_query} attended no prefix")
        return bool(layer.dgkv_request_valid.item()), rebuilt[0].clone(), rebuilt[1].clone()

    follows_valid, follows_output, follows_lse = attend(committed)
    after_valid, after_output, after_lse = attend(prompt + CANVAS_TOKENS)
    lookalike_valid, lookalike_output, _ = attend(prompt + CANVAS_TOKENS + 1)
    if not follows_valid or not after_valid:
        raise GPUValidationError("the step after an EOS-truncated canvas invalidated the request")
    if not (torch.equal(after_output, follows_output) and torch.equal(after_lse, follows_lse)):
        raise GPUValidationError("the step after an EOS-truncated canvas read another prefix")
    if lookalike_valid or bool(torch.isfinite(lookalike_output).all()):
        raise GPUValidationError("queries one position past the next canvas did not fail closed")
    return {
        "case": "rebuilt_prefix_after_eos_step",
        "passed": True,
        "committed_tokens": committed,
        "next_canvas_first_query": prompt + CANVAS_TOKENS,
    }


def _invalid_code_reaches_output(
    torch: Any,
    config: H100INT4Config,
    workspace: PrefixWorkspace,
    *,
    layer_index: int,
    length: int,
    token: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Corrupt one committed key at the canvas shape and follow it to the layer output.

    FlashAttention-4 splits the keys at this shape, which is where a NaN key
    vanished; the value must survive the chunk merges and the final merge
    with the current canvas.
    """
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    layer, metadata, payload, query, geometry = _committed_fixture(
        torch, config, layer_index=layer_index, length=length, queries=CANVAS_TOKENS, rng=rng
    )
    block = int(metadata.block_table[0, token // config.block_size].item())
    offset = token % config.block_size
    byte = int(payload[0, block, offset, 0, 0].item())
    payload[0, block, offset, 0, 0] = (byte & 0xF0) | 0x08
    bound = min(length + CANVAS_TOKENS, config.max_model_len)
    rebuilt = _rebuilt_prefix(torch, layer, metadata, payload, query, geometry, workspace, bound=bound)
    if rebuilt is None:
        raise GPUValidationError(f"layer {layer_index} attended no prefix of {length} keys")
    current = _to_bf16(torch, _bf16_normal(rng, tuple(query.shape)))
    current_lse = torch.full(
        (geometry.num_query_heads, CANVAS_TOKENS), 4.0, dtype=torch.float32, device="cuda"
    )
    merged = torch.empty_like(query)
    merge_attn_states(merged, rebuilt[0], rebuilt[1], current, current_lse)
    torch.cuda.synchronize()
    row = {
        "layer": layer_index,
        "prefix_tokens": length,
        "scheduler_bound": bound,
        "chunks": prefix_chunk_count(bound, geometry.sliding_window),
        "corrupted_token": token,
        "request_valid": bool(layer.dgkv_request_valid.item()),
        "invalid_nibble_codes": int(layer.dgkv_runtime_counters[9].item()),
        "nonfinite_prefix_outputs": int((~torch.isfinite(rebuilt[0].float())).sum()),
        "nonfinite_merged_outputs": int((~torch.isfinite(merged.float())).sum()),
    }
    if (
        row["request_valid"]
        or row["invalid_nibble_codes"] <= 0
        or not row["nonfinite_prefix_outputs"]
        or not row["nonfinite_merged_outputs"]
    ):
        raise GPUValidationError(f"an invalid code did not reach the attention output: {row}")
    return row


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
    workspace = allocate_prefix_workspace(torch, "cuda", torch.bfloat16)
    cases = [
        _validate_case(torch, config, layer_index=layer, length=length, workspace=workspace)
        for layer in VALIDATION_LAYERS
        for length in VALIDATION_LENGTHS
    ]
    mechanism_cases = [
        _validate_eos_intra_canvas_case(torch, config),
        _validate_slot_reuse_case(torch, config),
    ] + _validate_direct_mechanism_cases(torch, config, workspace)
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
