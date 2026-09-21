"""Run the project Triton kernels on CPU against the NumPy oracle.

``TRITON_INTERPRET=1`` executes the real kernels without a GPU, which catches
indexing, masking, window, and online-softmax defects before any pod time is
spent.  Stage ``03-kernel-validation`` remains the authority on the H100.

Two interpreter quirks shape this harness (Triton 3.8.0):

* ``tl.dot`` returns garbage for bfloat16 inputs, so the tiled direct reader's
  arithmetic is compared in float16.  The kernels take their rounding dtype
  from the output buffer, so the same code path runs in both dtypes.
* float32 to bfloat16 conversion truncates instead of rounding to nearest
  even.  The expectations below emulate that; ``reference.round_to_bfloat16``
  implements the GPU behaviour and stays unchanged.

Needs torch and triton, which the CPU dev environment does not install:

    uv venv .venv-kernels && VIRTUAL_ENV=.venv-kernels uv pip install \
        torch --index-url https://download.pytorch.org/whl/cpu
    VIRTUAL_ENV=.venv-kernels uv pip install triton numpy
    ./.venv-kernels/bin/python scripts/check_triton_kernels_cpu.py
"""

from __future__ import annotations

import math
import os
import sys
import types
from pathlib import Path

os.environ["TRITON_INTERPRET"] = "1"
import numpy as np  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

fake = types.ModuleType("vllm")
fake_tu = types.ModuleType("vllm.triton_utils")
fake_tu.tl, fake_tu.triton = tl, triton
fake.triton_utils = fake_tu
sys.modules["vllm"], sys.modules["vllm.triton_utils"] = fake, fake_tu
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dgkv.int4_runtime import triton_kernels as K  # noqa: E402
from dgkv.int4_runtime.reference import (  # noqa: E402
    apply_neox_rope,
    dense_attention,
    quantize_kv_group,
)
from dgkv.quantization import unpack_int4  # noqa: E402


def round_to_bfloat16(values: np.ndarray) -> np.ndarray:
    """Truncate to bfloat16 as Triton's *interpreter* does.

    The GPU and PyTorch round to nearest even; the interpreter clears the low
    16 bits.  The repository's NumPy oracle implements the GPU behaviour, so
    this CPU harness emulates the interpreter instead and keeps tolerances
    tight enough to catch indexing, masking, and window defects.
    """
    source = np.ascontiguousarray(values, dtype=np.float32)
    bits = source.view(np.uint32) & np.uint32(0xFFFF0000)
    return np.where(np.isnan(source), source, bits.view(np.float32)).astype(np.float32)

BLOCK = 16


def quantize_dtype(values: np.ndarray, dtype: torch.dtype) -> np.ndarray:
    """Emulate what the interpreter stores for this activation dtype."""
    if dtype is torch.bfloat16:
        return round_to_bfloat16(values)
    return np.ascontiguousarray(values, dtype=np.float32).astype(np.float16).astype(np.float32)


def rope_cache(max_position: int, head_dim: int) -> np.ndarray:
    half = head_dim // 2
    positions = np.arange(max_position, dtype=np.float32)[:, None]
    frequencies = np.power(
        np.float32(10000.0), -np.arange(half, dtype=np.float32)[None, :] / np.float32(half)
    )
    angles = positions * frequencies
    return np.concatenate((np.cos(angles), np.sin(angles)), axis=1).astype(np.float32)


def to_gpu(values: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).to(dtype)


def layer_state(length: int, num_kv_heads: int, head_dim: int, rope: np.ndarray) -> object:
    max_groups = (length + 255) // 256
    return types.SimpleNamespace(
        dgkv_layer_index=29,
        dgkv_request_slots=torch.zeros(1, dtype=torch.int32),
        dgkv_group_start=torch.full((1, max_groups), -1, dtype=torch.int32),
        dgkv_group_valid_length=torch.zeros((1, max_groups), dtype=torch.int32),
        dgkv_group_state=torch.zeros((1, max_groups), dtype=torch.uint8),
        dgkv_group_count=torch.zeros(1, dtype=torch.int32),
        dgkv_committed_tokens=torch.zeros(1, dtype=torch.int32),
        dgkv_token_to_group=torch.full((1, length), -1, dtype=torch.int32),
        dgkv_original_position=torch.full((1, length), -1, dtype=torch.int32),
        dgkv_request_valid=torch.ones(1, dtype=torch.bool),
        dgkv_layer_write_mask=torch.zeros((1, max_groups), dtype=torch.int32),
        dgkv_pending_group_start=torch.full((1,), -1, dtype=torch.int32),
        dgkv_pending_group_count=torch.zeros(1, dtype=torch.int32),
        dgkv_pending_valid_tokens=torch.full((1,), length, dtype=torch.int32),
        dgkv_scale_bank=torch.empty(2, 1, max_groups, num_kv_heads, head_dim, dtype=torch.float16),
        dgkv_runtime_counters=torch.zeros(12, dtype=torch.int64),
        dgkv_rope_cos_sin_cache=torch.from_numpy(rope),
    )


def run_case(
    length: int,
    num_kv_heads: int,
    head_dim: int,
    sliding: int | None,
    queries: int,
    dtype: torch.dtype,
) -> None:
    rng = np.random.default_rng(7 + length + head_dim)
    # tl.dot is broken for bfloat16 in Triton's interpreter (3.8.0): it returns
    # values ~1e10 off.  The kernels are dtype-generic, so the tiled reader's
    # arithmetic is checked in float16 and the GPU gate covers bfloat16.
    check_dot = dtype is not torch.bfloat16
    key = quantize_dtype(rng.normal(size=(length, num_kv_heads, head_dim)).astype(np.float32), dtype)
    value = quantize_dtype(rng.normal(size=key.shape).astype(np.float32), dtype)
    num_blocks = (length + BLOCK - 1) // BLOCK
    physical = np.roll(np.arange(num_blocks, dtype=np.int32), 1) if num_blocks > 1 else np.arange(1, dtype=np.int32)
    block_table = physical.reshape(1, -1)
    logical = np.arange(length, dtype=np.int64)
    slot_mapping = physical[logical // BLOCK].astype(np.int64) * BLOCK + logical % BLOCK
    rope = rope_cache(length + queries + 8, head_dim)
    layer = layer_state(length, num_kv_heads, head_dim, rope)
    payload = torch.zeros(2, num_blocks, BLOCK, num_kv_heads, head_dim // 2, dtype=torch.uint8)
    metadata = types.SimpleNamespace(
        causal=torch.ones(1, dtype=torch.bool),
        positions=torch.arange(length, dtype=torch.int64),
        slot_mapping=torch.from_numpy(slot_mapping),
        block_table=torch.from_numpy(block_table),
        query_start_loc=torch.tensor([0, length], dtype=torch.int32),
        seq_lens=torch.tensor([length], dtype=torch.int32),
    )
    K.begin_causal_groups(layer, metadata, length)
    layer.dgkv_layer_write_mask.fill_((1 << 29) - 1)
    K.quantize_store_groups(layer, metadata, to_gpu(key, dtype), to_gpu(value, dtype), payload)
    assert bool(layer.dgkv_request_valid.item()), "writer invalidated a valid request"
    assert int(layer.dgkv_committed_tokens.item()) == length

    # Payload and scales must be bit-identical to the NumPy oracle.
    scales = layer.dgkv_scale_bank[:, 0].numpy()
    for group_id, start in enumerate(range(0, length, 256)):
        stop = min(start + 256, length)
        reference = quantize_kv_group(key[start:stop], value[start:stop])
        actual = np.stack(
            [payload[:, physical[t // BLOCK], t % BLOCK].numpy() for t in range(start, stop)], axis=1
        )
        np.testing.assert_array_equal(actual, reference.payload)
        np.testing.assert_array_equal(scales[:, group_id], reference.scales)

    dequant_k = np.empty_like(key)
    dequant_v = np.empty_like(value)
    for group_id, start in enumerate(range(0, length, 256)):
        stop = min(start + 256, length)
        for kind, target in ((0, dequant_k), (1, dequant_v)):
            packed = np.stack(
                [payload[kind, physical[t // BLOCK], t % BLOCK].numpy() for t in range(start, stop)]
            )
            target[start:stop] = quantize_dtype(
                unpack_int4(packed, channels=head_dim).astype(np.float32)
                * scales[kind, group_id].astype(np.float32)[None, :, :],
                dtype,
            )
    key_post = quantize_dtype(apply_neox_rope(dequant_k, np.arange(length), rope), dtype)

    key_out = torch.empty(length, num_kv_heads, head_dim, dtype=dtype)
    value_out = torch.empty_like(key_out)
    K.materialize_prefix_dense(layer, metadata, payload, key_out, value_out, prefix_len=length)
    np.testing.assert_allclose(key_out.float().numpy(), key_post, rtol=0.008, atol=1e-3)
    np.testing.assert_array_equal(value_out.float().numpy(), dequant_v)

    num_query_heads = 16
    query = quantize_dtype(rng.normal(size=(queries, num_query_heads, head_dim)).astype(np.float32), dtype)
    query_positions = np.arange(length, length + queries, dtype=np.int64)
    metadata.positions = torch.from_numpy(query_positions)
    metadata.query_start_loc = torch.tensor([0, queries], dtype=torch.int32)
    output = torch.empty(queries, num_query_heads, head_dim, dtype=dtype)
    lse = torch.empty(num_query_heads, queries, dtype=torch.float32)
    scale = 1.0 / math.sqrt(head_dim)
    K.direct_prefix_attention(
        layer,
        metadata,
        to_gpu(query, dtype),
        payload,
        output,
        lse,
        scale=scale,
        sliding_window=sliding,
        logits_soft_cap=0.0,
        prefix_len_cpu=length,
    )
    expected, expected_lse = dense_attention(
        query,
        key_post,
        dequant_v,
        query_positions=query_positions,
        key_positions=np.arange(length),
        scale=scale,
        sliding_window=sliding,
    )
    assert bool(layer.dgkv_request_valid.item()), "direct reader invalidated a valid request"
    if check_dot:
        np.testing.assert_allclose(output.float().numpy(), expected, rtol=0.02, atol=0.02)
        np.testing.assert_allclose(lse.numpy().T, expected_lse, rtol=0.02, atol=0.05)
    error = np.max(np.abs(output.float().numpy() - expected)) if check_dot else float("nan")
    print(
        f"ok dtype={dtype} length={length} heads={num_kv_heads} dim={head_dim} "
        f"sliding={sliding} queries={queries} max_out_err={error:.4f}"
    )


def run_fault_case(fault: str) -> None:
    """Corrupt one committed key or its metadata; the reader must fail closed.

    The reader reduces its invariant checks once, after the key-tile loop, so
    each fault sits mid-prefix and in both halves of the rotated K row.
    """
    length, num_kv_heads, head_dim, queries = 64, 2, 512, 4
    dtype = torch.float16
    rng = np.random.default_rng(11)
    key = quantize_dtype(rng.normal(size=(length, num_kv_heads, head_dim)).astype(np.float32), dtype)
    value = quantize_dtype(rng.normal(size=key.shape).astype(np.float32), dtype)
    num_blocks = length // BLOCK
    layer = layer_state(length, num_kv_heads, head_dim, rope_cache(length + queries + 8, head_dim))
    payload = torch.zeros(2, num_blocks, BLOCK, num_kv_heads, head_dim // 2, dtype=torch.uint8)
    metadata = types.SimpleNamespace(
        causal=torch.ones(1, dtype=torch.bool),
        positions=torch.arange(length, dtype=torch.int64),
        slot_mapping=torch.arange(length, dtype=torch.int64),
        block_table=torch.arange(num_blocks, dtype=torch.int32).reshape(1, -1),
        query_start_loc=torch.tensor([0, length], dtype=torch.int32),
        seq_lens=torch.tensor([length], dtype=torch.int32),
    )
    K.begin_causal_groups(layer, metadata, length)
    layer.dgkv_layer_write_mask.fill_((1 << 29) - 1)
    K.quantize_store_groups(layer, metadata, to_gpu(key, dtype), to_gpu(value, dtype), payload)
    assert bool(layer.dgkv_request_valid.item()), "writer invalidated a valid request"

    token, half = 37, head_dim // 2
    block, offset = token // BLOCK, token % BLOCK

    def set_nibble(kind: int, channel: int) -> None:
        byte = int(payload[kind, block, offset, 1, channel // 2])
        code = (byte & 0xF0) | 0x08 if channel % 2 == 0 else (byte & 0x0F) | 0x80
        payload[kind, block, offset, 1, channel // 2] = code

    if fault == "key_low_nibble":
        set_nibble(0, 6)
    elif fault == "key_high_nibble":
        set_nibble(0, half + 11)
    elif fault == "value_nibble":
        set_nibble(1, 100)
    elif fault == "uncommitted_group":
        layer.dgkv_group_state[0, 0] = 1
    elif fault == "block_out_of_range":
        metadata.block_table[0, 2] = num_blocks + 5
    else:
        raise ValueError(fault)

    metadata.positions = torch.arange(length, length + queries, dtype=torch.int64)
    query = to_gpu(rng.normal(size=(queries, 16, head_dim)).astype(np.float32), dtype)
    output = torch.empty(queries, 16, head_dim, dtype=dtype)
    lse = torch.empty(16, queries, dtype=torch.float32)
    K.direct_prefix_attention(
        layer,
        metadata,
        query,
        payload,
        output,
        lse,
        scale=1.0 / math.sqrt(head_dim),
        sliding_window=None,
        logits_soft_cap=0.0,
        prefix_len_cpu=length,
    )
    assert not bool(layer.dgkv_request_valid.item()), f"{fault} did not invalidate the request"
    assert np.isnan(output.float().numpy()).any(), f"{fault} left every output finite"
    invalid_codes = int(layer.dgkv_runtime_counters[9].item())
    if fault.endswith("_nibble"):
        assert invalid_codes > 0, f"{fault} was not counted as an invalid code"
    else:
        assert invalid_codes == 0, f"{fault} was counted as an invalid code"
    print(f"ok fault={fault} invalid_nibble_codes={invalid_codes}")


if __name__ == "__main__":
    # Sliding geometry (8 KV heads x 256) and global geometry (2 x 512, K=V).
    for dtype in (torch.float16, torch.bfloat16):
        for length, queries in ((17, 3), (64, 8), (300, 5)):
            run_case(length, 8, 256, 1024, queries, dtype)
            run_case(length, 2, 512, None, queries, dtype)
        # A prefix longer than the window exercises the tile-skipping bound.
        run_case(300, 8, 256, 64, 7, dtype)
        run_case(300, 8, 256, 64, 256, dtype)
        # A whole canvas of queries spans 64 query blocks of the global reader.
        run_case(300, 2, 512, None, 256, dtype)
    for fault in (
        "key_low_nibble",
        "key_high_nibble",
        "value_nibble",
        "uncommitted_group",
        "block_out_of_range",
    ):
        run_fault_case(fault)
    print("ALL KERNEL CASES PASSED")
