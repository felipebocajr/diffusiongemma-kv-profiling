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
from dgkv.int4_runtime.layout import prefix_chunk_bounds  # noqa: E402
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


def layer_state(
    length: int, num_kv_heads: int, head_dim: int, rope: np.ndarray, capacity: int | None = None
) -> object:
    """Per-layer state for ``length`` pending tokens in a ``capacity``-token cache."""
    capacity = length if capacity is None else capacity
    max_groups = (capacity + 255) // 256
    return types.SimpleNamespace(
        dgkv_layer_index=29,
        dgkv_request_slots=torch.zeros(1, dtype=torch.int32),
        dgkv_group_start=torch.full((1, max_groups), -1, dtype=torch.int32),
        dgkv_group_valid_length=torch.zeros((1, max_groups), dtype=torch.int32),
        dgkv_group_state=torch.zeros((1, max_groups), dtype=torch.uint8),
        dgkv_group_count=torch.zeros(1, dtype=torch.int32),
        dgkv_committed_tokens=torch.zeros(1, dtype=torch.int32),
        dgkv_token_to_group=torch.full((1, capacity), -1, dtype=torch.int32),
        dgkv_original_position=torch.full((1, capacity), -1, dtype=torch.int32),
        dgkv_request_valid=torch.ones(1, dtype=torch.bool),
        dgkv_layer_write_mask=torch.zeros((1, max_groups), dtype=torch.int32),
        dgkv_pending_group_start=torch.full((1,), -1, dtype=torch.int32),
        dgkv_pending_group_count=torch.zeros(1, dtype=torch.int32),
        dgkv_pending_valid_tokens=torch.full((1,), length, dtype=torch.int32),
        dgkv_scale_bank=torch.empty(2, 1, max_groups, num_kv_heads, head_dim, dtype=torch.float16),
        dgkv_runtime_counters=torch.zeros(12, dtype=torch.int64),
        dgkv_rope_cos_sin_cache=torch.from_numpy(rope),
    )


def check_rebuild(
    layer: object,
    metadata: object,
    payload: torch.Tensor,
    key_post: np.ndarray,
    value_dequant: np.ndarray,
    *,
    sliding: int | None,
    rows: int,
    bound: int,
    dtype: torch.dtype,
) -> int:
    """Rebuild the prefix chunk by chunk into a poisoned workspace.

    Each chunk must hold exactly the materialized reference rows the layout
    oracle assigns it, and every row past it must be overwritten with zeros.
    """
    length = int(layer.dgkv_committed_tokens.item())
    heads, head_dim = key_post.shape[1], key_post.shape[2]
    # layout.prefix_chunk_count, with this harness's small chunk size.
    chunks = -(-bound // rows) if sliding is None else int(bound > 0)
    bounds = prefix_chunk_bounds(length, int(metadata.positions[0]), chunks, sliding)
    key_ws = torch.full((rows, heads, head_dim), float("nan"), dtype=dtype)
    value_ws = torch.full_like(key_ws, float("nan"))
    key_count = torch.full((2,), -1, dtype=torch.int32)
    covered: list[int] = []
    metadata.prefix_len_cpu = bound
    for index, (begin, end) in enumerate(bounds):
        K.rebuild_prefix_chunk(
            layer,
            metadata,
            payload,
            key_ws,
            value_ws,
            key_count,
            chunk_index=index,
            num_chunks=chunks,
            sliding_window=sliding,
        )
        count = end - begin
        assert key_count.tolist() == [0, count], (key_count.tolist(), begin, end)
        np.testing.assert_allclose(
            key_ws[:count].float().numpy(), key_post[begin:end], rtol=0.008, atol=1e-3
        )
        np.testing.assert_array_equal(value_ws[:count].float().numpy(), value_dequant[begin:end])
        assert bool((key_ws[count:] == 0).all()) and bool((value_ws[count:] == 0).all())
        covered.extend(range(begin, end))
    lo = 0 if sliding is None else max(0, length - (sliding - 1))
    assert covered == list(range(lo, length)), "chunks do not cover the needed keys once"
    assert bool(layer.dgkv_request_valid.item()), "the rebuild invalidated a valid request"
    return chunks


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
    # Room for a scheduler bound one canvas ahead of the committed prefix.
    layer = layer_state(length, num_kv_heads, head_dim, rope, capacity=length + 256)
    payload = torch.zeros(2, num_blocks, BLOCK, num_kv_heads, head_dim // 2, dtype=torch.uint8)
    metadata = types.SimpleNamespace(
        causal=torch.ones(1, dtype=torch.int32),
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
    # The rebuild workspace: a sliding layer's window in one chunk, a global
    # layer's prefix in chunks of 128 rows here, so that short CPU prefixes
    # still split.  The scheduler bound may run one canvas ahead.
    rows = sliding if sliding is not None else 128
    split = [
        check_rebuild(
            layer, metadata, payload, key_post, dequant_v,
            sliding=sliding, rows=rows, bound=bound, dtype=dtype,
        )
        for bound in (length, length + 256)
    ]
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
        f"sliding={sliding} queries={queries} max_out_err={error:.4f} rebuild_chunks={split}"
    )


def fault_fixture(fault: str) -> tuple[object, object, torch.Tensor, int, int]:
    """Commit a 64-token global prefix, then corrupt one key or its metadata.

    Each fault sits mid-prefix and in both halves of the rotated K row.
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
        causal=torch.ones(1, dtype=torch.int32),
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

    metadata.positions = torch.arange(length, length + queries, dtype=torch.int64)
    metadata.prefix_len_cpu = length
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
    elif fault == "misplaced_query":
        # FlashAttention's window alignment needs the queries right after the prefix.
        metadata.positions = torch.arange(length + 1, length + 1 + queries, dtype=torch.int64)
    elif fault != "chunks_too_small":
        raise ValueError(fault)
    return layer, metadata, payload, queries, head_dim


READER_FAULTS = (
    "key_low_nibble",
    "key_high_nibble",
    "value_nibble",
    "uncommitted_group",
    "block_out_of_range",
)
REBUILD_FAULTS = (*READER_FAULTS, "misplaced_query", "chunks_too_small")


def run_fault_case(fault: str) -> None:
    """The packed reader must fail closed on a corrupted key or its metadata.

    The reader reduces its invariant checks once, after the key-tile loop.
    """
    layer, metadata, payload, queries, head_dim = fault_fixture(fault)
    dtype = torch.float16
    rng = np.random.default_rng(13)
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
        prefix_len_cpu=64,
    )
    assert not bool(layer.dgkv_request_valid.item()), f"{fault} did not invalidate the request"
    assert np.isnan(output.float().numpy()).any(), f"{fault} left every output finite"
    invalid_codes = int(layer.dgkv_runtime_counters[9].item())
    if fault.endswith("_nibble"):
        assert invalid_codes > 0, f"{fault} was not counted as an invalid code"
    else:
        assert invalid_codes == 0, f"{fault} was counted as an invalid code"
    print(f"ok reader fault={fault} invalid_nibble_codes={invalid_codes}")


def run_rebuild_fault_case(fault: str) -> None:
    """The rebuild must fail closed: invalidate, and leave NaN values to attend.

    Poisoned rows keep a zero key: FlashAttention-4 drops a split whose
    softmax sum is NaN, so only a NaN value reaches its output.
    """
    layer, metadata, payload, _, head_dim = fault_fixture(fault)
    rows = 32 if fault == "chunks_too_small" else 64
    key_ws = torch.zeros(rows, 2, head_dim, dtype=torch.float16)
    value_ws = torch.zeros_like(key_ws)
    key_count = torch.zeros(2, dtype=torch.int32)
    K.rebuild_prefix_chunk(
        layer,
        metadata,
        payload,
        key_ws,
        value_ws,
        key_count,
        chunk_index=0,
        num_chunks=1,
        sliding_window=None,
    )
    assert not bool(layer.dgkv_request_valid.item()), f"{fault} did not invalidate the request"
    written = int(key_count[1])
    assert written <= rows, f"{fault} reported {written} keys for a {rows}-row workspace"
    assert torch.isnan(value_ws[:written].float()).any(), f"{fault} left every rebuilt value finite"
    assert torch.isfinite(key_ws[:written].float()).all(), f"{fault} wrote a non-finite key"
    poisoned = torch.isnan(value_ws[:written].float()).all(dim=-1)
    if fault in ("misplaced_query", "chunks_too_small"):
        # A placement fault is found by every program, so every row is poisoned.
        assert bool(poisoned.all()), f"{fault} left an active row unpoisoned"
        assert not bool(key_ws[:written].any()), f"{fault} kept a rebuilt key"
    invalid_codes = int(layer.dgkv_runtime_counters[9].item())
    if fault.endswith("_nibble"):
        assert invalid_codes > 0, f"{fault} was not counted as an invalid code"
    else:
        assert invalid_codes == 0, f"{fault} was counted as an invalid code"
    print(f"ok rebuild fault={fault} invalid_nibble_codes={invalid_codes}")


def run_after_eos_case() -> None:
    """vLLM's step after an EOS-truncated canvas is no fault; a lookalike is.

    A 40-token prompt commits, then a 64-token canvas commits only its first 9
    tokens because it stopped at EOS.  vLLM has already scheduled the next
    canvas, whose queries start at 40 + 64, past the 49 committed tokens.  The
    rebuild must keep the request valid and write exactly what a step that
    followed the prefix would; one position later, or a canvas of another
    length, is a placement fault.
    """
    prompt, canvas, eos_valid, kv_heads, head_dim = 40, 64, 9, 2, 512
    dtype = torch.float16
    rng = np.random.default_rng(29)
    # Two groups need two group slots: one per 256 tokens of capacity.
    capacity = 512
    num_blocks = capacity // BLOCK
    layer = layer_state(prompt, kv_heads, head_dim, rope_cache(capacity + canvas + 8, head_dim), capacity)
    payload = torch.zeros(2, num_blocks, BLOCK, kv_heads, head_dim // 2, dtype=torch.uint8)
    block_table = torch.arange(num_blocks, dtype=torch.int32).reshape(1, -1)

    def commit(start: int, count: int) -> None:
        positions = torch.arange(start, start + count, dtype=torch.int64)
        metadata = types.SimpleNamespace(
            causal=torch.ones(1, dtype=torch.int32),
            positions=positions,
            slot_mapping=positions.clone(),
            block_table=block_table,
            query_start_loc=torch.tensor([0, count], dtype=torch.int32),
            seq_lens=torch.tensor([start + count], dtype=torch.int32),
        )
        shape = (count, kv_heads, head_dim)
        key = quantize_dtype(rng.normal(size=shape).astype(np.float32), dtype)
        value = quantize_dtype(rng.normal(size=shape).astype(np.float32), dtype)
        layer.dgkv_pending_valid_tokens.fill_(count)
        K.begin_causal_groups(layer, metadata, count)
        layer.dgkv_layer_write_mask.fill_((1 << 29) - 1)
        K.quantize_store_groups(layer, metadata, to_gpu(key, dtype), to_gpu(value, dtype), payload)

    commit(0, prompt)
    commit(prompt, eos_valid)
    committed = prompt + eos_valid
    assert int(layer.dgkv_committed_tokens.item()) == committed
    assert int(layer.dgkv_group_count.item()) == 2
    assert bool(layer.dgkv_request_valid.item()), "the EOS-truncated canvas invalidated the request"

    def rebuild(first_query: int, queries: int) -> tuple[bool, torch.Tensor, torch.Tensor, list[int]]:
        layer.dgkv_request_valid.fill_(True)
        metadata = types.SimpleNamespace(
            positions=torch.arange(first_query, first_query + queries, dtype=torch.int64),
            block_table=block_table,
            prefix_len_cpu=first_query,
        )
        key_ws = torch.full((canvas, kv_heads, head_dim), float("nan"), dtype=dtype)
        value_ws = torch.full_like(key_ws, float("nan"))
        key_count = torch.zeros(2, dtype=torch.int32)
        K.rebuild_prefix_chunk(
            layer,
            metadata,
            payload,
            key_ws,
            value_ws,
            key_count,
            chunk_index=0,
            num_chunks=1,
            sliding_window=None,
        )
        return bool(layer.dgkv_request_valid.item()), key_ws, value_ws, key_count.tolist()

    valid, follow_key, follow_value, follow_count = rebuild(committed, canvas)
    assert valid and follow_count == [0, committed], "a step that follows the prefix failed"
    valid, key_ws, value_ws, key_count = rebuild(prompt + canvas, canvas)
    assert valid, "the step after an EOS-truncated canvas invalidated the request"
    assert key_count == follow_count
    assert torch.equal(key_ws, follow_key) and torch.equal(value_ws, follow_value)
    for first_query, queries in ((prompt + canvas + 1, canvas), (prompt + canvas, canvas - 1)):
        valid, _, value_ws, _ = rebuild(first_query, queries)
        assert not valid, f"queries at {first_query} x {queries} did not fail closed"
        assert bool(torch.isnan(value_ws[:committed].float()).all())
    print(f"ok rebuild after an EOS-truncated canvas: {committed} committed keys, lookalikes fail closed")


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
    for fault in READER_FAULTS:
        run_fault_case(fault)
    for fault in REBUILD_FAULTS:
        run_rebuild_fault_case(fault)
    run_after_eos_case()
    print("ALL KERNEL CASES PASSED")
