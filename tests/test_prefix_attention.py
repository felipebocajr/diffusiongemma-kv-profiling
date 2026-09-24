"""The once-per-step prefix rebuild: chunk planning and chunk merging on CPU.

FlashAttention is emulated with its documented bottom-right window alignment,
and the rebuild with the layout oracle, so these tests prove that attending
chunk by chunk and merging by log-sum-exp equals dense attention over the
whole prefix at absolute positions -- the packed reader's semantics.
"""

from __future__ import annotations

import numpy as np
import pytest

from dgkv.int4_runtime import layout
from dgkv.int4_runtime.layout import (
    LayoutError,
    prefix_chunk_bounds,
    prefix_chunk_count,
    prefix_rebuild_rows,
    prefix_rebuild_workspace_elements,
)
from dgkv.int4_runtime.prefix_attention import PrefixWorkspace, packed_prefix_attention
from dgkv.int4_runtime.reference import dense_attention, merge_attention_states

CANVAS = 256


class Buffer(np.ndarray):
    """A NumPy array with the one tensor method the orchestrator calls."""

    def new_empty(self, shape: tuple[int, ...]) -> Buffer:
        return np.full(shape, np.nan, dtype=self.dtype).view(Buffer)


def test_workspace_holds_one_sliding_window_or_one_global_chunk() -> None:
    assert prefix_rebuild_rows(1024) == 1024
    assert prefix_rebuild_rows(None) == layout.PREFIX_REBUILD_CHUNK_KEYS == 2048
    # 2048 keys x 2 heads x 512 channels == 1024 keys x 8 heads x 256 channels.
    assert prefix_rebuild_workspace_elements() == 2048 * 2 * 512 == 1024 * 8 * 256


@pytest.mark.parametrize("sliding_window", [None, 1024])
def test_no_bound_means_no_prefix_and_a_sliding_layer_needs_one_chunk(
    sliding_window: int | None,
) -> None:
    assert prefix_chunk_count(0, sliding_window) == 0
    assert prefix_chunk_count(4352, 1024) == 1
    assert prefix_chunk_count(4352, None) == 3
    assert prefix_chunk_count(2048, None) == 1
    assert prefix_chunk_count(2049, None) == 2
    with pytest.raises(LayoutError, match="negative"):
        prefix_chunk_count(-1, sliding_window)


@pytest.mark.parametrize("sliding_window", [None, 1024])
@pytest.mark.parametrize("ahead", [0, CANVAS])
def test_chunks_cover_the_needed_keys_once_and_none_is_empty(
    sliding_window: int | None, ahead: int
) -> None:
    """The bound runs ahead of the commit count by zero or one canvas."""
    rows = prefix_rebuild_rows(sliding_window)
    for committed in range(1, 5121, 7):
        chunks = prefix_chunk_count(committed + ahead, sliding_window)
        bounds = prefix_chunk_bounds(committed, committed, chunks, sliding_window)
        lo = 0 if sliding_window is None else max(0, committed - (sliding_window - 1))
        covered = [key for begin, end in bounds for key in range(begin, end)]
        assert covered == list(range(lo, committed))
        assert all(0 < end - begin <= rows for begin, end in bounds), (committed, bounds)
        assert bounds[-1][1] == committed


def test_chunk_bounds_reject_what_the_rebuild_kernel_invalidates() -> None:
    with pytest.raises(LayoutError, match="does not follow"):
        prefix_chunk_bounds(4096, 4097, 3, None)
    with pytest.raises(LayoutError, match="do not fit"):
        prefix_chunk_bounds(4097, 4097, 2, None)
    assert prefix_chunk_bounds(4096, 0, 0, None) == []


def _flash(query: np.ndarray, key: np.ndarray, value: np.ndarray, window: list[int], scale: float):
    """FlashAttention over all given keys, windows aligned bottom-right.

    With no keys, FlashAttention-4 returns zeros and a -inf LSE
    (diagnostics/prefix-rebuild-20260921T212257Z).
    """
    query_len, key_len = query.shape[0], key.shape[0]
    if key_len == 0:
        empty_lse = np.full((query.shape[1], query_len), -np.inf, dtype=np.float32)
        return np.zeros_like(query), empty_lse
    anchor = np.arange(query_len)[:, None] + key_len - query_len
    index = np.arange(key_len)[None, :]
    allowed = np.ones((query_len, key_len), dtype=bool)
    if window[0] >= 0:
        allowed &= index >= anchor - window[0]
    if window[1] >= 0:
        allowed &= index <= anchor + window[1]
    group = query.shape[1] // key.shape[1]
    keys = np.repeat(key, group, axis=1)
    values = np.repeat(value, group, axis=1)
    logits = np.einsum("qhd,khd->qhk", query, keys) * scale
    logits = np.where(allowed[:, None, :], logits, -np.inf)
    maximum = logits.max(axis=-1)
    finite = np.isfinite(maximum)
    weights = np.exp(np.where(finite[..., None], logits - maximum[..., None], -np.inf))
    total = weights.sum(axis=-1)
    output = np.einsum("qhk,khd->qhd", weights, values) / np.where(total > 0, total, 1)[..., None]
    lse = np.where(finite, maximum + np.log(np.where(total > 0, total, 1)), -np.inf)
    return output.astype(np.float32), lse.T.astype(np.float32)


@pytest.mark.parametrize(
    ("committed", "sliding_window", "chunk_keys", "ahead"),
    [
        (1, None, 64, 0),
        # Chunks smaller than a canvas leave some chunks empty; the real
        # 2048-key chunks never do, but an empty one must still merge away.
        (17, None, 8, CANVAS),
        (300, None, 64, 0),
        (300, None, 64, CANVAS),
        (300, 64, 64, CANVAS),
        (40, 64, 64, 0),
    ],
)
def test_chunked_attention_equals_dense_attention_over_the_whole_prefix(
    monkeypatch: pytest.MonkeyPatch,
    committed: int,
    sliding_window: int | None,
    chunk_keys: int,
    ahead: int,
) -> None:
    monkeypatch.setattr(layout, "PREFIX_REBUILD_CHUNK_KEYS", chunk_keys)
    rng = np.random.default_rng(committed + chunk_keys)
    heads, kv_heads, head_dim, queries = 4, 2, 8, 7
    scale = 1.0 / np.sqrt(head_dim)
    prefix_key = rng.normal(size=(committed, kv_heads, head_dim)).astype(np.float32)
    prefix_value = rng.normal(size=(committed, kv_heads, head_dim)).astype(np.float32)
    query = rng.normal(size=(queries, heads, head_dim)).astype(np.float32)
    rows = prefix_rebuild_rows(sliding_window)
    elements = rows * kv_heads * head_dim
    workspace = PrefixWorkspace(
        key=np.full(elements, np.nan, dtype=np.float32),
        value=np.full(elements, np.nan, dtype=np.float32),
        key_count=np.full(2, -1, dtype=np.int32),
        prefix_causal=np.zeros(1, dtype=np.int32),
    )
    metadata = type("Metadata", (), {"prefix_len_cpu": committed + ahead, "max_query_len": queries})
    rebuilt: list[tuple[int, int]] = []

    def rebuild(key, value, key_count, *, chunk_index: int, num_chunks: int) -> str:
        begin, end = prefix_chunk_bounds(committed, committed, num_chunks, sliding_window)[chunk_index]
        key[:] = 0
        value[:] = 0
        key[: end - begin] = prefix_key[begin:end]
        value[: end - begin] = prefix_value[begin:end]
        key_count[:] = (0, end - begin)
        rebuilt.append((begin, end))
        return "handle"

    def attend(key, value, key_count, max_seqlen_k, window, output):
        assert max_seqlen_k == rows
        length = int(key_count[1])
        result, lse = _flash(query, key[:length], value[:length], window, scale)
        output[:] = result
        return lse.view(Buffer)

    def merge(output, first, first_lse, second, second_lse, output_lse) -> None:
        assert output is not first and output is not second and output_lse is not first_lse
        merged, merged_lse = merge_attention_states(first, first_lse.T, second, second_lse.T)
        output[:] = merged
        output_lse[:] = merged_lse.T

    output = np.full(query.shape, np.nan, dtype=np.float32).view(Buffer)
    result = packed_prefix_attention(
        metadata,
        query,
        kv_heads,
        workspace,
        sliding_window=sliding_window,
        rebuild=rebuild,
        attend=attend,
        merge=merge,
        output=output,
    )
    assert result is not None
    merged, merged_lse, handle = result
    assert handle == "handle"
    assert len(rebuilt) == prefix_chunk_count(committed + ahead, sliding_window)
    assert (merged is output) == (len(rebuilt) == 1)
    expected, expected_lse = dense_attention(
        query,
        prefix_key,
        prefix_value,
        query_positions=np.arange(committed, committed + queries),
        key_positions=np.arange(committed),
        scale=scale,
        sliding_window=sliding_window,
    )
    np.testing.assert_allclose(merged, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(merged_lse.T, expected_lse, rtol=1e-5, atol=1e-5)


def _fa4_split_kv(query: np.ndarray, key: np.ndarray, value: np.ndarray, splits: int, scale: float):
    """FlashAttention-4 with its keys split ``splits`` ways, as its source reads.

    Each split finalizes a softmax sum that is zero or NaN as LSE -inf
    (``softmax.py``), its row maximum ignoring NaN like ``fmax``; the combine
    gives -inf splits no weight and never reads their partial output
    (``flash_fwd_combine.py``).  One split skips the combine.  Sources and
    measurements: diagnostics/prefix-fail-closed-20260922T095413Z.
    """
    group = query.shape[1] // key.shape[1]
    parts = []
    with np.errstate(invalid="ignore"):
        for keys, values in zip(np.array_split(key, splits), np.array_split(value, splits), strict=True):
            logits = np.einsum("qhd,khd->qhk", query, np.repeat(keys, group, axis=1)) * scale
            maximum = np.nanmax(logits, axis=-1)
            weights = np.exp(logits - maximum[..., None])
            total = weights.sum(axis=-1)
            dropped = (total == 0) | np.isnan(total)
            output = np.einsum("qhk,khd->qhd", weights, np.repeat(values, group, axis=1))
            output /= np.where(dropped, 1.0, total)[..., None]
            parts.append((output, np.where(dropped, -np.inf, maximum + np.log(np.where(dropped, 1.0, total)))))
        if splits == 1:
            return parts[0]
        lses = np.stack([lse for _, lse in parts])
        kept = lses != -np.inf
        lse_max = np.where(kept.any(axis=0), np.where(kept, lses, -np.inf).max(axis=0), 0.0)
        weights = np.where(kept, np.exp(lses - lse_max), 0.0)
        total = weights.sum(axis=0)
        output = sum(
            np.where(kept[s][..., None], weights[s][..., None] * parts[s][0], 0.0) for s in range(splits)
        ) / np.where(total > 0, total, 1.0)[..., None]
        return output, np.where(total > 0, lse_max + np.log(np.where(total > 0, total, 1.0)), -np.inf)


@pytest.mark.parametrize("splits", [1, 4])
def test_a_poisoned_row_reaches_fa4_output_only_as_a_nan_value(splits: int) -> None:
    """Why the rebuild writes a failed key as a zero K row and a NaN V row.

    Stage 03 of smoke run h100-fp8-int4-smoke-20260922T020328062992Z caught
    NaN keys vanishing with their split, leaving a finite, plausible output.
    """
    rng = np.random.default_rng(splits)
    heads, kv_heads, head_dim, keys, queries, poisoned = 4, 2, 8, 12, 3, 5
    scale = 1.0 / np.sqrt(head_dim)
    query = rng.normal(size=(queries, heads, head_dim))
    key = rng.normal(size=(keys, kv_heads, head_dim))
    value = rng.normal(size=(keys, kv_heads, head_dim))
    group_zero = slice(0, heads // kv_heads)
    clean, _ = _fa4_split_kv(query, key, value, 1, scale)
    np.testing.assert_allclose(_fa4_split_kv(query, key, value, splits, scale)[0], clean, rtol=1e-6)

    nan_key = key.copy()
    nan_key[poisoned, 0] = np.nan
    output, lse = _fa4_split_kv(query, nan_key, value, splits, scale)
    if splits == 1:
        assert np.isnan(output[:, group_zero]).all() and (lse[:, group_zero] == -np.inf).all()
    else:
        # The split holding the NaN key is dropped with its neighbours.
        assert np.isfinite(output).all() and np.isfinite(lse).all()
        assert not np.allclose(output[:, group_zero], clean[:, group_zero])

    zero_key, nan_value = key.copy(), value.copy()
    zero_key[poisoned, 0] = 0.0
    nan_value[poisoned, 0] = np.nan
    output, lse = _fa4_split_kv(query, zero_key, nan_value, splits, scale)
    assert np.isnan(output[:, group_zero]).all() and np.isfinite(lse).all()
    assert np.isfinite(output[:, heads // kv_heads :]).all()
    merged, _ = merge_attention_states(output, lse, clean, np.zeros_like(lse))
    assert np.isnan(merged[:, group_zero]).all()


def test_a_zero_bound_attends_to_nothing() -> None:
    metadata = type("Metadata", (), {"prefix_len_cpu": 0, "max_query_len": 5120})

    def unreachable(*_args, **_kwargs):
        raise AssertionError("nothing may run without a prefix")

    # vLLM's first real forward has 5120 queries and no prefix: the window
    # check, which would reject that query length, must not run.
    assert (
        packed_prefix_attention(
            metadata,
            np.zeros((5120, 16, 256), dtype=np.float32),
            8,
            PrefixWorkspace(None, None, None, None),
            sliding_window=1024,
            rebuild=unreachable,
            attend=unreachable,
            merge=unreachable,
            output=None,
        )
        is None
    )
