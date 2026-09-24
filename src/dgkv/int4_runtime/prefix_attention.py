"""Attend over the committed INT4 prefix after rebuilding it once per step.

``INT4_CANVAS256`` rebuilds the packed prefix of one layer at a time into a
BF16 staging workspace: the chunk's keys are dequantized, rounded, rotated
with their original positions, and rounded, exactly as the materialized
validation reference does.  Each chunk -- a sliding layer's window, or at most
``PREFIX_REBUILD_CHUNK_KEYS`` keys of a global layer -- is then attended with
FlashAttention-4, the kernel ``KV_BF16`` uses, and chunk results merge by
log-sum-exp.  The packed reader this replaced dequantized and rotated every
key once per query tile: 64 times per global layer and step.

The workspace has a fixed size at any context length, is shared by every
layer, and is rewritten in full by every rebuild, so nothing dense persists
across chunks, layers or steps.  The backend, the H100 gate and the benchmark
all call :func:`packed_prefix_attention`, so the three cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from dgkv.int4_runtime.layout import (
    prefix_chunk_count,
    prefix_rebuild_rows,
    prefix_rebuild_workspace_elements,
    validation_prefix_window,
)

# ``attend(key, value, key_count, max_seqlen_k, window, output) -> lse``: one
# FlashAttention call over the first ``key_count[1]`` workspace rows.
Attend = Callable[[Any, Any, Any, int, list[int], Any], Any]
# ``merge(output, first, first_lse, second, second_lse, output_lse)``.
Merge = Callable[[Any, Any, Any, Any, Any, Any], None]


@dataclass(frozen=True)
class PrefixWorkspace:
    """The BF16 staging buffers one device's layers share."""

    key: Any
    value: Any
    # ``cu_seqlens_k`` of the chunk last rebuilt, written by the GPU.
    key_count: Any
    # Prefix keys precede every query, so they are never causally masked.  The
    # flag is int32 like the model's: FA4 caches a compiled kernel under a key
    # that omits the flag's dtype, and in a sliding layer this read and the
    # current-token attention share that key.
    prefix_causal: Any

    @property
    def nbytes(self) -> int:
        return sum(
            int(tensor.numel()) * int(tensor.element_size())
            for tensor in (self.key, self.value, self.key_count, self.prefix_causal)
        )

    def views(self, rows: int, num_kv_heads: int, head_dim: int) -> tuple[Any, Any]:
        """One layer's ``[rows, num_kv_heads, head_dim]`` K and V."""
        elements = rows * num_kv_heads * head_dim
        if elements > self.key.shape[0]:
            raise ValueError(f"{rows} rows of {num_kv_heads}x{head_dim} exceed the workspace")
        shape = (rows, num_kv_heads, head_dim)
        return self.key[:elements].reshape(shape), self.value[:elements].reshape(shape)


def allocate_prefix_workspace(torch: Any, device: Any, dtype: Any) -> PrefixWorkspace:
    """Allocate zeroed workspace buffers sized for the largest layer."""
    elements = prefix_rebuild_workspace_elements()
    return PrefixWorkspace(
        key=torch.zeros(elements, dtype=dtype, device=device),
        value=torch.zeros(elements, dtype=dtype, device=device),
        key_count=torch.zeros(2, dtype=torch.int32, device=device),
        prefix_causal=torch.zeros(1, dtype=torch.int32, device=device),
    )


def flash_prefix_attention(
    flash: Callable[..., Any],
    query: Any,
    key: Any,
    value: Any,
    *,
    cu_seqlens_q: Any,
    cu_seqlens_k: Any,
    max_seqlen_q: int,
    max_seqlen_k: int,
    window: list[int],
    output: Any,
    softmax_scale: float,
    softcap: float,
    prefix_causal: Any,
) -> Any:
    """FlashAttention-4 over prefix keys that all precede the queries.

    The one argument set of every prefix attention: the timed rebuilt path,
    the validation mode's materialized reference, the H100 gate and the
    benchmark.  ``flash`` is vLLM's ``flash_attn_varlen_func``.
    """
    result, lse = flash(
        q=query,
        k=key,
        v=value,
        out=output,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=False,
        dynamic_causal=prefix_causal,
        window_size=window,
        softcap=softcap,
        return_softmax_lse=True,
        fa_version=4,
    )
    if result.data_ptr() != output.data_ptr():
        output.copy_(result)
    return lse


def packed_prefix_attention(
    metadata: Any,
    query: Any,
    num_kv_heads: int,
    workspace: PrefixWorkspace,
    *,
    sliding_window: int | None,
    rebuild: Callable[..., Any],
    attend: Attend,
    merge: Merge,
    output: Any,
) -> tuple[Any, Any, Any] | None:
    """Attend ``query`` over the committed prefix; ``None`` when there is none.

    ``rebuild(key, value, key_count, chunk_index=, num_chunks=)`` rebuilds one
    chunk into the workspace views.  The chunk count comes from the
    scheduler's host-side prefix bound alone; the rebuild kernel sizes each
    chunk from the GPU commit count, so nothing is read back.  Returns the
    buffer holding the result -- ``output`` unless chunks were merged -- its
    log-sum-exp, and the last rebuild's compiled-kernel handle.
    """
    chunks = prefix_chunk_count(int(metadata.prefix_len_cpu), sliding_window)
    if chunks == 0:
        return None
    rows = prefix_rebuild_rows(sliding_window)
    key, value = workspace.views(rows, num_kv_heads, int(query.shape[-1]))
    # Chunks end at the committed prefix, where the queries begin, so the
    # validation reader's bottom-right window alignment holds for each one.
    window = validation_prefix_window(sliding_window, int(metadata.max_query_len))
    accumulated = accumulated_lse = handle = None
    chunk_output = spares = None
    for index in range(chunks):
        handle = rebuild(key, value, workspace.key_count, chunk_index=index, num_chunks=chunks)
        if index == 0:
            accumulated_lse = attend(key, value, workspace.key_count, rows, window, output)
            accumulated = output
            continue
        if chunk_output is None:
            chunk_output = output.new_empty(output.shape)
            spares = (output.new_empty(output.shape), output.new_empty(output.shape))
        lse = attend(key, value, workspace.key_count, rows, window, chunk_output)
        # The merge reads its inputs while other threads write the output, so
        # the running result alternates between two buffers it never aliases.
        destination = spares[0] if accumulated is not spares[0] else spares[1]
        destination_lse = lse.new_empty(lse.shape)
        merge(destination, accumulated, accumulated_lse, chunk_output, lse, destination_lse)
        accumulated, accumulated_lse = destination, destination_lse
    return accumulated, accumulated_lse, handle
