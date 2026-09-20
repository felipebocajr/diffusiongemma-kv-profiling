"""Exact tensor shapes and byte accounting for ``INT4_CANVAS256``."""

from __future__ import annotations

from dataclasses import dataclass

from dgkv.constants import QUANT_GROUP_SIZE

CACHE_MODE_BF16 = "KV_BF16"
CACHE_MODE_VALIDATE = "INT4_DEQUANT_BF16_VALIDATE"
CACHE_MODE_DIRECT = "INT4_CANVAS256"

# Validation-only evidence channel between the in-engine backend and the
# worker: per layer and forward, the direct packed reader runs beside the
# materialized reference, and the current-token RoPE is compared with
# vLLM's own rotation of the same K.
READER_PARITY_PATH_ENV = "DGKV_READER_PARITY_PATH"
READER_PARITY_ATOL_ENV = "DGKV_READER_PARITY_ATOL"
READER_PARITY_RTOL_ENV = "DGKV_READER_PARITY_RTOL"

NUM_TEXT_LAYERS = 30
GLOBAL_LAYER_INDICES = frozenset({5, 11, 17, 23, 29})
SLIDING_WINDOW = 1024


class LayoutError(ValueError):
    """Raised when a tensor layout cannot represent the experiment contract."""


@dataclass(frozen=True)
class LayerGeometry:
    """Attention dimensions for one DiffusionGemma text layer."""

    layer_index: int
    num_query_heads: int
    num_kv_heads: int
    head_dim: int
    sliding_window: int | None

    def validate(self) -> None:
        if not 0 <= self.layer_index < NUM_TEXT_LAYERS:
            raise LayoutError("layer_index must be in [0, 29]")
        if self.num_query_heads <= 0 or self.num_kv_heads <= 0:
            raise LayoutError("attention head counts must be positive")
        if self.num_query_heads % self.num_kv_heads:
            raise LayoutError("query heads must be divisible by KV heads")
        if self.head_dim <= 0 or self.head_dim % 2:
            raise LayoutError("head_dim must be positive and even")
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise LayoutError("sliding_window must be positive when present")


def diffusion_gemma_layer_geometry(layer_index: int) -> LayerGeometry:
    """Return the pinned DiffusionGemma geometry for a zero-based layer index."""
    if not 0 <= layer_index < NUM_TEXT_LAYERS:
        raise LayoutError("layer_index must be in [0, 29]")
    if layer_index in GLOBAL_LAYER_INDICES:
        geometry = LayerGeometry(layer_index, 16, 2, 512, None)
    else:
        geometry = LayerGeometry(layer_index, 16, 8, 256, SLIDING_WINDOW)
    geometry.validate()
    return geometry


@dataclass(frozen=True)
class DGKVPagedPayloadSpec:
    """Per-layer packed payload stored in the vLLM paged-cache allocation."""

    num_blocks: int
    block_size: int
    num_kv_heads: int
    head_dim: int

    def validate(self) -> None:
        if self.num_blocks <= 0 or self.block_size <= 0 or self.num_kv_heads <= 0:
            raise LayoutError("payload dimensions must be positive")
        if self.head_dim <= 0 or self.head_dim % 2:
            raise LayoutError("payload head_dim must be positive and even")

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        self.validate()
        return (2, self.num_blocks, self.block_size, self.num_kv_heads, self.head_dim // 2)

    @property
    def nbytes(self) -> int:
        dimensions = self.shape
        result = 1
        for dimension in dimensions:
            result *= dimension
        return result


@dataclass(frozen=True)
class DGKVLayerScaleBankSpec:
    """Per-layer K/V scales kept in a registered GPU buffer."""

    request_slots: int
    max_groups: int
    num_kv_heads: int
    head_dim: int

    def validate(self) -> None:
        if min(self.request_slots, self.max_groups, self.num_kv_heads, self.head_dim) <= 0:
            raise LayoutError("scale-bank dimensions must be positive")

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        self.validate()
        return (2, self.request_slots, self.max_groups, self.num_kv_heads, self.head_dim)

    @property
    def nbytes(self) -> int:
        result = 2
        for dimension in self.shape:
            result *= dimension
        return result


@dataclass(frozen=True)
class DGKVRequestMetadataSpec:
    """Request-wide metadata read by the writer and attention implementation."""

    request_slots: int
    max_groups: int
    max_model_len: int

    def validate(self) -> None:
        if min(self.request_slots, self.max_groups, self.max_model_len) <= 0:
            raise LayoutError("request-metadata dimensions must be positive")
        required_groups = (self.max_model_len + QUANT_GROUP_SIZE - 1) // QUANT_GROUP_SIZE
        if self.max_groups < required_groups:
            raise LayoutError("max_groups cannot address every 256-token group")

    @property
    def persistent_nbytes(self) -> int:
        """Bytes for fields retained while committed groups remain readable."""
        self.validate()
        group_i32_fields = 2  # group_start and group_valid_length
        group_u8_fields = 1  # group_state
        token_i32_fields = 2  # token_to_group and original_position
        group_bytes = self.request_slots * self.max_groups * (
            group_i32_fields * 4 + group_u8_fields
        )
        token_bytes = self.request_slots * self.max_model_len * token_i32_fields * 4
        # group_count, committed_tokens, request_valid, and the scheduler-row
        # to request-slot map. ``committed_tokens`` is a persistent GPU input
        # to the packed reader, so it is part of the exact logical contract.
        request_bytes = self.request_slots * (4 + 4 + 1 + 4)
        return group_bytes + token_bytes + request_bytes

    @property
    def writer_control_nbytes(self) -> int:
        """Bytes used only to prove all 30 layers wrote before group commit."""
        self.validate()
        layer_write_mask = self.request_slots * self.max_groups * 4
        pending_i32_fields = self.request_slots * 3 * 4
        return layer_write_mask + pending_i32_fields

    @property
    def total_nbytes(self) -> int:
        return self.persistent_nbytes + self.writer_control_nbytes


def resolve_paged_location(
    block_table: object,
    *,
    request_row: int,
    logical_token: int,
    block_size: int,
) -> tuple[int, int]:
    """Resolve a logical token through a possibly non-contiguous vLLM block table."""
    if request_row < 0 or logical_token < 0 or block_size <= 0:
        raise LayoutError("request_row, logical_token, and block_size must be valid")
    logical_block, block_offset = divmod(logical_token, block_size)
    try:
        physical_block = int(block_table[request_row][logical_block])  # type: ignore[index]
    except (IndexError, TypeError) as error:
        raise LayoutError("block table cannot resolve the requested logical token") from error
    if physical_block < 0:
        raise LayoutError("block table contains a negative physical block")
    return physical_block, block_offset


def cache_capacity_bytes(
    token_capacity: int,
    *,
    request_slots: int = 1,
    block_size: int = 16,
) -> dict[str, int]:
    """Return the experiment boundary for payload, scales, and request metadata."""
    if token_capacity <= 0 or request_slots <= 0 or block_size <= 0:
        raise LayoutError("capacity arguments must be positive")
    max_groups = (token_capacity + QUANT_GROUP_SIZE - 1) // QUANT_GROUP_SIZE
    num_blocks = (token_capacity + block_size - 1) // block_size
    payload = 0
    scales = 0
    for layer_index in range(NUM_TEXT_LAYERS):
        geometry = diffusion_gemma_layer_geometry(layer_index)
        payload += DGKVPagedPayloadSpec(
            num_blocks,
            block_size,
            geometry.num_kv_heads,
            geometry.head_dim,
        ).nbytes
        scales += DGKVLayerScaleBankSpec(
            request_slots,
            max_groups,
            geometry.num_kv_heads,
            geometry.head_dim,
        ).nbytes
    metadata = DGKVRequestMetadataSpec(
        request_slots,
        max_groups,
        token_capacity,
    ).total_nbytes
    return {
        "payload_int4_bytes": payload,
        "scales_f16_bytes": scales,
        "metadata_bytes": metadata,
        "total_bytes": payload + scales + metadata,
    }


def dense_cache_capacity_bytes(
    token_capacity: int,
    *,
    block_size: int = 16,
) -> dict[str, int]:
    """Return bytes in the paged BF16 K/V allocation for all 30 layers."""
    if token_capacity <= 0 or block_size <= 0:
        raise LayoutError("capacity arguments must be positive")
    num_blocks = (token_capacity + block_size - 1) // block_size
    payload = 0
    for layer_index in range(NUM_TEXT_LAYERS):
        geometry = diffusion_gemma_layer_geometry(layer_index)
        payload += (
            2
            * num_blocks
            * block_size
            * geometry.num_kv_heads
            * geometry.head_dim
            * 2
        )
    return {"payload_bf16_bytes": payload, "total_bytes": payload}


def validation_prefix_window(sliding_window: int | None, query_len: int) -> list[int]:
    """Return the FA window that matches absolute positions for a prefix-only K.

    FlashAttention aligns windows bottom-right: query ``i`` sees keys in
    ``[i + seqlen_k - seqlen_q - left, i + seqlen_k - seqlen_q + right]``.  With
    only the committed prefix as K, query ``i`` is placed at key index
    ``i + prefix_len - query_len`` although its real position is
    ``prefix_len + i``.  An unadjusted ``sliding_window - 1`` left edge would
    therefore admit ``query_len`` keys that lie outside the window.
    """
    if sliding_window is None:
        return [-1, -1]
    left = sliding_window - 1 - query_len
    if left < 0 or query_len <= 0:
        raise LayoutError(
            f"query length {query_len} does not fit the sliding window {sliding_window}"
        )
    # Every prefix key precedes every query, so the right edge only has to
    # reach the last prefix key; ``sliding_window - 1 >= query_len - 1`` does.
    return [left, sliding_window - 1]



def validation_prefix_length(committed_tokens: int, scheduler_upper_bound: int) -> int:
    """Return the committed prefix the validation reader must materialize.

    vLLM's ``seq_lens_cpu_upper_bound`` is optimistic for async spec-decode
    rows: it assumes every in-flight draft was accepted.  DiffusionGemma
    schedules each canvas as drafts, so while a canvas is denoised the CPU
    bound runs one canvas ahead of what the causal writer committed.  Sizing
    the materialization from it read uncommitted positions, invalidated the
    request, and fed uninitialized K/V to attention.  The GPU commit count is
    the only exact length; the CPU bound may only confirm it.
    """
    if committed_tokens < 0 or committed_tokens > scheduler_upper_bound:
        raise LayoutError(
            f"committed prefix {committed_tokens} is outside the scheduler bound "
            f"[0, {scheduler_upper_bound}]"
        )
    return committed_tokens
