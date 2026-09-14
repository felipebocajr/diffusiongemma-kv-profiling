"""Reference implementation of the fixed canvas-aligned INT4 cache format."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import QUANT_GROUP_SIZE


class QuantizationError(ValueError):
    """Raised when an INT4 cache violates the fixed experiment contract."""


@dataclass(frozen=True)
class GroupMetadata:
    group_id: int
    start_offset: int
    valid_length: int
    k_scale_index: int
    v_scale_index: int

    def validate(self) -> None:
        if self.group_id < 0 or self.start_offset < 0:
            raise QuantizationError("group identifiers and offsets must be non-negative")
        if not 0 < self.valid_length <= QUANT_GROUP_SIZE:
            raise QuantizationError("group valid_length must be in [1, 256]")
        if self.k_scale_index != self.group_id or self.v_scale_index != self.group_id:
            raise QuantizationError("K/V scale indexes must equal the explicit group ID")


@dataclass(frozen=True)
class QuantizedTensor:
    """Packed payload plus per-channel F16 scales and immutable metadata."""

    payload: np.ndarray
    scales: np.ndarray
    metadata: tuple[GroupMetadata, ...]
    channels: int

    def dequantize(self) -> np.ndarray:
        quantized = unpack_int4(self.payload, channels=self.channels).astype(np.float32)
        result = np.empty(quantized.shape, dtype=np.float32)
        for group in self.metadata:
            stop = group.start_offset + group.valid_length
            result[group.start_offset : stop] = (
                quantized[group.start_offset : stop]
                * self.scales[group.group_id].astype(np.float32)[None, :, :]
            )
        return result


def _round_away_from_zero(values: np.ndarray) -> np.ndarray:
    """Match C++ std::round for the native correctness implementation."""
    return np.copysign(np.floor(np.abs(values) + np.float32(0.5)), values)


def pack_int4(values: np.ndarray) -> np.ndarray:
    """Pack signed [-7, 7] values, low channel first, two values per byte."""
    array = np.asarray(values)
    if array.ndim < 1 or array.shape[-1] % 2:
        raise QuantizationError("the channel dimension must be positive and even")
    if not np.issubdtype(array.dtype, np.signedinteger):
        raise QuantizationError("INT4 input must use a signed integer dtype")
    if array.size and (array.min() < -7 or array.max() > 7):
        raise QuantizationError("INT4 values must be clipped to [-7, 7] before packing")
    unsigned = np.bitwise_and(array.astype(np.int8), np.int8(0x0F)).astype(np.uint8)
    packed = unsigned[..., 0::2] | (unsigned[..., 1::2] << np.uint8(4))
    packed.setflags(write=False)
    return packed


def unpack_int4(payload: np.ndarray, *, channels: int) -> np.ndarray:
    """Unpack signed nibbles and reject the reserved ``-8`` code."""
    packed = np.asarray(payload, dtype=np.uint8)
    if channels <= 0 or channels % 2 or packed.shape[-1] * 2 != channels:
        raise QuantizationError("packed payload does not match the even channel count")
    result = np.empty((*packed.shape[:-1], channels), dtype=np.int8)
    low = packed & np.uint8(0x0F)
    high = packed >> np.uint8(4)
    if np.any(low == 8) or np.any(high == 8):
        raise QuantizationError("packed INT4 payload contains the reserved -8 code")
    result[..., 0::2] = np.where(low >= 8, low.astype(np.int16) - 16, low).astype(np.int8)
    result[..., 1::2] = np.where(high >= 8, high.astype(np.int16) - 16, high).astype(
        np.int8
    )
    return result


def contiguous_group_lengths(token_count: int) -> tuple[int, ...]:
    """Split an arbitrary prompt into fixed 256-token groups, including a partial tail."""
    if token_count <= 0:
        raise QuantizationError("token_count must be positive")
    full, partial = divmod(token_count, QUANT_GROUP_SIZE)
    return (QUANT_GROUP_SIZE,) * full + ((partial,) if partial else ())


def quantize_per_channel(
    values: np.ndarray,
    *,
    group_lengths: tuple[int, ...] | None = None,
) -> QuantizedTensor:
    """Quantize [token, KV head, channel] values with immutable 256-token groups."""
    source = np.asarray(values, dtype=np.float32)
    if source.ndim != 3:
        raise QuantizationError("values must have shape [token, KV head, channel]")
    token_count, heads, channels = source.shape
    if token_count <= 0 or heads <= 0 or channels <= 0 or channels % 2:
        raise QuantizationError("all dimensions must be positive and channels must be even")
    if not np.isfinite(source).all():
        raise QuantizationError("values contain NaN or Inf")
    lengths = group_lengths or contiguous_group_lengths(token_count)
    if sum(lengths) != token_count:
        raise QuantizationError("group lengths must cover every token exactly once")
    if any(length <= 0 or length > QUANT_GROUP_SIZE for length in lengths):
        raise QuantizationError("every group must contain between 1 and 256 valid tokens")

    quantized = np.empty(source.shape, dtype=np.int8)
    scales = np.empty((len(lengths), heads, channels), dtype=np.float16)
    metadata: list[GroupMetadata] = []
    start = 0
    for group_id, length in enumerate(lengths):
        stop = start + length
        block = source[start:stop]
        scale32 = np.max(np.abs(block), axis=0) / np.float32(7.0)
        scale16 = scale32.astype(np.float16)
        divisor = scale16.astype(np.float32)
        normalized = np.divide(
            block,
            divisor[None, :, :],
            out=np.zeros_like(block),
            where=divisor[None, :, :] != 0,
        )
        quantized[start:stop] = np.clip(_round_away_from_zero(normalized), -7, 7).astype(
            np.int8
        )
        scales[group_id] = scale16
        group = GroupMetadata(group_id, start, length, group_id, group_id)
        group.validate()
        metadata.append(group)
        start = stop

    payload = pack_int4(quantized)
    scales.setflags(write=False)
    return QuantizedTensor(payload, scales, tuple(metadata), channels)


def error_metrics(reference: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    """Return the experiment's three error metrics in float64 accumulation."""
    expected = np.asarray(reference, dtype=np.float32)
    actual = np.asarray(observed, dtype=np.float32)
    if expected.shape != actual.shape or expected.size == 0:
        raise QuantizationError("error inputs must have the same non-empty shape")
    difference = actual.astype(np.float64) - expected.astype(np.float64)
    absolute = np.abs(difference)
    return {
        "mse": float(np.mean(difference * difference)),
        "mae": float(np.mean(absolute)),
        "max_abs_error": float(np.max(absolute)),
    }
