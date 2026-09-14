from __future__ import annotations

import numpy as np
import pytest

from dgkv.quantization import (
    QuantizationError,
    error_metrics,
    pack_int4,
    quantize_per_channel,
    unpack_int4,
)


def test_pack_unpack_uses_two_signed_values_per_byte() -> None:
    values = np.array([[[-7, -1, 0, 7]]], dtype=np.int8)
    packed = pack_int4(values)

    assert packed.shape == (1, 1, 2)
    assert packed.nbytes * 2 == values.size
    np.testing.assert_array_equal(unpack_int4(packed, channels=4), values)


def test_quantizer_handles_clipping_and_zero_channels() -> None:
    values = np.array(
        [
            [[-100.0, 0.0, 1.0, 4.0]],
            [[100.0, 0.0, -1.0, -4.0]],
            [[0.0, 0.0, 0.2, 0.0]],
        ],
        dtype=np.float32,
    )
    quantized = quantize_per_channel(values, group_lengths=(3,))
    unpacked = unpack_int4(quantized.payload, channels=4)

    assert unpacked.min() >= -7 and unpacked.max() <= 7
    assert np.all(unpacked[:, :, 1] == 0)
    assert np.all(quantized.scales[:, :, 1] == 0)
    metrics = error_metrics(values, quantized.dequantize())
    assert metrics["mse"] >= 0 and metrics["mae"] >= 0


def test_partial_groups_preserve_explicit_offsets_and_are_immutable() -> None:
    values = np.linspace(-2, 2, 260 * 2 * 4, dtype=np.float32).reshape(260, 2, 4)
    quantized = quantize_per_channel(values, group_lengths=(256, 4))

    assert [(group.start_offset, group.valid_length) for group in quantized.metadata] == [
        (0, 256),
        (256, 4),
    ]
    assert quantized.metadata[1].k_scale_index == 1
    assert quantized.metadata[1].v_scale_index == 1
    assert not quantized.payload.flags.writeable
    assert not quantized.scales.flags.writeable
    with pytest.raises(ValueError):
        quantized.payload[0, 0, 0] = 0


@pytest.mark.parametrize("group_lengths", [(257,), (128, 128)])
def test_quantizer_rejects_invalid_or_incomplete_groups(group_lengths) -> None:
    values = np.ones((257, 1, 4), dtype=np.float32)
    with pytest.raises(QuantizationError):
        quantize_per_channel(values, group_lengths=group_lengths)


def test_pack_rejects_odd_channels_and_unclipped_values() -> None:
    with pytest.raises(QuantizationError, match="even"):
        pack_int4(np.zeros((1, 1, 3), dtype=np.int8))
    with pytest.raises(QuantizationError, match="clipped"):
        pack_int4(np.array([[[8, 0]]], dtype=np.int8))


def test_unpack_rejects_reserved_negative_eight_code() -> None:
    with pytest.raises(QuantizationError, match="reserved -8"):
        unpack_int4(np.array([[[0x08]]], dtype=np.uint8), channels=2)
