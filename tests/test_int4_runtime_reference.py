from __future__ import annotations

import numpy as np
import pytest

from dgkv.int4_runtime.layout import CACHE_MODE_DIRECT, CACHE_MODE_VALIDATE, LayerGeometry
from dgkv.int4_runtime.metadata import DGKVRequestMetadata
from dgkv.int4_runtime.reference import (
    DGKVReferenceLayerCache,
    apply_neox_rope,
    commit_all_layers,
    dense_attention,
    direct_packed_prefix_attention,
    full_dequant_prefix_attention,
    quantize_kv_group,
    split_attention_direct,
)
from dgkv.int4_runtime.telemetry import INT4Telemetry
from dgkv.quantization import QuantizationError, unpack_int4


def _rope_cache(max_position: int, head_dim: int) -> np.ndarray:
    half = head_dim // 2
    positions = np.arange(max_position, dtype=np.float32)[:, None]
    frequencies = np.arange(1, half + 1, dtype=np.float32)[None, :] / 10.0
    angles = positions * frequencies
    return np.concatenate((np.cos(angles), np.sin(angles)), axis=1).astype(np.float32)


def _build_two_group_cache(*, keep_f16_shadow: bool = False):
    rng = np.random.default_rng(42)
    geometry = LayerGeometry(0, 4, 2, 4, None)
    metadata = DGKVRequestMetadata(1, 4, 16, num_layers=1)
    cache = DGKVReferenceLayerCache(
        geometry,
        num_blocks=4,
        block_size=2,
        request_slots=1,
        max_groups=4,
        max_model_len=16,
        keep_f16_shadow=keep_f16_shadow,
    )
    block_table = np.array([[2, 0, 3, 1]], dtype=np.int32)
    physical_slots_by_group = (
        np.array([4, 5, 0], dtype=np.int64),
        np.array([1, 6, 7], dtype=np.int64),
    )
    source_groups = []
    for group_index, start in enumerate((0, 3)):
        (group_id,) = metadata.begin_groups(
            0,
            start_offset=start,
            valid_lengths=(3,),
        )
        k = rng.normal(size=(3, 2, 4)).astype(np.float32)
        v = rng.normal(size=(3, 2, 4)).astype(np.float32)
        source_groups.append((k, v))
        cache.write_group(
            slot=0,
            group_id=group_id,
            k_pre_rope=k,
            value=v,
            physical_slots=physical_slots_by_group[group_index],
            metadata=metadata,
        )
        commit_all_layers(metadata, 0, (group_id,))
    return cache, metadata, block_table, source_groups


def test_quantization_uses_f16_scale_and_ties_away_from_zero() -> None:
    k = np.array([[[7.0, 7.0]], [[0.5, -0.5]]], dtype=np.float32)
    group = quantize_kv_group(k, k)
    unpacked = unpack_int4(group.payload[0], channels=2)

    np.testing.assert_array_equal(unpacked[:, 0], np.array([[7, 7], [1, -1]]))
    np.testing.assert_array_equal(group.scales[0, 0], np.array([1.0, 1.0], np.float16))


@pytest.mark.parametrize("payload", [np.array([[[0x08]]]), np.array([[[0x80]]])])
def test_unpack_rejects_reserved_negative_eight(payload: np.ndarray) -> None:
    with pytest.raises(QuantizationError, match="reserved -8"):
        unpack_int4(payload.astype(np.uint8), channels=2)


def test_paged_read_handles_noncontiguous_physical_blocks() -> None:
    cache, metadata, block_table, _ = _build_two_group_cache()
    k, v, positions, payload_bytes, scale_bytes = cache._read_group(
        slot=0,
        group_id=1,
        block_table=block_table,
        metadata=metadata,
    )

    assert k.shape == v.shape == (3, 2, 4)
    np.testing.assert_array_equal(positions, np.array([3, 4, 5]))
    assert payload_bytes == 2 * 3 * 2 * 2
    assert scale_bytes == 2 * 2 * 4 * 2


def test_direct_group_reads_match_complete_f16_materialization_attention() -> None:
    cache, metadata, block_table, _ = _build_two_group_cache(keep_f16_shadow=True)
    rng = np.random.default_rng(7)
    query = rng.normal(size=(2, 4, 4)).astype(np.float32)
    query_positions = np.array([6, 7], dtype=np.int32)
    rope = _rope_cache(16, 4)
    validation_telemetry = INT4Telemetry()
    direct_telemetry = INT4Telemetry()

    expected_output, expected_lse = full_dequant_prefix_attention(
        cache,
        metadata=metadata,
        slot=0,
        block_table=block_table,
        query_post_rope=query,
        query_positions=query_positions,
        cos_sin_cache=rope,
        telemetry=validation_telemetry,
        logits_soft_cap=5.0,
    )
    actual_output, actual_lse = direct_packed_prefix_attention(
        cache,
        metadata=metadata,
        slot=0,
        block_table=block_table,
        query_post_rope=query,
        query_positions=query_positions,
        cos_sin_cache=rope,
        telemetry=direct_telemetry,
        logits_soft_cap=5.0,
    )

    np.testing.assert_allclose(actual_output, expected_output, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(actual_lse, expected_lse, rtol=2e-6, atol=2e-6)
    validation_telemetry.assert_mode_contract(CACHE_MODE_VALIDATE)
    direct_telemetry.assert_mode_contract(CACHE_MODE_DIRECT)


def test_split_prefix_and_current_attention_matches_one_dense_attention() -> None:
    cache, metadata, block_table, _ = _build_two_group_cache()
    rng = np.random.default_rng(13)
    current_positions = np.array([6, 7], dtype=np.int32)
    rope = _rope_cache(16, 4)
    query = rng.normal(size=(2, 4, 4)).astype(np.float32)
    current_k_pre = rng.normal(size=(2, 2, 4)).astype(np.float32)
    current_k_post = apply_neox_rope(current_k_pre, current_positions, rope).astype(np.float16)
    current_v = rng.normal(size=(2, 2, 4)).astype(np.float16)
    telemetry = INT4Telemetry()

    split_output, split_lse = split_attention_direct(
        cache,
        metadata=metadata,
        slot=0,
        block_table=block_table,
        query_post_rope=query,
        current_key_post_rope=current_k_post,
        current_value=current_v,
        current_positions=current_positions,
        cos_sin_cache=rope,
        telemetry=telemetry,
        current_is_causal=False,
    )
    validation_telemetry = INT4Telemetry()
    prefix_k_pre, prefix_v, prefix_positions = cache.materialize_committed_f16(
        slot=0,
        block_table=block_table,
        metadata=metadata,
        telemetry=validation_telemetry,
    )
    prefix_k_post = apply_neox_rope(prefix_k_pre, prefix_positions, rope).astype(np.float16)
    dense_output, dense_lse = dense_attention(
        query,
        np.concatenate((prefix_k_post, current_k_post), axis=0),
        np.concatenate((prefix_v, current_v), axis=0),
        query_positions=current_positions,
        key_positions=np.concatenate((prefix_positions, current_positions)),
    )

    np.testing.assert_allclose(split_output, dense_output, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(split_lse, dense_lse, rtol=2e-6, atol=2e-6)
