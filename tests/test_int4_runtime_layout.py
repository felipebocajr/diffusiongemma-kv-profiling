from __future__ import annotations

import numpy as np
import pytest

from dgkv.int4_runtime.experiment_worker import (
    ExperimentWorkerError,
    _memory_allocator_overhead,
    _validate_capacity_measurement,
)
from dgkv.int4_runtime.layout import (
    DGKVLayerScaleBankSpec,
    DGKVPagedPayloadSpec,
    DGKVRequestMetadataSpec,
    LayoutError,
    cache_capacity_bytes,
    dense_cache_capacity_bytes,
    diffusion_gemma_layer_geometry,
    resolve_paged_location,
    validation_prefix_length,
)


def test_diffusion_gemma_layer_geometries_cover_both_attention_types() -> None:
    sliding = diffusion_gemma_layer_geometry(14)
    global_layer = diffusion_gemma_layer_geometry(29)

    assert (sliding.num_kv_heads, sliding.head_dim, sliding.sliding_window) == (8, 256, 1024)
    assert (global_layer.num_kv_heads, global_layer.head_dim, global_layer.sliding_window) == (
        2,
        512,
        None,
    )
    assert sum(
        diffusion_gemma_layer_geometry(index).sliding_window is None for index in range(30)
    ) == 5


def test_payload_and_scale_shapes_match_the_gpu_contract() -> None:
    payload = DGKVPagedPayloadSpec(7, 16, 8, 256)
    scales = DGKVLayerScaleBankSpec(1, 20, 8, 256)

    assert payload.shape == (2, 7, 16, 8, 128)
    assert payload.nbytes == int(np.prod(payload.shape, dtype=np.int64))
    assert scales.shape == (2, 1, 20, 8, 256)
    assert scales.nbytes == int(np.prod(scales.shape, dtype=np.int64)) * 2


def test_request_metadata_includes_read_fields_and_layer_commit_mask() -> None:
    spec = DGKVRequestMetadataSpec(request_slots=1, max_groups=20, max_model_len=5120)

    persistent = 20 * (4 + 4 + 1) + 5120 * (4 + 4) + 4 + 4 + 1 + 4
    writer = 20 * 4 + 3 * 4
    assert spec.persistent_nbytes == persistent
    assert spec.writer_control_nbytes == writer
    assert spec.total_nbytes == persistent + writer


def test_metadata_contract_counts_gpu_committed_prefix_and_request_slot() -> None:
    spec = DGKVRequestMetadataSpec(request_slots=1, max_groups=4, max_model_len=1024)

    # The final 4-byte fields are dgkv_committed_tokens and the GPU
    # scheduler-row-to-request-slot map; neither may be silently omitted.
    assert spec.persistent_nbytes == 4 * (4 + 4 + 1) + 1024 * (4 + 4) + (4 + 4 + 1 + 4)


def test_noncontiguous_block_table_resolves_physical_page_and_offset() -> None:
    block_table = np.array([[5, 1, 9]], dtype=np.int32)

    assert resolve_paged_location(
        block_table, request_row=0, logical_token=5, block_size=2
    ) == (9, 1)


def test_capacity_accounting_matches_220_kib_f16_and_55_kib_int4_payload() -> None:
    one_token = cache_capacity_bytes(256)
    assert one_token["payload_int4_bytes"] // 256 == 55 * 1024
    assert one_token["scales_f16_bytes"] // 256 == 880
    assert one_token["total_bytes"] == (
        one_token["payload_int4_bytes"]
        + one_token["scales_f16_bytes"]
        + one_token["metadata_bytes"]
    )


def test_int4_capacity_is_smaller_than_f16_at_every_measured_capacity() -> None:
    for capacity in (1024, 16384, 65536, 131072):
        int4 = cache_capacity_bytes(capacity)
        f16 = dense_cache_capacity_bytes(capacity)

        assert int4["total_bytes"] < f16["total_bytes"]


def test_capacity_measurement_keeps_cuda_allocator_rounding_out_of_contract() -> None:
    overhead = _validate_capacity_measurement(
        tensor_contract_bytes=1025,
        expected_total_bytes=1025,
        cuda_allocated_delta_bytes=1536,
    )

    assert overhead == 511


def test_capacity_measurement_rejects_a_logical_tensor_contract_mismatch() -> None:
    with pytest.raises(ExperimentWorkerError, match="capacity contract"):
        _validate_capacity_measurement(
            tensor_contract_bytes=1024,
            expected_total_bytes=1025,
            cuda_allocated_delta_bytes=1536,
        )


def test_capacity_measurement_rejects_impossible_cuda_accounting() -> None:
    with pytest.raises(ExperimentWorkerError, match="smaller than the tensor contract"):
        _validate_capacity_measurement(
            tensor_contract_bytes=1025,
            expected_total_bytes=1025,
            cuda_allocated_delta_bytes=1024,
        )


def test_memory_aggregation_derives_overhead_for_pre_fix_result() -> None:
    result = {
        "included": {"total_bytes": 1025},
        "cuda_memory_allocated_delta_bytes": 1536,
    }

    assert _memory_allocator_overhead(result) == 511


def test_memory_aggregation_rejects_inconsistent_reported_overhead() -> None:
    result = {
        "included": {"total_bytes": 1025},
        "tensor_contract_bytes": 1025,
        "cuda_memory_allocated_delta_bytes": 1536,
        "cuda_allocator_overhead_bytes": 0,
    }

    with pytest.raises(ExperimentWorkerError, match="inconsistent"):
        _memory_allocator_overhead(result)


def test_metadata_spec_rejects_insufficient_group_capacity() -> None:
    with pytest.raises(LayoutError, match="max_groups"):
        DGKVRequestMetadataSpec(1, 19, 5120).validate()


def test_validation_prefix_length_uses_the_gpu_commit_count() -> None:
    """The scheduler bound may only confirm the committed length, never set it.

    vLLM documents ``seq_lens_cpu_upper_bound`` as optimistic for async
    spec-decode rows, and DiffusionGemma schedules each canvas as drafts.  The
    validation reader sized its materialization from that bound and read one
    canvas of uncommitted positions, which invalidated the request and fed
    uninitialized K/V to FlashAttention.
    """
    assert validation_prefix_length(4096, 4096) == 4096
    assert validation_prefix_length(4096, 4352) == 4096
    assert validation_prefix_length(0, 0) == 0


@pytest.mark.parametrize(
    ("committed", "bound"),
    [(4352, 4096), (-1, 4096), (1, 0)],
)
def test_validation_prefix_length_rejects_a_prefix_outside_the_bound(
    committed: int, bound: int
) -> None:
    with pytest.raises(LayoutError, match="outside the scheduler bound"):
        validation_prefix_length(committed, bound)
