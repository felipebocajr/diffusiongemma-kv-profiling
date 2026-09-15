"""H100 compilation and numerical gates for the project Triton kernels."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np

from dgkv.int4_runtime.config import H100INT4Config
from dgkv.int4_runtime.layout import diffusion_gemma_layer_geometry
from dgkv.int4_runtime.reference import apply_neox_rope, dense_attention, quantize_kv_group
from dgkv.int4_runtime.triton_kernels import (
    begin_causal_groups,
    direct_prefix_attention,
    materialize_prefix_f16,
    quantize_store_groups,
)
from dgkv.quantization import unpack_int4

VALIDATION_LENGTHS = (1, 15, 16, 17, 255, 256, 257, 1024, 4096)
VALIDATION_LAYERS = (14, 29)


class GPUValidationError(RuntimeError):
    """Raised when an H100 kernel differs from the Python reference."""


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
    return SimpleNamespace(
        dgkv_layer_index=layer_index,
        dgkv_request_slots=torch.zeros(1, dtype=torch.int32, device="cuda"),
        dgkv_group_start=torch.full(
            (1, max_groups), -1, dtype=torch.int32, device="cuda"
        ),
        dgkv_group_valid_length=torch.zeros(
            (1, max_groups), dtype=torch.int32, device="cuda"
        ),
        dgkv_group_state=torch.zeros(
            (1, max_groups), dtype=torch.uint8, device="cuda"
        ),
        dgkv_group_count=torch.zeros(1, dtype=torch.int32, device="cuda"),
        dgkv_committed_tokens=torch.zeros(1, dtype=torch.int32, device="cuda"),
        dgkv_token_to_group=torch.full(
            (1, length), -1, dtype=torch.int32, device="cuda"
        ),
        dgkv_original_position=torch.full(
            (1, length), -1, dtype=torch.int32, device="cuda"
        ),
        dgkv_request_valid=torch.ones(1, dtype=torch.bool, device="cuda"),
        dgkv_layer_write_mask=torch.zeros(
            (1, max_groups), dtype=torch.int32, device="cuda"
        ),
        dgkv_pending_group_start=torch.full(
            (1,), -1, dtype=torch.int32, device="cuda"
        ),
        dgkv_pending_group_count=torch.zeros(1, dtype=torch.int32, device="cuda"),
        dgkv_pending_valid_tokens=torch.full(
            (1,), length, dtype=torch.int32, device="cuda"
        ),
        dgkv_scale_bank=torch.empty(
            2,
            1,
            max_groups,
            num_kv_heads,
            head_dim,
            dtype=torch.float16,
            device="cuda",
        ),
        dgkv_f16_shadow=torch.empty(
            2,
            1,
            length,
            num_kv_heads,
            head_dim,
            dtype=torch.float16,
            device="cuda",
        ),
    )


def _extract_dequantized(
    payload: np.ndarray,
    scales: np.ndarray,
    *,
    length: int,
    block_size: int,
    head_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    packed = np.empty(
        (2, length, payload.shape[3], head_dim // 2), dtype=np.uint8
    )
    for token in range(length):
        block, offset = divmod(token, block_size)
        packed[:, token] = payload[:, block, offset]
    k = np.empty((length, payload.shape[3], head_dim), dtype=np.float16)
    v = np.empty_like(k)
    for group_id, start in enumerate(range(0, length, 256)):
        stop = min(start + 256, length)
        for kind, destination in ((0, k), (1, v)):
            quantized = unpack_int4(packed[kind, start:stop], channels=head_dim)
            destination[start:stop] = (
                quantized.astype(np.float32)
                * scales[kind, group_id].astype(np.float32)[None, :, :]
            ).astype(np.float16)
    return k, v


def _validate_case(
    torch: Any,
    config: H100INT4Config,
    *,
    layer_index: int,
    length: int,
) -> dict[str, Any]:
    geometry = diffusion_gemma_layer_geometry(layer_index)
    rng = np.random.default_rng(config.seed + layer_index * 10_000 + length)
    key = rng.normal(
        size=(length, geometry.num_kv_heads, geometry.head_dim)
    ).astype(np.float16)
    value = rng.normal(size=key.shape).astype(np.float16)
    key_gpu = torch.from_numpy(key).cuda()
    value_gpu = torch.from_numpy(value).cuda()
    num_blocks = (length + config.block_size - 1) // config.block_size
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
        layer_index=29,
        length=length,
        num_kv_heads=geometry.num_kv_heads,
        head_dim=geometry.head_dim,
    )
    rope = _rope_cache(length + 8, geometry.head_dim)
    layer.dgkv_rope_cos_sin_cache = torch.from_numpy(rope).cuda()
    metadata = SimpleNamespace(
        causal=torch.ones(1, dtype=torch.bool, device="cuda"),
        seq_lens=torch.tensor([length], dtype=torch.int32, device="cuda"),
        query_start_loc=torch.tensor([0, length], dtype=torch.int32, device="cuda"),
        positions=torch.arange(length, dtype=torch.int32, device="cuda"),
        slot_mapping=torch.arange(length, dtype=torch.int64, device="cuda"),
        block_table=torch.arange(
            num_blocks, dtype=torch.int32, device="cuda"
        ).reshape(1, -1),
    )
    begin_causal_groups(layer, metadata, length)
    layer.dgkv_layer_write_mask.fill_((1 << 29) - 1)
    quantize_store_groups(
        layer,
        metadata,
        key_gpu,
        value_gpu,
        payload_gpu,
        keep_shadow=True,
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
                        payload[:, *divmod(token, config.block_size)]
                        for token in range(start, stop)
                    ],
                    axis=1,
                )
            ],
            axis=0,
        )[0]
        np.testing.assert_array_equal(actual_payload, reference.payload)
        np.testing.assert_array_equal(scales[:, group_id], reference.scales)
    np.testing.assert_array_equal(
        layer.dgkv_f16_shadow[0, 0].cpu().numpy(), key
    )
    np.testing.assert_array_equal(
        layer.dgkv_f16_shadow[1, 0].cpu().numpy(), value
    )

    key_dequant, value_dequant = _extract_dequantized(
        payload,
        scales,
        length=length,
        block_size=config.block_size,
        head_dim=geometry.head_dim,
    )
    key_post = apply_neox_rope(
        key_dequant,
        np.arange(length, dtype=np.int32),
        rope,
    ).astype(np.float16)
    key_materialized = torch.empty_like(key_gpu)
    value_materialized = torch.empty_like(value_gpu)
    materialize_prefix_f16(
        layer,
        metadata,
        payload_gpu,
        key_materialized,
        value_materialized,
        prefix_len=length,
    )
    torch.cuda.synchronize()
    np.testing.assert_allclose(
        key_materialized.cpu().numpy(),
        key_post,
        rtol=config.dequant_rtol,
        atol=config.dequant_atol,
    )
    np.testing.assert_allclose(
        value_materialized.cpu().numpy(),
        value_dequant,
        rtol=config.dequant_rtol,
        atol=config.dequant_atol,
    )
    key_materialized_cpu = key_materialized.cpu().numpy().astype(np.float32)
    value_materialized_cpu = value_materialized.cpu().numpy().astype(np.float32)
    key_post_f32 = key_post.astype(np.float32)
    value_dequant_f32 = value_dequant.astype(np.float32)
    key_reconstruction_error = key_dequant.astype(np.float32) - key.astype(np.float32)
    value_reconstruction_error = value_dequant_f32 - value.astype(np.float32)

    query_count = min(3, length)
    query = rng.normal(
        size=(query_count, geometry.num_query_heads, geometry.head_dim)
    ).astype(np.float16)
    query_positions = np.arange(length, length + query_count, dtype=np.int32)
    metadata.positions = torch.from_numpy(query_positions).cuda()
    metadata.seq_lens = torch.tensor([length + query_count], dtype=torch.int32, device="cuda")
    metadata.query_start_loc = torch.tensor([0, query_count], dtype=torch.int32, device="cuda")
    query_gpu = torch.from_numpy(query).cuda()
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
    actual_output = direct_output.cpu().numpy().astype(np.float32)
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
            np.max(np.abs(key_materialized_cpu - key_post_f32))
        ),
        "materialized_value_max_abs_error": float(
            np.max(np.abs(value_materialized_cpu - value_dequant_f32))
        ),
        "payload_and_scales_bit_identical": True,
        "complete_cache_f16_materialization_checked": True,
        "direct_packed_attention_checked": True,
    }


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
    cases = [
        _validate_case(torch, config, layer_index=layer, length=length)
        for layer in VALIDATION_LAYERS
        for length in VALIDATION_LENGTHS
    ]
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
        "all_cases_passed": True,
    }
