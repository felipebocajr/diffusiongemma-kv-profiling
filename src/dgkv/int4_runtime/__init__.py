"""Contracts and executable references for the DiffusionGemma INT4 KV cache."""

from .layout import (
    CACHE_MODE_BF16,
    CACHE_MODE_DIRECT,
    CACHE_MODE_VALIDATE,
    DGKVLayerScaleBankSpec,
    DGKVPagedPayloadSpec,
    DGKVRequestMetadataSpec,
    LayerGeometry,
    cache_capacity_bytes,
    dense_cache_capacity_bytes,
    diffusion_gemma_layer_geometry,
    resolve_paged_location,
)
from .metadata import DGKVRequestMetadata, GroupState, MetadataError
from .reference import (
    DGKVReferenceLayerCache,
    QuantizedKVGroup,
    apply_neox_rope,
    dense_attention,
    direct_packed_prefix_attention,
    full_dequant_prefix_attention,
    merge_attention_states,
    quantize_kv_group,
    split_attention_direct,
)
from .telemetry import INT4Telemetry, TelemetryContractError

__all__ = [
    "CACHE_MODE_DIRECT",
    "CACHE_MODE_BF16",
    "CACHE_MODE_VALIDATE",
    "DGKVLayerScaleBankSpec",
    "DGKVPagedPayloadSpec",
    "DGKVReferenceLayerCache",
    "DGKVRequestMetadata",
    "DGKVRequestMetadataSpec",
    "GroupState",
    "INT4Telemetry",
    "LayerGeometry",
    "MetadataError",
    "QuantizedKVGroup",
    "TelemetryContractError",
    "apply_neox_rope",
    "cache_capacity_bytes",
    "dense_attention",
    "diffusion_gemma_layer_geometry",
    "dense_cache_capacity_bytes",
    "direct_packed_prefix_attention",
    "full_dequant_prefix_attention",
    "merge_attention_states",
    "quantize_kv_group",
    "resolve_paged_location",
    "split_attention_direct",
]
