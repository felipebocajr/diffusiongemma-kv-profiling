"""vLLM backend for the project-specific persistent INT4 KV cache.

The module is imported only inside the pinned GPU image.  It deliberately has
no SDPA, F16-cache, or alternate-attention fallback: unsupported runtime
features fail during engine construction instead of changing the measured
mechanism.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import ClassVar

import torch
from vllm.config import get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.fa_utils import (
    get_flash_attn_version,
    is_fa_version_supported,
    is_flash_attn_varlen_func_available,
)
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

from dgkv.int4_runtime.layout import CACHE_MODE_DIRECT, CACHE_MODE_VALIDATE
from dgkv.int4_runtime.profiling import profile_component, profile_components_enabled

_CACHE_DTYPE = "dgkv_int4_canvas256"
_RUNTIME_MODE_ENV = "DGKV_INT4_RUNTIME_MODE"
_PROFILE_COMPONENTS = profile_components_enabled()
_PACKED_ATTENTION_CALLS = 0
_PACKED_PAYLOAD_LOGICAL_BYTES = 1
_SCALE_BANK_LOGICAL_BYTES = 2
_WHOLE_CACHE_F16_MATERIALIZATIONS = 3
_WHOLE_CACHE_F16_BYTES = 4
_F16_SHADOW_ALLOCATED_BYTES = 5
_ATTENTION_FALLBACKS = 6
_COMMITTED_GROUP_REWRITES = 8
_INVALID_NIBBLE_CODES = 9
_CURRENT_FA4_CALLS = 10
_CAUSAL_GROUP_WRITES = 11
_RUNTIME_COUNTER_COUNT = 12


class DGKVBackendError(RuntimeError):
    """Raised when vLLM would execute outside the measured contract."""


@dataclass
class DGKVInt4Metadata(AttentionMetadata):
    """Per-forward metadata required by the writer and the two read branches."""

    seq_lens: torch.Tensor
    slot_mapping: torch.Tensor
    block_table: torch.Tensor
    query_start_loc: torch.Tensor
    positions: torch.Tensor
    causal: torch.Tensor
    num_actual_tokens: int
    max_query_len: int
    max_seq_len: int
    # This value is used only by the validation branch to size its explicit
    # materialization.  It comes from vLLM's scheduler metadata, never from a
    # host-side mirror of ``dgkv_committed_tokens``.
    prefix_len_cpu: int


class DGKVInt4MetadataBuilder(AttentionMetadataBuilder[DGKVInt4Metadata]):
    """Build metadata for the fixed batch-size-one DiffusionGemma run."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(None)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DGKVInt4Metadata:
        del common_prefix_len, fast_build
        metadata = common_attn_metadata
        if metadata.num_reqs != 1:
            raise DGKVBackendError("INT4_CANVAS256 requires max_num_seqs=1")
        if metadata.positions is None:
            raise DGKVBackendError("INT4_CANVAS256 requires original token positions")
        if not isinstance(metadata.causal, torch.Tensor) or metadata.causal.numel() != 1:
            raise DGKVBackendError("INT4_CANVAS256 requires one GPU causal flag")
        query_len = int(metadata.query_start_loc_cpu[1] - metadata.query_start_loc_cpu[0])
        if metadata.seq_lens_cpu_upper_bound is None:
            raise DGKVBackendError("INT4_CANVAS256 requires sequence lengths")
        seq_len = int(metadata.seq_lens_cpu_upper_bound[0])
        prefix_len = seq_len - query_len
        if query_len <= 0 or prefix_len < 0 or prefix_len > metadata.max_seq_len:
            raise DGKVBackendError("scheduler produced invalid query/prefix lengths")
        return DGKVInt4Metadata(
            seq_lens=metadata.seq_lens,
            slot_mapping=metadata.slot_mapping,
            block_table=metadata.block_table_tensor,
            query_start_loc=metadata.query_start_loc,
            positions=metadata.positions[: metadata.num_actual_tokens],
            causal=metadata.causal,
            num_actual_tokens=metadata.num_actual_tokens,
            max_query_len=metadata.max_query_len,
            max_seq_len=metadata.max_seq_len,
            prefix_len_cpu=prefix_len,
        )


class DGKVInt4Backend(AttentionBackend):
    """Packed-page backend registered under vLLM's ``CUSTOM`` selector."""

    accept_output_buffer: bool = True
    forward_includes_kv_cache_update: bool = True
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [_CACHE_DTYPE]

    @staticmethod
    def get_name() -> str:
        # vLLM indexes this value in AttentionBackendEnum while constructing
        # every Attention layer. The descriptive implementation identity lives
        # in the registered class path; the enum slot itself must stay CUSTOM.
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type[DGKVInt4Impl]:
        return DGKVInt4Impl

    @staticmethod
    def get_builder_cls() -> type[DGKVInt4MetadataBuilder]:
        return DGKVInt4MetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int]:
        return [16]

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in (256, 512)

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability == DeviceCapability(9, 0)

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        checks = (
            (head_size not in (256, 512), "head size must be 256 or 512"),
            (dtype != torch.float16, "model dtype must be float16"),
            (kv_cache_dtype != _CACHE_DTYPE, "cache dtype must be dgkv_int4_canvas256"),
            (block_size != 16, "block size must be 16"),
            (use_mla, "MLA is not supported"),
            (has_sink, "attention sinks are not supported"),
            (use_sparse, "sparse attention is not supported"),
            (use_mm_prefix, "multimodal prefix masking is not supported"),
            (device_capability != DeviceCapability(9, 0), "device must be sm_90"),
        )
        for failed, reason in checks:
            if failed:
                return reason
        return None

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = _CACHE_DTYPE,
    ) -> tuple[int, ...]:
        if cache_dtype_str != _CACHE_DTYPE:
            raise DGKVBackendError("unexpected cache dtype")
        if block_size != 16 or head_size not in (256, 512):
            raise DGKVBackendError("packed layout requires block=16 and head=256/512")
        return (2, num_blocks, block_size, num_kv_heads, head_size // 2)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        if include_num_layers_dimension:
            return (2, 0, 1, 3, 4, 5)
        return (1, 0, 2, 3, 4)


class DGKVInt4Impl(AttentionImpl[DGKVInt4Metadata]):
    """Split attention over committed packed prefix and current dense tokens."""

    supports_quant_query_input: bool = False

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        **kwargs: object,
    ) -> None:
        del kwargs
        if num_kv_heads is None or num_heads % num_kv_heads:
            raise DGKVBackendError("query heads must be divisible by KV heads")
        if num_heads != 16 or num_kv_heads not in (2, 8) or head_size not in (256, 512):
            raise DGKVBackendError("layer geometry differs from DiffusionGemma")
        if kv_cache_dtype != _CACHE_DTYPE:
            raise DGKVBackendError("DGKV backend requires dgkv_int4_canvas256")
        if alibi_slopes is not None or attn_type != AttentionType.DECODER:
            raise DGKVBackendError("only decoder attention without ALiBi is supported")
        if kv_sharing_target_layer_name is not None:
            raise DGKVBackendError("KV sharing is not supported")
        mode = os.environ.get(_RUNTIME_MODE_ENV, "")
        if mode not in (CACHE_MODE_DIRECT, CACHE_MODE_VALIDATE):
            raise DGKVBackendError(
                f"{_RUNTIME_MODE_ENV} must be {CACHE_MODE_DIRECT} or {CACHE_MODE_VALIDATE}"
            )
        if not current_platform.is_cuda():
            raise DGKVBackendError("DGKV backend requires CUDA")
        capability = current_platform.get_device_capability()
        if capability != DeviceCapability(9, 0):
            raise DGKVBackendError(f"DGKV backend requires sm_90; found {capability}")
        if not is_fa_version_supported(4) or get_flash_attn_version(head_size=head_size) != 4:
            raise DGKVBackendError("the current-token branch requires FlashAttention-4")
        if not is_flash_attn_varlen_func_available():
            raise DGKVBackendError("the FlashAttention varlen entrypoint is unavailable")
        # vLLM only exports this symbol when its compiled FlashAttention
        # extension is available.  Resolve it after the CUDA/FA4 checks so the
        # backend module remains importable by the CPU-only release audit.
        from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

        self.flash_attn_varlen_func = flash_attn_varlen_func
        # Triton is intentionally disabled by vLLM on CPU-only runners, where
        # ``tl`` is None.  Import the GPU kernels only after CUDA and FA4 have
        # been proven available so the release audit can import this backend
        # and exercise the metadata-free profiler guard without a GPU.
        from dgkv.int4_runtime.triton_kernels import (
            apply_current_rope,
            begin_causal_groups,
            direct_prefix_attention,
            materialize_prefix_f16,
            quantize_store_groups,
        )

        self.apply_current_rope = apply_current_rope
        self.begin_causal_groups = begin_causal_groups
        self.direct_prefix_attention = direct_prefix_attention
        self.materialize_prefix_f16 = materialize_prefix_f16
        self.quantize_store_groups = quantize_store_groups
        config = get_current_vllm_config()
        if config.scheduler_config.max_num_seqs != 1:
            raise DGKVBackendError("DGKV backend requires max_num_seqs=1")
        if config.cache_config.block_size != 16:
            raise DGKVBackendError("DGKV backend requires block_size=16")
        if config.model_config.dtype != torch.float16:
            raise DGKVBackendError("DGKV backend requires float16 model activations")

        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.scale = float(scale)
        self.sliding_window = sliding_window
        self.kv_cache_dtype = kv_cache_dtype
        self.logits_soft_cap = float(logits_soft_cap or 0.0)
        self.mode = mode
        self.fa_version = 4

    def _ensure_validation_shadow(self, layer: AttentionLayer) -> None:
        if self.mode != CACHE_MODE_VALIDATE or hasattr(layer, "dgkv_f16_shadow"):
            return
        layer.register_buffer(
            "dgkv_f16_shadow",
            torch.empty(
                2,
                layer.dgkv_scale_bank.shape[1],
                layer.dgkv_token_to_group.shape[1],
                self.num_kv_heads,
                self.head_size,
                dtype=torch.float16,
                device=layer.dgkv_scale_bank.device,
            ),
            persistent=False,
        )

    @staticmethod
    def _fail_attention(layer: AttentionLayer, message: str, error: Exception | None = None) -> None:
        """Record a forbidden alternate-attention condition, then fail closed."""
        layer.dgkv_runtime_counters[_ATTENTION_FALLBACKS].add_(1)
        if error is None:
            raise DGKVBackendError(message)
        raise DGKVBackendError(message) from error

    def _current_attention(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        current_key: torch.Tensor,
        value: torch.Tensor,
        metadata: DGKVInt4Metadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        window = [-1, -1]
        if self.sliding_window is not None:
            window = [self.sliding_window - 1, self.sliding_window - 1]
        try:
            result, lse = self.flash_attn_varlen_func(
                q=query,
                k=current_key,
                v=value,
                out=output,
                cu_seqlens_q=metadata.query_start_loc,
                cu_seqlens_k=metadata.query_start_loc,
                max_seqlen_q=metadata.max_query_len,
                max_seqlen_k=metadata.max_query_len,
                softmax_scale=self.scale,
                causal=False,
                dynamic_causal=metadata.causal,
                window_size=window,
                softcap=self.logits_soft_cap,
                return_softmax_lse=True,
                fa_version=self.fa_version,
            )
        except Exception as error:
            self._fail_attention(layer, "FA4 current-token attention failed; no fallback is allowed", error)
        if result.data_ptr() != output.data_ptr():
            output.copy_(result)
        return lse

    def _validation_prefix(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        payload: torch.Tensor,
        metadata: DGKVInt4Metadata,
        prefix_output: torch.Tensor,
    ) -> torch.Tensor:
        layer.dgkv_runtime_counters[_WHOLE_CACHE_F16_MATERIALIZATIONS].add_(1)
        layer.dgkv_runtime_counters[_WHOLE_CACHE_F16_BYTES].add_(
            metadata.prefix_len_cpu * self.num_kv_heads * self.head_size * 2 * 2
        )
        key_f16 = torch.empty(
            metadata.prefix_len_cpu,
            self.num_kv_heads,
            self.head_size,
            dtype=torch.float16,
            device=query.device,
        )
        value_f16 = torch.empty_like(key_f16)
        self.materialize_prefix_f16(
            layer,
            metadata,
            payload,
            key_f16,
            value_f16,
            prefix_len=metadata.prefix_len_cpu,
        )
        prefix_start = torch.tensor(
            [0, metadata.prefix_len_cpu], dtype=torch.int32, device=query.device
        )
        window = [-1, -1]
        if self.sliding_window is not None:
            window = [self.sliding_window - 1, self.sliding_window - 1]
        prefix_causal = torch.zeros(
            metadata.query_start_loc.shape[0] - 1, dtype=torch.bool, device=query.device
        )
        try:
            result, lse = self.flash_attn_varlen_func(
                q=query,
                k=key_f16,
                v=value_f16,
                out=prefix_output,
                cu_seqlens_q=metadata.query_start_loc,
                cu_seqlens_k=prefix_start,
                max_seqlen_q=metadata.max_query_len,
                max_seqlen_k=metadata.prefix_len_cpu,
                softmax_scale=self.scale,
                causal=False,
                dynamic_causal=prefix_causal,
                window_size=window,
                softcap=self.logits_soft_cap,
                return_softmax_lse=True,
                fa_version=self.fa_version,
            )
        except Exception as error:
            self._fail_attention(
                layer,
                "FA4 validation-prefix attention failed; no fallback is allowed",
                error,
            )
        if result.data_ptr() != prefix_output.data_ptr():
            prefix_output.copy_(result)
        return lse

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: DGKVInt4Metadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            self._fail_attention(layer, "fused output quantization is not supported")
        if attn_metadata is None:
            # The pinned vLLM memory profiler deliberately calls the model with
            # ``skip_attn=True`` and leaves attention metadata unset.  This is
            # not an inference step: match vLLM's FlashAttention backend by
            # deterministically zeroing the supplied output, without touching
            # persistent cache state or recording an attention fallback.
            return output.fill_(0)
        count = attn_metadata.num_actual_tokens
        query = query[:count]
        key = key[:count]
        value = value[:count]
        output_view = output[:count]
        if query.dtype != torch.float16 or key.dtype != torch.float16 or value.dtype != torch.float16:
            self._fail_attention(layer, "Q, K, and V must all be float16")
        if kv_cache.dtype != torch.uint8 or kv_cache.ndim != 5:
            self._fail_attention(layer, "paged payload must be a five-dimensional uint8 tensor")
        self._ensure_validation_shadow(layer)
        layer.dgkv_runtime_counters[_CURRENT_FA4_CALLS].add_(1)
        if self.mode == CACHE_MODE_VALIDATE:
            layer.dgkv_runtime_counters[_F16_SHADOW_ALLOCATED_BYTES].fill_(
                layer.dgkv_f16_shadow.numel() * layer.dgkv_f16_shadow.element_size()
            )

        if layer.dgkv_layer_index == 0:
            self.begin_causal_groups(layer, attn_metadata, count)

        current_key = torch.empty_like(key)
        if _PROFILE_COMPONENTS:
            with profile_component("current_rope", layer.dgkv_layer_index):
                self.apply_current_rope(
                    key,
                    attn_metadata.positions,
                    layer.dgkv_rope_cos_sin_cache,
                    current_key,
                )
        else:
            self.apply_current_rope(
                key,
                attn_metadata.positions,
                layer.dgkv_rope_cos_sin_cache,
                current_key,
            )
        current_output = torch.empty_like(query)
        if _PROFILE_COMPONENTS:
            with profile_component("current_fa4", layer.dgkv_layer_index):
                current_lse = self._current_attention(
                    layer,
                    query,
                    current_key,
                    value,
                    attn_metadata,
                    current_output,
                )
        else:
            current_lse = self._current_attention(
                layer,
                query,
                current_key,
                value,
                attn_metadata,
                current_output,
            )

        if self.mode == CACHE_MODE_DIRECT or attn_metadata.prefix_len_cpu > 0:
            prefix_output = torch.empty_like(query)
            prefix_lse = torch.empty(
                self.num_heads,
                count,
                dtype=torch.float32,
                device=query.device,
            )
            if self.mode == CACHE_MODE_VALIDATE:
                prefix_lse = self._validation_prefix(
                    layer,
                    query,
                    kv_cache,
                    attn_metadata,
                    prefix_output,
                )
            else:
                # The packed reader owns its prefix length.  Do not derive it
                # from a scheduler CPU mirror: the committed-token buffer is
                # updated by the GPU commit kernel and is the sole direct-read
                # source of truth.
                slot = layer.dgkv_request_slots[0]
                prefix_len = layer.dgkv_committed_tokens[slot]
                has_prefix = (prefix_len > 0).to(torch.int64)
                committed_groups = layer.dgkv_group_count[slot].to(torch.int64)
                layer.dgkv_runtime_counters[_PACKED_ATTENTION_CALLS].add_(
                    has_prefix
                )
                layer.dgkv_runtime_counters[_PACKED_PAYLOAD_LOGICAL_BYTES].add_(
                    has_prefix
                    * prefix_len.to(torch.int64)
                    * self.num_kv_heads
                    * self.head_size
                )
                layer.dgkv_runtime_counters[_SCALE_BANK_LOGICAL_BYTES].add_(
                    has_prefix
                    * committed_groups
                    * 2
                    * self.num_kv_heads
                    * self.head_size
                    * 2
                )
                try:
                    if _PROFILE_COMPONENTS:
                        with profile_component(
                            "packed_prefix_attention", layer.dgkv_layer_index
                        ):
                            self.direct_prefix_attention(
                                layer,
                                attn_metadata,
                                query,
                                kv_cache,
                                prefix_output,
                                prefix_lse,
                                scale=self.scale,
                                sliding_window=self.sliding_window,
                                logits_soft_cap=self.logits_soft_cap,
                                prefix_len_cpu=attn_metadata.prefix_len_cpu,
                            )
                    else:
                        self.direct_prefix_attention(
                            layer,
                            attn_metadata,
                            query,
                            kv_cache,
                            prefix_output,
                            prefix_lse,
                            scale=self.scale,
                            sliding_window=self.sliding_window,
                            logits_soft_cap=self.logits_soft_cap,
                            prefix_len_cpu=attn_metadata.prefix_len_cpu,
                        )
                except Exception as error:
                    self._fail_attention(
                        layer,
                        "packed INT4 prefix attention failed; no fallback is allowed",
                        error,
                    )
            if _PROFILE_COMPONENTS:
                with profile_component("attention_merge", layer.dgkv_layer_index):
                    merge_attn_states(
                        output_view,
                        prefix_output,
                        prefix_lse,
                        current_output,
                        current_lse,
                    )
            else:
                merge_attn_states(
                    output_view,
                    prefix_output,
                    prefix_lse,
                    current_output,
                    current_lse,
                )
        else:
            if _PROFILE_COMPONENTS:
                with profile_component("attention_merge", layer.dgkv_layer_index):
                    output_view.copy_(current_output)
            else:
                output_view.copy_(current_output)

        slot = layer.dgkv_request_slots[0]
        causal_groups = (
            attn_metadata.causal[0].to(torch.int64)
            * layer.dgkv_pending_group_count[slot].to(torch.int64)
        )
        layer.dgkv_runtime_counters[_CAUSAL_GROUP_WRITES].add_(causal_groups)
        if _PROFILE_COMPONENTS:
            with profile_component("int4_writer_kernel", layer.dgkv_layer_index):
                self.quantize_store_groups(
                    layer,
                    attn_metadata,
                    key,
                    value,
                    kv_cache,
                    keep_shadow=self.mode == CACHE_MODE_VALIDATE,
                )
        else:
            self.quantize_store_groups(
                layer,
                attn_metadata,
                key,
                value,
                kv_cache,
                keep_shadow=self.mode == CACHE_MODE_VALIDATE,
            )
        return output
