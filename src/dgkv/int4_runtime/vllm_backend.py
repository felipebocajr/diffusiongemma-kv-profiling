"""vLLM backend for the project-specific persistent INT4 KV cache.

The module is imported only inside the pinned GPU image.  It deliberately has
no SDPA, F16-cache, or alternate-attention fallback: unsupported runtime
features fail during engine construction instead of changing the measured
mechanism.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import ClassVar, TextIO

import torch
from vllm.config import get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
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

from dgkv.int4_runtime.layout import (
    CACHE_MODE_DIRECT,
    CACHE_MODE_VALIDATE,
    READER_PARITY_ATOL_ENV,
    READER_PARITY_PATH_ENV,
    READER_PARITY_RTOL_ENV,
    validation_prefix_length,
    validation_prefix_window,
)
from dgkv.int4_runtime.profiling import profile_component, profile_components_enabled

_CACHE_DTYPE = "dgkv_int4_canvas256"
_RUNTIME_MODE_ENV = "DGKV_INT4_RUNTIME_MODE"
_ACTIVATION_DTYPE = torch.bfloat16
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
# A child of vLLM's root logger, whose handler writes into each stage's log.
logger = init_logger("vllm.dgkv_int4")
_REPORTED_READER_HEAD_SIZES: set[int] = set()


def _report_reader_resources(head_size: int, reader: object | None) -> None:
    """Log once per head size and process what the compiler gave the reader.

    ``scripts/audit_triton_kernel_resources.py`` predicts both numbers
    offline; a difference means the pod compiled something else.
    """
    if reader is None or head_size in _REPORTED_READER_HEAD_SIZES:
        return
    _REPORTED_READER_HEAD_SIZES.add(head_size)
    logger.info(
        "DGKV packed reader for head_size=%d: %s registers, %s local-memory words per thread",
        head_size,
        getattr(reader, "n_regs", "unknown"),
        getattr(reader, "n_spills", "unknown"),
    )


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
    supported_dtypes: ClassVar[list[torch.dtype]] = [_ACTIVATION_DTYPE]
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
            (dtype != _ACTIVATION_DTYPE, "model dtype must be bfloat16"),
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
            materialize_prefix_dense,
            quantize_store_groups,
        )

        self.apply_current_rope = apply_current_rope
        self.begin_causal_groups = begin_causal_groups
        self.direct_prefix_attention = direct_prefix_attention
        self.materialize_prefix_dense = materialize_prefix_dense
        self.quantize_store_groups = quantize_store_groups
        config = get_current_vllm_config()
        if config.scheduler_config.max_num_seqs != 1:
            raise DGKVBackendError("DGKV backend requires max_num_seqs=1")
        if config.cache_config.block_size != 16:
            raise DGKVBackendError("DGKV backend requires block_size=16")
        if config.model_config.dtype != _ACTIVATION_DTYPE:
            raise DGKVBackendError("DGKV backend requires bfloat16 model activations")

        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.scale = float(scale)
        self.sliding_window = sliding_window
        self.kv_cache_dtype = kv_cache_dtype
        self.logits_soft_cap = float(logits_soft_cap or 0.0)
        self.mode = mode
        self.fa_version = 4
        self._parity_path: str | None = None
        self._parity_handle: TextIO | None = None
        self._parity_forward = 0
        if mode == CACHE_MODE_VALIDATE:
            path = os.environ.get(READER_PARITY_PATH_ENV, "")
            if not path:
                raise DGKVBackendError(
                    f"{CACHE_MODE_VALIDATE} requires {READER_PARITY_PATH_ENV} for its parity evidence"
                )
            try:
                self._parity_atol = float(os.environ[READER_PARITY_ATOL_ENV])
                self._parity_rtol = float(os.environ[READER_PARITY_RTOL_ENV])
            except (KeyError, ValueError) as error:
                raise DGKVBackendError(
                    f"{CACHE_MODE_VALIDATE} requires numeric {READER_PARITY_ATOL_ENV} "
                    f"and {READER_PARITY_RTOL_ENV}"
                ) from error
            self._parity_path = path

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

    @staticmethod
    def _validation_prefix_len(layer: AttentionLayer, metadata: DGKVInt4Metadata) -> int:
        """Read the exact committed prefix; the scheduler value is only a bound.

        The host readback is acceptable because the validation mode is never
        timed.  ``metadata.prefix_len_cpu`` comes from vLLM's optimistic
        ``seq_lens_cpu_upper_bound`` and runs one canvas ahead while a canvas
        is being denoised.
        """
        slot = int(layer.dgkv_request_slots[0].item())
        committed = int(layer.dgkv_committed_tokens[slot].item())
        return validation_prefix_length(committed, metadata.prefix_len_cpu)

    def _validation_prefix(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        payload: torch.Tensor,
        metadata: DGKVInt4Metadata,
        prefix_output: torch.Tensor,
        prefix_len: int,
    ) -> torch.Tensor:
        layer.dgkv_runtime_counters[_WHOLE_CACHE_F16_MATERIALIZATIONS].add_(1)
        layer.dgkv_runtime_counters[_WHOLE_CACHE_F16_BYTES].add_(
            prefix_len * self.num_kv_heads * self.head_size * 2 * query.element_size()
        )
        key_dense = torch.empty(
            prefix_len,
            self.num_kv_heads,
            self.head_size,
            dtype=query.dtype,
            device=query.device,
        )
        value_dense = torch.empty_like(key_dense)
        self.materialize_prefix_dense(
            layer,
            metadata,
            payload,
            key_dense,
            value_dense,
            prefix_len=prefix_len,
        )
        prefix_start = torch.tensor([0, prefix_len], dtype=torch.int32, device=query.device)
        window = validation_prefix_window(self.sliding_window, metadata.max_query_len)
        prefix_causal = torch.zeros(
            metadata.query_start_loc.shape[0] - 1, dtype=torch.bool, device=query.device
        )
        try:
            result, lse = self.flash_attn_varlen_func(
                q=query,
                k=key_dense,
                v=value_dense,
                out=prefix_output,
                cu_seqlens_q=metadata.query_start_loc,
                cu_seqlens_k=prefix_start,
                max_seqlen_q=metadata.max_query_len,
                max_seqlen_k=prefix_len,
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

    def _rope_parity(
        self,
        layer: AttentionLayer,
        current_key: torch.Tensor,
        count: int,
    ) -> dict[str, float]:
        """Compare the backend's current-token RoPE with vLLM's own rotation."""
        reference = getattr(layer, "dgkv_rope_reference", None)
        if not isinstance(reference, torch.Tensor):
            raise DGKVBackendError(
                "validation mode requires the patched model to publish dgkv_rope_reference"
            )
        reference = reference.reshape(-1, self.num_kv_heads, self.head_size)[:count].float()
        error = (current_key.float() - reference).abs().max()
        scale = reference.abs().max()
        return {
            "rope_max_abs_error": float(error.item()),
            "rope_reference_max_abs": float(scale.item()),
        }

    def _reader_parity(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        payload: torch.Tensor,
        metadata: DGKVInt4Metadata,
        prefix_output: torch.Tensor,
        prefix_lse: torch.Tensor,
    ) -> dict[str, float | int]:
        """Run the packed direct reader beside the materialized reference."""
        direct_output = torch.empty_like(query)
        direct_lse = torch.empty_like(prefix_lse)
        self.direct_prefix_attention(
            layer,
            metadata,
            query,
            payload,
            direct_output,
            direct_lse,
            scale=self.scale,
            sliding_window=self.sliding_window,
            logits_soft_cap=self.logits_soft_cap,
            prefix_len_cpu=metadata.prefix_len_cpu,
        )
        reference = prefix_output.float()
        error = (direct_output.float() - reference).abs()
        tolerance = self._parity_atol + self._parity_rtol * reference.abs()
        both_finite = torch.isfinite(prefix_lse) & torch.isfinite(direct_lse)
        lse_error = torch.where(
            both_finite, (direct_lse - prefix_lse).abs(), torch.zeros_like(prefix_lse)
        )
        return {
            # The element count makes the violation *rate* computable: two
            # correct readers accumulating in different orders leave a thin
            # tail, and a rate is the only way to tell that tail from a defect.
            "output_elements": int(direct_output.numel()),
            "output_max_abs_error": float(error.max().item()),
            "output_max_tolerance_ratio": float((error / tolerance).max().item()),
            "output_violations": int((error > tolerance).sum().item()),
            "output_nonfinite": int((~torch.isfinite(direct_output)).sum().item()),
            "lse_max_abs_error": float(lse_error.max().item()),
            "lse_finiteness_mismatches": int(
                (torch.isfinite(prefix_lse) != torch.isfinite(direct_lse)).sum().item()
            ),
        }

    def _write_parity(self, record: dict[str, object]) -> None:
        if self._parity_handle is None:
            assert self._parity_path is not None
            self._parity_handle = open(self._parity_path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        self._parity_handle.write(json.dumps(record, sort_keys=True) + "\n")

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
        if (
            query.dtype != _ACTIVATION_DTYPE
            or key.dtype != _ACTIVATION_DTYPE
            or value.dtype != _ACTIVATION_DTYPE
        ):
            self._fail_attention(layer, "Q, K, and V must all be bfloat16")
        if kv_cache.dtype != torch.uint8 or kv_cache.ndim != 5:
            self._fail_attention(layer, "paged payload must be a five-dimensional uint8 tensor")
        layer.dgkv_runtime_counters[_CURRENT_FA4_CALLS].add_(1)
        validating = self.mode == CACHE_MODE_VALIDATE
        parity: dict[str, object] = {}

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
        if validating:
            parity.update(self._rope_parity(layer, current_key, count))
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

        # DIRECT always launches the packed reader: it reads the committed
        # length from the GPU and a zero prefix costs no loop iterations.
        # VALIDATE sizes its explicit materialization from the same GPU count.
        prefix_len = self._validation_prefix_len(layer, attn_metadata) if validating else -1
        if not validating or prefix_len > 0:
            prefix_output = torch.empty_like(query)
            prefix_lse = torch.empty(
                self.num_heads,
                count,
                dtype=torch.float32,
                device=query.device,
            )
            if validating:
                prefix_lse = self._validation_prefix(
                    layer,
                    query,
                    kv_cache,
                    attn_metadata,
                    prefix_output,
                    prefix_len,
                )
                parity.update(
                    self._reader_parity(
                        layer, query, kv_cache, attn_metadata, prefix_output, prefix_lse
                    )
                )
            else:
                # The packed reader owns its prefix length.  Do not derive it
                # from a scheduler CPU mirror: the committed-token buffer is
                # updated by the GPU commit kernel and is the sole direct-read
                # source of truth.
                slot = layer.dgkv_request_slots[0]
                committed_len = layer.dgkv_committed_tokens[slot]
                has_prefix = (committed_len > 0).to(torch.int64)
                committed_groups = layer.dgkv_group_count[slot].to(torch.int64)
                layer.dgkv_runtime_counters[_PACKED_ATTENTION_CALLS].add_(
                    has_prefix
                )
                layer.dgkv_runtime_counters[_PACKED_PAYLOAD_LOGICAL_BYTES].add_(
                    has_prefix
                    * committed_len.to(torch.int64)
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
                            reader = self.direct_prefix_attention(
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
                        reader = self.direct_prefix_attention(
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
                _report_reader_resources(self.head_size, reader)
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
                )
        else:
            self.quantize_store_groups(
                layer,
                attn_metadata,
                key,
                value,
                kv_cache,
            )
        if validating:
            self._write_parity(
                {
                    "layer": int(layer.dgkv_layer_index),
                    "forward": self._parity_forward,
                    "causal": bool(attn_metadata.causal[0].item()),
                    "query_tokens": int(count),
                    "prefix_tokens": max(prefix_len, 0),
                    "scheduler_prefix_upper_bound": int(attn_metadata.prefix_len_cpu),
                    **parity,
                }
            )
            self._parity_forward += 1
        return output
