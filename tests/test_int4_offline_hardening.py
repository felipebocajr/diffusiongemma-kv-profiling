"""Extended offline unit and property tests for INT4 KV-cache hardening.

These tests validate:
1. Zero-prefix launch guard in materialize_prefix_dense.
2. Dual-track sequence length & committed prefix tracking (dgkv_committed_tokens).
3. Multi-canvas transitions across 20 groups (16 prompt + 4 canvas) with boundary checks.
4. Dynamic causal masking and negative offset protection.
5. Metadata state machine transitions requiring all 30 layer write bits.
6. Source-level verification of all 7 Triton kernel hardening fixes.
7. Prefix length synchronization logic for single-batch DiffusionGemma.

All tests are 100% offline and require no GPU.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from dgkv.int4_runtime.metadata import DGKVRequestMetadata, GroupState, MetadataError

ROOT = Path(__file__).parents[1]
KERNELS_FILE = ROOT / "src" / "dgkv" / "int4_runtime" / "triton_kernels.py"


def _get_triton_kernels():
    """Load triton_kernels with stubbed torch and vllm, restoring sys.modules cleanly."""
    _orig_torch = sys.modules.get("torch")
    _orig_vllm = sys.modules.get("vllm")

    if "torch" not in sys.modules:
        torch_mock = types.ModuleType("torch")
        torch_mock.Tensor = object
        torch_mock.float16 = "float16"
        torch_mock.bfloat16 = "bfloat16"
        torch_mock.float32 = "float32"
        torch_mock.uint8 = "uint8"
        torch_mock.empty_like = MagicMock()
        torch_mock.zeros = MagicMock()
        sys.modules["torch"] = torch_mock

    if "vllm" not in sys.modules:
        vllm_mod = types.ModuleType("vllm")
        triton_utils_mod = types.ModuleType("vllm.triton_utils")
        tl_mock = MagicMock()
        triton_mock = MagicMock()
        triton_mock.cdiv = lambda a, b: (a + b - 1) // b
        triton_mock.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
        # Both ``@triton.jit`` and ``@triton.jit(do_not_specialize=...)``.
        triton_mock.jit = lambda fn=None, **_: fn if fn is not None else (lambda inner: inner)
        triton_utils_mod.tl = tl_mock
        triton_utils_mod.triton = triton_mock
        vllm_mod.triton_utils = triton_utils_mod
        sys.modules["vllm"] = vllm_mod
        sys.modules["vllm.triton_utils"] = triton_utils_mod

    from dgkv.int4_runtime import triton_kernels

    if _orig_torch is None and "torch" in sys.modules:
        del sys.modules["torch"]
    if _orig_vllm is None and "vllm" in sys.modules:
        del sys.modules["vllm"]
        del sys.modules["vllm.triton_utils"]

    return triton_kernels


# ---------------------------------------------------------------------------
# Test 1: Zero-Prefix Launch Guard in materialize_prefix_dense
# ---------------------------------------------------------------------------


def test_materialize_prefix_zero_prefix_returns_cleanly() -> None:
    """materialize_prefix_dense must return immediately when prefix_len == 0 without calling kernel."""
    tk = _get_triton_kernels()
    with patch.object(tk, "_materialize_prefix_kernel") as mock_kernel:
        result = tk.materialize_prefix_dense(
            layer=None,
            metadata=None,
            payload=None,
            key_output=None,
            value_output=None,
            prefix_len=0,
        )
        assert result is None
        mock_kernel.__getitem__.assert_not_called()


def test_materialize_prefix_negative_prefix_returns_cleanly() -> None:
    """materialize_prefix_dense must return immediately when prefix_len < 0 without error."""
    tk = _get_triton_kernels()
    with patch.object(tk, "_materialize_prefix_kernel") as mock_kernel:
        for negative_len in (-1, -16, -1024):
            result = tk.materialize_prefix_dense(
                layer=None,
                metadata=None,
                payload=None,
                key_output=None,
                value_output=None,
                prefix_len=negative_len,
            )
            assert result is None
            mock_kernel.__getitem__.assert_not_called()


def test_materialize_prefix_positive_prefix_invokes_kernel_with_stride_bt_row() -> None:
    """materialize_prefix_dense invokes _materialize_prefix_kernel with stride_bt_row when prefix_len > 0."""
    tk = _get_triton_kernels()
    with patch.object(tk, "_materialize_prefix_kernel") as mock_kernel:
        mock_layer = MagicMock()
        mock_layer.dgkv_token_to_group.shape = (1, 5120)
        mock_layer.dgkv_group_start.shape = (1, 20)
        mock_layer.dgkv_rope_cos_sin_cache.shape = (5120, 256)
        mock_metadata = MagicMock()
        mock_metadata.block_table.stride.side_effect = lambda dim: 64 if dim == 0 else 1
        mock_payload = MagicMock()
        mock_payload.stride.side_effect = lambda dim: 100
        mock_payload.shape = (2, 10, 16)
        mock_key_out = MagicMock()
        mock_key_out.shape = (16, 8, 256)
        mock_key_out.stride.side_effect = lambda dim: 1
        mock_val_out = MagicMock()

        tk.materialize_prefix_dense(
            layer=mock_layer,
            metadata=mock_metadata,
            payload=mock_payload,
            key_output=mock_key_out,
            value_output=mock_val_out,
            prefix_len=16,
        )

        # triton.cdiv(16, 8) == 2, key_output.shape[1] == 8
        mock_kernel.__getitem__.assert_called_once_with((2, 8))
        called_kwargs = mock_kernel.__getitem__.return_value.call_args.kwargs
        assert "stride_bt_row" in called_kwargs
        assert called_kwargs["stride_bt_row"] == 64
        assert "stride_bt_block" in called_kwargs
        assert called_kwargs["stride_bt_block"] == 1


def test_apply_current_rope_zero_tokens_returns_cleanly() -> None:
    """apply_current_rope must return immediately when source has 0 tokens."""
    tk = _get_triton_kernels()
    with patch.object(tk, "_rope_current_kernel") as mock_kernel:
        mock_source = MagicMock()
        mock_source.shape = (0, 8, 256)
        tk.apply_current_rope(
            source=mock_source,
            positions=MagicMock(),
            cos_sin_cache=MagicMock(),
            output=MagicMock(),
        )
        mock_kernel.__getitem__.assert_not_called()


def test_quantize_store_groups_zero_tokens_returns_cleanly() -> None:
    """quantize_store_groups must return immediately when key has 0 tokens."""
    tk = _get_triton_kernels()
    with patch.object(tk, "_quantize_store_kernel") as mock_kernel:
        mock_key = MagicMock()
        mock_key.shape = (0, 8, 256)
        tk.quantize_store_groups(
            layer=MagicMock(),
            metadata=MagicMock(),
            key=mock_key,
            value=MagicMock(),
            payload=MagicMock(),
        )
        mock_kernel.__getitem__.assert_not_called()


def test_direct_prefix_attention_zero_tokens_returns_cleanly() -> None:
    """direct_prefix_attention must return immediately when query has 0 tokens."""
    tk = _get_triton_kernels()
    with patch.object(tk, "_direct_prefix_attention_kernel") as mock_kernel:
        mock_query = MagicMock()
        mock_query.shape = (0, 8, 256)
        tk.direct_prefix_attention(
            layer=MagicMock(),
            metadata=MagicMock(),
            query=mock_query,
            payload=MagicMock(),
            output=MagicMock(),
            lse=MagicMock(),
            scale=1.0,
            sliding_window=None,
            logits_soft_cap=0.0,
        )
        mock_kernel.__getitem__.assert_not_called()



# ---------------------------------------------------------------------------
# Test 2: Sequence Length and Committed Prefix Tracking
# ---------------------------------------------------------------------------


def test_gpu_resident_committed_prefix_tracks_only_finalized_groups() -> None:
    """Model the sole GPU-resident commit state across prompt/canvas boundaries."""
    dgkv_committed_tokens = np.zeros(1, dtype=np.int32)
    prompt_len = 4096
    dgkv_committed_tokens[0] += prompt_len
    assert dgkv_committed_tokens[0] == prompt_len

    # Denoising is transient: no persistent reader state advances during its
    # 48 forwards.  The direct reader consumes this one device buffer only.
    for _denoise_step in range(48):
        assert dgkv_committed_tokens[0] == prompt_len

    dgkv_committed_tokens[0] += 256
    first_eos_rel = 41
    finalized_canvas_tokens = first_eos_rel + 1
    dgkv_committed_tokens[0] += finalized_canvas_tokens
    assert dgkv_committed_tokens[0] == 4096 + 256 + 42
    assert 256 - finalized_canvas_tokens == 214

    backend_source = (ROOT / "src" / "dgkv" / "int4_runtime" / "vllm_backend.py").read_text(
        encoding="utf-8"
    )
    assert "_dgkv_committed_tokens_cpu" not in backend_source
    assert "committed_len = _request_state(layer.dgkv_committed_tokens, layer)" in backend_source


def test_eos_token_truncation_detection_boundary() -> None:
    """Verify GPU EOS scan logic correctly truncates write length to first EOS + 1."""
    # EOS token IDs: 1 (EOS), 106 (end_of_turn), 50 (extra EOS)
    eos_tokens = {1, 106, 50}

    # Case A: EOS at token 0 (immediate termination)
    draft_tokens = np.zeros(256, dtype=np.int32)
    draft_tokens[0] = 1  # EOS at index 0
    eos_mask = np.isin(draft_tokens, list(eos_tokens))
    first_eos = int(np.argmax(eos_mask))
    valid_tokens = first_eos + 1
    assert valid_tokens == 1

    # Case B: EOS at token 127
    draft_tokens = np.full(256, 999, dtype=np.int32)
    draft_tokens[127] = 106
    draft_tokens[150] = 1  # Later EOS should be ignored
    eos_mask = np.isin(draft_tokens, list(eos_tokens))
    first_eos = int(np.argmax(eos_mask))
    valid_tokens = first_eos + 1
    assert valid_tokens == 128

    # Case C: No EOS in draft (full 256 tokens)
    draft_tokens = np.full(256, 999, dtype=np.int32)
    eos_mask = np.isin(draft_tokens, list(eos_tokens))
    if not np.any(eos_mask):
        valid_tokens = 256
    assert valid_tokens == 256


# ---------------------------------------------------------------------------
# Test 3: Multi-Canvas Transitions Across 20 Groups
# ---------------------------------------------------------------------------


def _write_all_layers(metadata: DGKVRequestMetadata, slot: int, group_ids: tuple[int, ...]) -> None:
    for group_id in group_ids:
        for layer_idx in range(metadata.num_layers):
            metadata.record_layer_write(slot, group_id, layer_idx)


def test_twenty_explicit_groups_across_prompt_and_four_canvases() -> None:
    """Verify exact 20 groups (16 prompt + 4 canvas) lifecycle with 30 layers."""
    metadata = DGKVRequestMetadata(request_slots=1, max_groups=20, max_model_len=5120, num_layers=30)
    slot = 0

    # 1. Prompt prefill: 16 groups x 256 tokens = 4096 tokens
    prompt_groups = metadata.begin_groups(
        slot,
        start_offset=0,
        valid_lengths=(256,) * 16,
    )
    assert len(prompt_groups) == 16
    assert prompt_groups == tuple(range(16))
    _write_all_layers(metadata, slot, prompt_groups)
    metadata.commit_pending(slot)

    assert metadata.group_count[slot] == 16
    assert metadata.committed_token_count(slot) == 4096

    # 2. Four canvases sequentially (groups 16, 17, 18, 19)
    for canvas_idx in range(4):
        offset = 4096 + canvas_idx * 256
        group_ids = metadata.begin_groups(
            slot,
            start_offset=offset,
            valid_lengths=(256,),
        )
        expected_group = 16 + canvas_idx
        assert group_ids == (expected_group,)
        _write_all_layers(metadata, slot, group_ids)
        metadata.commit_pending(slot)

        assert metadata.group_count[slot] == expected_group + 1
        assert metadata.committed_token_count(slot) == offset + 256

    # Final state assertions
    assert metadata.group_count[slot] == 20
    assert metadata.committed_token_count(slot) == 5120
    assert np.all(metadata.group_state[slot] == GroupState.COMMITTED)

    # Invariant: Every token t in [0, 5119] maps to group t // 256
    for t in (0, 255, 256, 4095, 4096, 4351, 4352, 5119):
        group_id, pos = metadata.lookup(slot, t)
        assert group_id == t // 256
        assert pos == t


def test_discontinuous_original_positions_preserved() -> None:
    """Original positions must not be inferred solely from logical token indices."""
    metadata = DGKVRequestMetadata(request_slots=1, max_groups=2, max_model_len=512, num_layers=30)
    slot = 0

    custom_positions = np.array([5000, 5005, 5010, 5015], dtype=np.int32)
    group_ids = metadata.begin_groups(
        slot,
        start_offset=0,
        valid_lengths=(4,),
        original_positions=custom_positions,
    )
    _write_all_layers(metadata, slot, group_ids)
    metadata.commit_pending(slot)

    for i, expected_pos in enumerate(custom_positions):
        group_id, pos = metadata.lookup(slot, i)
        assert group_id == 0
        assert pos == expected_pos


def test_boundary_overflow_rejected_at_max_groups_and_len() -> None:
    """Exceeding max_groups or max_model_len must raise MetadataError and leave state intact."""
    # Test max_groups rejection
    metadata = DGKVRequestMetadata(request_slots=1, max_groups=2, max_model_len=1024, num_layers=30)
    slot = 0

    g0 = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))
    _write_all_layers(metadata, slot, g0)
    metadata.commit_pending(slot)

    g1 = metadata.begin_groups(slot, start_offset=256, valid_lengths=(256,))
    _write_all_layers(metadata, slot, g1)
    metadata.commit_pending(slot)

    # Both groups are committed, total 2 groups
    assert metadata.group_count[slot] == 2

    # Attempting a 3rd group must fail with max_groups
    with pytest.raises(MetadataError, match="max_groups"):
        metadata.begin_groups(slot, start_offset=512, valid_lengths=(10,))

    # State remains uncorrupted
    assert metadata.group_count[slot] == 2
    assert metadata.committed_token_count(slot) == 512

    # Test max_model_len rejection
    metadata_len = DGKVRequestMetadata(request_slots=1, max_groups=10, max_model_len=512, num_layers=30)
    g_len = metadata_len.begin_groups(slot, start_offset=0, valid_lengths=(256,))
    _write_all_layers(metadata_len, slot, g_len)
    metadata_len.commit_pending(slot)

    with pytest.raises(MetadataError, match="max_model_len"):
        metadata_len.begin_groups(slot, start_offset=256, valid_lengths=(256, 10))


# ---------------------------------------------------------------------------
# Test 4: Dynamic Causal Masking & Negative Offset Protection
# ---------------------------------------------------------------------------


def test_negative_offset_and_out_of_bounds_protection() -> None:
    """Metadata lookups and writes with negative or out-of-bounds indices must be blocked."""
    metadata = DGKVRequestMetadata(request_slots=1, max_groups=2, max_model_len=512, num_layers=30)
    slot = 0

    # Negative slot
    with pytest.raises(MetadataError, match="out of range"):
        metadata.lookup(-1, 0)
    with pytest.raises(MetadataError, match="out of range"):
        metadata.committed_token_count(-1)

    # Out of range slot
    with pytest.raises(MetadataError, match="out of range"):
        metadata.lookup(1, 0)

    # Negative token index
    with pytest.raises(MetadataError, match="out of range"):
        metadata.lookup(slot, -1)

    # Token index >= max_model_len
    with pytest.raises(MetadataError, match="out of range"):
        metadata.lookup(slot, 512)

    # Uncommitted token lookup
    with pytest.raises(MetadataError, match="committed group"):
        metadata.lookup(slot, 0)

    # Negative layer index in record_layer_write
    with pytest.raises(MetadataError, match="layer index"):
        metadata.record_layer_write(slot, 0, -1)

    # Layer index >= 30
    with pytest.raises(MetadataError, match="layer index"):
        metadata.record_layer_write(slot, 0, 30)

    # Negative group_id in record_layer_write
    with pytest.raises(MetadataError, match="group ID"):
        metadata.record_layer_write(slot, -1, 0)

    # Group ID >= max_groups
    with pytest.raises(MetadataError, match="group ID"):
        metadata.record_layer_write(slot, 2, 0)


def test_sliding_window_causal_masking_contract() -> None:
    """Simulate sliding window masking logic across canvas boundaries."""
    sliding_window = 1024
    max_model_len = 5120

    # Query token inside Canvas 1 at position 4500
    query_pos = 4500
    # In sliding window, active tokens must satisfy:
    # key_pos >= query_pos - (sliding_window - 1)
    min_active_key_pos = query_pos - (sliding_window - 1)  # 4500 - 1023 = 3477

    all_keys = np.arange(max_model_len)

    # Token mask for committed keys (suppose 4608 tokens committed)
    committed_mask = all_keys < 4608

    # Causal mask: key <= query_pos
    causal_mask = all_keys <= query_pos

    # Sliding window mask
    sliding_mask = all_keys >= min_active_key_pos

    active_mask = committed_mask & causal_mask & sliding_mask

    # Keys in [3477, 4500] are active (exactly 1024 tokens)
    active_keys = all_keys[active_mask]
    assert active_keys[0] == 3477
    assert active_keys[-1] == 4500
    assert len(active_keys) == 1024

    # Older keys (0..3476) are masked out
    assert not np.any(active_mask[:3477])
    # Future keys (4501..) are masked out
    assert not np.any(active_mask[4501:])


# ---------------------------------------------------------------------------
# Test 5: Metadata State Transitions (FREE -> WRITING -> COMMITTED) All 30 Layers
# ---------------------------------------------------------------------------


def test_metadata_state_machine_requires_all_thirty_layers() -> None:
    """A group can transition from WRITING to COMMITTED only when all 30 layers have written."""
    metadata = DGKVRequestMetadata(request_slots=1, max_groups=4, max_model_len=1024, num_layers=30)
    slot = 0

    assert metadata.required_layer_mask == (1 << 30) - 1

    (group_id,) = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))
    assert metadata.group_state[slot, group_id] == GroupState.WRITING
    assert metadata.layer_write_mask[slot, group_id] == 0

    # Committing before any layers write must fail
    with pytest.raises(MetadataError, match="every layer"):
        metadata.commit_pending(slot)

    # Write layers 0 through 28 (29 layers written, 1 layer missing)
    for layer_idx in range(29):
        metadata.record_layer_write(slot, group_id, layer_idx)
        # Cannot commit yet
        with pytest.raises(MetadataError, match="every layer"):
            metadata.commit_pending(slot)
        assert metadata.group_state[slot, group_id] == GroupState.WRITING

    # Verify bitmask has 29 bits set
    assert metadata.layer_write_mask[slot, group_id] == (1 << 29) - 1

    # Duplicate write on layer 10 must raise error
    with pytest.raises(MetadataError, match="rewrite a pending group"):
        metadata.record_layer_write(slot, group_id, 10)

    # Write final 30th layer (layer 29)
    metadata.record_layer_write(slot, group_id, 29)
    assert metadata.layer_write_mask[slot, group_id] == (1 << 30) - 1

    # Now commit must succeed!
    committed = metadata.commit_pending(slot)
    assert committed == (group_id,)
    assert metadata.group_state[slot, group_id] == GroupState.COMMITTED

    # Committed group is immutable: cannot receive more layer writes
    with pytest.raises(MetadataError, match="only a WRITING"):
        metadata.record_layer_write(slot, group_id, 0)


def test_abort_slot_and_reset_slot_cycle() -> None:
    """Aborting a slot invalidates all subsequent operations until reset_slot is called."""
    metadata = DGKVRequestMetadata(request_slots=1, max_groups=2, max_model_len=512, num_layers=30)
    slot = 0

    metadata.begin_groups(slot, start_offset=0, valid_lengths=(128,))
    metadata.record_layer_write(slot, 0, 0)
    # Abort due to error in layer 1
    metadata.abort_slot(slot)

    assert not metadata.request_valid[slot]

    # Every operation on slot must raise
    with pytest.raises(MetadataError, match="invalidated"):
        metadata.lookup(slot, 0)
    with pytest.raises(MetadataError, match="invalidated"):
        metadata.commit_pending(slot)
    with pytest.raises(MetadataError, match="invalidated"):
        metadata.begin_groups(slot, start_offset=0, valid_lengths=(128,))

    # Reset slot restores functionality
    metadata.reset_slot(slot)
    assert metadata.request_valid[slot]
    assert metadata.group_count[slot] == 0
    assert np.all(metadata.group_state[slot] == GroupState.FREE)
    assert np.all(metadata.token_to_group[slot] == -1)


# ---------------------------------------------------------------------------
# Test 6: Source-Level Verification of the 7 Hardening Fixes
# ---------------------------------------------------------------------------


def test_triton_kernels_source_contains_all_seven_hardening_fixes() -> None:
    """Verify that all 7 hardening fixes are statically present in triton_kernels.py source."""
    source = KERNELS_FILE.read_text(encoding="utf-8")

    # Fix 1: group_id >= 0 in _write_group_headers_kernel
    assert "in_range = causal & valid & (length > 0) & (group_id >= 0) & (group_id < max_groups)" in source

    # Fix 2: Masked group-state loads with group_id >= 0
    assert "mask=(group_id >= 0) & (group_id < max_groups)" in source

    # Fix 3: token_in_bounds check in _quantize_store_kernel
    assert "token_in_bounds = (source_token < num_tokens) & token_mask[:, None]" in source
    assert "matrix_mask = causal & valid & (state == WRITING) & token_in_bounds & pair_mask[None, :]" in source

    # Fix 4: Position bounds check in _rope_current_kernel
    assert "max_position: tl.constexpr" in source
    assert "position_valid = (position >= 0) & (position < max_position)" in source
    assert "mask=valid & position_valid" in source

    # Fix 5: Early return in materialize_prefix_dense
    assert "if prefix_len <= 0:\n        return" in source

    # Fix 6: Multi-slot stride in block_table lookup
    assert "block_table_ptr + slot * stride_bt_row + (logical // block_size) * stride_bt_block" in source
    assert "block_table_ptr + slot * stride_bt_row + (token // block_size) * stride_bt_block" in source
    assert "stride_bt_row=metadata.block_table.stride(0)" in source

    # Fix 7: Dequantized values rounded to the activation dtype in the direct
    # reader, which holds K as its two RoPE halves.
    assert "key_value_low = (key_low.to(tl.float32) * scale_low).to(activation).to(tl.float32)" in source
    assert "key_value_high = (key_high.to(tl.float32) * scale_high).to(activation).to(tl.float32)" in source
    assert "values = (signed_v.to(tl.float32) * scale_v).to(activation)" in source


# ---------------------------------------------------------------------------
# Test 7: Prefix Length Synchronization Logic
# ---------------------------------------------------------------------------


def test_prefix_length_extraction_rules() -> None:
    """Test the prefix length extraction logic used in DGKVInt4MetadataBuilder."""
    _orig_torch = sys.modules.get("torch")
    _orig_vllm = sys.modules.get("vllm")
    backend_module_name = "dgkv.int4_runtime.vllm_backend"
    kernels_module_name = "dgkv.int4_runtime.triton_kernels"
    _orig_backend = sys.modules.pop(backend_module_name, None)
    _orig_kernels = sys.modules.pop(kernels_module_name, None)

    class MockTensor:
        def __init__(self, numel_val=1, dtype="int32"):
            self._numel = numel_val
            self.dtype = dtype

        def numel(self):
            return self._numel

        def __getitem__(self, idx):
            return self

    if "torch" not in sys.modules:
        torch_mock = types.ModuleType("torch")
        torch_mock.Tensor = MockTensor
        torch_mock.float16 = "float16"
        torch_mock.bfloat16 = "bfloat16"
        torch_mock.float32 = "float32"
        torch_mock.uint8 = "uint8"
        torch_mock.empty_like = MagicMock()
        torch_mock.zeros = MagicMock()
        sys.modules["torch"] = torch_mock
    for dtype in ("int32", "bool"):
        if not hasattr(sys.modules["torch"], dtype):
            setattr(sys.modules["torch"], dtype, dtype)

    for mod_name in [
        "vllm",
        "vllm.config",
        "vllm.config.cache",
        "vllm.logger",
        "vllm.platforms",
        "vllm.platforms.interface",
        "vllm.v1.attention",
        "vllm.v1.attention.backend",
        "vllm.v1.attention.backends",
        "vllm.v1.attention.backends.fa_utils",
        "vllm.v1.attention.ops",
        "vllm.v1.attention.ops.merge_attn_states",
        "vllm.triton_utils",
    ]:
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)

    sys.modules["vllm.config.cache"].CacheDType = MagicMock()
    sys.modules["vllm.config"].get_current_vllm_config = MagicMock()
    sys.modules["vllm.logger"].init_logger = MagicMock()
    sys.modules["vllm.platforms"].current_platform = MagicMock()
    sys.modules["vllm.platforms.interface"].DeviceCapability = MagicMock()

    class MockBuilderBase:
        def __init__(self, *args, **kwargs):
            pass

        def _init_reorder_batch_threshold(self, threshold):
            pass

        @classmethod
        def __class_getitem__(cls, item):
            return cls

    backend_mod = sys.modules["vllm.v1.attention.backend"]
    backend_mod.AttentionBackend = type("AttentionBackend", (), {})
    backend_mod.AttentionCGSupport = type("AttentionCGSupport", (), {"UNIFORM_BATCH": 1})
    backend_mod.AttentionImpl = MockBuilderBase
    backend_mod.AttentionLayer = type("AttentionLayer", (), {})
    backend_mod.AttentionMetadata = type("AttentionMetadata", (), {})
    backend_mod.AttentionMetadataBuilder = MockBuilderBase
    backend_mod.AttentionType = type("AttentionType", (), {"DECODER": 1})
    backend_mod.CommonAttentionMetadata = type("CommonAttentionMetadata", (), {})

    fa_utils = sys.modules["vllm.v1.attention.backends.fa_utils"]
    fa_utils.get_flash_attn_version = MagicMock()
    fa_utils.is_fa_version_supported = MagicMock()
    fa_utils.is_flash_attn_varlen_func_available = MagicMock(return_value=False)

    merge_mod = sys.modules["vllm.v1.attention.ops.merge_attn_states"]
    merge_mod.merge_attn_states = MagicMock()

    triton_utils = sys.modules["vllm.triton_utils"]
    triton_utils.tl = None
    triton_utils.triton = None

    # The pinned vLLM module deliberately omits flash_attn_varlen_func when
    # compiled GPU extensions are unavailable.  Importing the DGKV backend
    # must still work so the CPU-only release audit can exercise its profiler
    # guard before the image is published.
    from dgkv.int4_runtime.vllm_backend import DGKVBackendError, DGKVInt4MetadataBuilder

    builder = DGKVInt4MetadataBuilder(MagicMock(), MagicMock(), MagicMock(), MagicMock())

    # Case 1: invalid query length (query_start_loc_cpu[1] - query_start_loc_cpu[0] <= 0)
    mock_meta = MagicMock()
    mock_meta.num_reqs = 1
    mock_meta.positions = MockTensor(10)
    mock_meta.causal = MockTensor(1, dtype=sys.modules["torch"].int32)
    mock_meta.query_start_loc_cpu = np.array([0, 0])
    mock_meta.seq_lens_cpu_upper_bound = np.array([4096])
    mock_meta.max_seq_len = 5120
    with pytest.raises(DGKVBackendError, match="invalid query/prefix lengths"):
        builder.build(0, mock_meta)

    # Case 2: negative prefix length (prefix_len < 0)
    mock_meta.query_start_loc_cpu = np.array([0, 256])
    mock_meta.seq_lens_cpu_upper_bound = np.array([128])
    with pytest.raises(DGKVBackendError, match="invalid query/prefix lengths"):
        builder.build(0, mock_meta)

    # Case 3: multi-request rejected (num_reqs != 1)
    mock_meta.num_reqs = 2
    with pytest.raises(DGKVBackendError, match="max_num_seqs=1"):
        builder.build(0, mock_meta)

    # Case 4: the validation-only size is derived from scheduler metadata;
    # direct packed attention itself reads dgkv_committed_tokens on GPU.
    mock_meta.num_reqs = 1
    mock_meta.seq_lens = MockTensor(1)
    mock_meta.slot_mapping = MockTensor(1)
    mock_meta.block_table_tensor = MockTensor(1)
    mock_meta.query_start_loc = MockTensor(1)
    mock_meta.num_actual_tokens = 256
    mock_meta.max_query_len = 256
    mock_meta.max_seq_len = 5120
    mock_meta.seq_lens_cpu_upper_bound = np.array([4352])
    res = builder.build(0, mock_meta)
    assert res.prefix_len_cpu == 4096

    # Case 5: a scheduler prefix larger than the declared model limit is
    # rejected before the validation materialization launch.
    mock_meta.seq_lens_cpu_upper_bound = np.array([6000])
    with pytest.raises(DGKVBackendError, match="invalid query/prefix lengths"):
        builder.build(0, mock_meta)

    # Case 6: the causal flag must be the model's int32 buffer (vllm#51994);
    # a bool flag means an unpatched model state or a cast copy.
    mock_meta.seq_lens_cpu_upper_bound = np.array([4352])
    mock_meta.causal = MockTensor(1, dtype=sys.modules["torch"].bool)
    with pytest.raises(DGKVBackendError, match="int32 causal buffer"):
        builder.build(0, mock_meta)

    # Clean up stubs
    if _orig_torch is None and "torch" in sys.modules:
        del sys.modules["torch"]
    if _orig_vllm is None and "vllm" in sys.modules:
        for m in list(sys.modules.keys()):
            if m == "vllm" or m.startswith("vllm."):
                del sys.modules[m]
    sys.modules.pop(backend_module_name, None)
    sys.modules.pop(kernels_module_name, None)
    if _orig_backend is not None:
        sys.modules[backend_module_name] = _orig_backend
    if _orig_kernels is not None:
        sys.modules[kernels_module_name] = _orig_kernels
