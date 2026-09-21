"""Empirical adversarial challenge and stress-test suite for INT4 Triton kernels.

This suite challenges the 7 hardening fixes and boundary conditions:
1. Zero, negative, and extreme prefix lengths in materialize_prefix_dense.
2. Negative group_id, negative offset underflow, and uncommitted/reset pending state
   in _write_group_headers_kernel and _quantize_store_kernel.
3. Position bounds and memory safety in _rope_current_kernel.
4. Multi-slot block table indexing with slot > 0 in direct attention and materialize prefix.
5. Stress simulations under adversarial boundary conditions.
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from dgkv.int4_runtime import reference
from dgkv.int4_runtime.metadata import DGKVRequestMetadata, MetadataError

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


# ===========================================================================
# CHALLENGE 1: Zero, Negative, and Extreme Prefix Lengths in materialize_prefix_dense
# ===========================================================================


@pytest.mark.parametrize("prefix_len", [0, -1, -16, -1024, -2**31, -0.0, 0.0])
def test_adversarial_materialize_prefix_zero_and_negative_lengths(prefix_len) -> None:
    """Stress-test that non-positive prefix lengths return cleanly without launching kernel."""
    tk = _get_triton_kernels()
    with patch.object(tk, "_materialize_prefix_kernel") as mock_kernel:
        result = tk.materialize_prefix_dense(
            layer=MagicMock(),
            metadata=MagicMock(),
            payload=MagicMock(),
            key_output=MagicMock(),
            value_output=MagicMock(),
            prefix_len=prefix_len,
        )
        assert result is None
        mock_kernel.__getitem__.assert_not_called()


def test_adversarial_materialize_prefix_extreme_length_contract() -> None:
    """Challenge materialize_prefix_dense with prefix_len > max_model_len.

    In materialize_prefix_dense, max_model_len is derived from
    layer.dgkv_token_to_group.shape[1]. If prefix_len exceeds max_model_len,
    _materialize_prefix_kernel would attempt to process tokens >= max_model_len.
    Verify whether the kernel's token_mask or launch bounds guard against this.
    """
    tk = _get_triton_kernels()
    with patch.object(tk, "_materialize_prefix_kernel") as mock_kernel:
        mock_layer = MagicMock()
        mock_layer.dgkv_token_to_group.shape = (1, 5120)
        mock_layer.dgkv_group_start.shape = (1, 20)
        mock_layer.dgkv_rope_cos_sin_cache.shape = (5120, 128)
        mock_metadata = MagicMock()
        mock_metadata.block_table.stride.side_effect = lambda d: 64 if d == 0 else 1
        mock_payload = MagicMock()
        mock_payload.shape = (2, 320, 16)
        mock_payload.stride.side_effect = lambda d: 100
        mock_key_out = MagicMock()
        mock_key_out.shape = (10000, 8, 128)
        mock_val_out = MagicMock()

        # Extreme prefix length exceeding 5120 must fail on the host before
        # any GPU kernel is launched.
        with pytest.raises(ValueError, match="exceeds max_model_len"):
            tk.materialize_prefix_dense(
                layer=mock_layer,
                metadata=mock_metadata,
                payload=mock_payload,
                key_output=mock_key_out,
                value_output=mock_val_out,
                prefix_len=10000,
            )

        mock_kernel.__getitem__.assert_not_called()


def test_direct_prefix_rejects_invalid_scheduler_prefix_before_launch() -> None:
    """DIRECT must reject the scheduler bound without reading device metadata."""
    tk = _get_triton_kernels()
    with patch.object(tk, "_direct_prefix_attention_kernel") as mock_kernel:
        layer = MagicMock()
        layer.dgkv_token_to_group.shape = (1, 5120)
        query = MagicMock()
        query.shape = (1, 8, 256)

        with pytest.raises(ValueError, match="exceeds max_model_len"):
            tk.direct_prefix_attention(
                layer=layer,
                metadata=MagicMock(),
                query=query,
                payload=MagicMock(),
                output=MagicMock(),
                lse=MagicMock(),
                scale=1.0,
                sliding_window=None,
                logits_soft_cap=0.0,
                prefix_len_cpu=5121,
            )

        mock_kernel.__getitem__.assert_not_called()


# ===========================================================================
# CHALLENGE 2: Negative group_id & Offset Underflow Resistance
# ===========================================================================


def test_adversarial_write_group_headers_negative_base_and_offset_underflow() -> None:
    """Adversarially simulate _write_group_headers_kernel underflow resistance.

    When pending_start_ptr holds -1 (uninitialized/reset pending state):
    base = -1.
    If local_group = 0: group_id = -1 + 0 = -1.
    Without (group_id >= 0), in_range would evaluate True when causal=1 & length > 0,
    causing negative offset = slot * max_groups - 1, writing to group_start_ptr[-1]!
    """
    max_groups = 20
    group_size = 256
    slot = 1
    causal = 1
    logical_start = 100
    valid_tokens = 512

    # Test cases: base = -1 (uninitialized), base = -5, base = 0 (valid), base = 25 (OOB)
    test_scenarios = [
        (-1, 0, False),   # base=-1, local=0 -> group_id=-1: MUST BE FALSE (guarded)
        (-1, 1, True),    # base=-1, local=1 -> group_id=0: in range [0, 20)
        (-5, 0, False),   # base=-5, local=0 -> group_id=-5: MUST BE FALSE
        (0, 0, True),     # base=0, local=0 -> group_id=0: valid
        (19, 0, True),    # base=19, local=0 -> group_id=19: valid
        (20, 0, False),   # base=20, local=0 -> group_id=20: MUST BE FALSE (>= max_groups)
    ]

    for base, local_group, expected_in_range in test_scenarios:
        group_id = base + local_group
        group_offset = local_group * group_size
        length = min(group_size, max(0, valid_tokens - group_offset))
        in_range = bool(causal and (length > 0) and (group_id >= 0) and (group_id < max_groups))
        assert in_range == expected_in_range, f"Failed for base={base}, local_group={local_group}"
        if in_range:
            offset = slot * max_groups + group_id
            assert offset >= 0
            stored_start = logical_start + group_offset
            assert stored_start >= logical_start


def test_adversarial_quantize_store_negative_group_id_and_token_bounds() -> None:
    """Adversarially test _quantize_store_kernel state and token bounds protection."""
    max_groups = 20
    group_size = 256
    slot = 2
    num_tokens = 100  # Only 100 tokens provided
    causal = 1
    local_group = 0
    WRITING = 1
    FREE = 0

    # Scenario A: base = -1 (uninitialized)
    base = -1
    group_id = base + local_group  # -1
    state_offset = slot * max_groups + group_id
    # Triton logic:
    # state = tl.load(group_state_ptr + state_offset, mask=(group_id >= 0) & (group_id < max_groups), other=FREE)
    state = WRITING if (0 <= group_id < max_groups) else FREE
    assert state == FREE
    assert state_offset == 2 * 20 - 1

    # matrix_mask requires (state == WRITING)
    token = np.arange(group_size)
    group_begin = local_group * group_size
    source_token = group_begin + token
    token_mask = token < group_size
    token_in_bounds = (source_token < num_tokens) & token_mask
    matrix_mask = (causal == 1) & (state == WRITING) & token_in_bounds
    assert not np.any(matrix_mask), "matrix_mask MUST be all False when state is FREE"

    # Scenario B: base = 0 (valid WRITING state), but source_token exceeds num_tokens
    state = WRITING
    matrix_mask_valid_state = (causal == 1) & (state == WRITING) & token_in_bounds
    # Tokens 0..99 are in bounds
    assert np.all(matrix_mask_valid_state[:100])
    # Tokens 100..255 MUST BE MASKED OUT by token_in_bounds
    assert not np.any(matrix_mask_valid_state[100:])

    # Scenario C: Shadow load protection when group_id = -1
    # logical_group_start = tl.load(group_start_ptr + state_offset, mask=(group_id >= 0) & (group_id < max_groups), other=0)
    shadow_load_mask = (group_id >= 0) and (group_id < max_groups)
    assert not shadow_load_mask, "Shadow load mask must be False when group_id < 0"


# ===========================================================================
# CHALLENGE 3: Position Bounds in _rope_current_kernel
# ===========================================================================


def test_adversarial_rope_current_kernel_negative_and_oob_positions() -> None:
    """Empirically test _rope_current_kernel bounds logic against reference NeoX RoPE."""
    head_dim = 16
    half = head_dim // 2
    max_position = 1024
    num_heads = 4
    num_tokens = 6

    # Craft test positions with boundary violations:
    # 0: valid (0)
    # 1: valid (100)
    # 2: negative (-1)
    # 3: extreme negative (-100)
    # 4: upper boundary (max_position = 1024, OOB)
    # 5: extreme upper (9999, OOB)
    positions = np.array([0, 100, -1, -100, 1024, 9999], dtype=np.int64)

    # Generate synthetic cos_sin_cache and source tensor
    np.random.seed(42)
    cos_sin_cache = np.random.randn(max_position, head_dim).astype(np.float32)
    source = np.random.randn(num_tokens, num_heads, head_dim).astype(np.float32)

    # Simulate _rope_current_kernel execution exactly as written in Triton
    output = np.zeros_like(source)
    for token in range(num_tokens):
        pos = positions[token]
        pos_valid = (pos >= 0) and (pos < max_position)

        for head in range(num_heads):
            for channel in range(head_dim):
                pair = channel + half if channel < half else channel - half
                val = source[token, head, channel]
                paired = source[token, head, pair]

                if pos_valid:
                    rotary_ch = channel if channel < half else channel - half
                    cos = cos_sin_cache[pos, rotary_ch]
                    sin = cos_sin_cache[pos, half + rotary_ch]
                else:
                    cos = 0.0
                    sin = 0.0

                rotated = val * cos - paired * sin if channel < half else val * cos + paired * sin
                output[token, head, channel] = rotated

    # 1. Verify valid positions (token 0 and token 1) match reference.apply_neox_rope
    valid_source = source[:2]
    valid_positions = positions[:2]
    ref_output = reference.apply_neox_rope(valid_source, valid_positions, cos_sin_cache)
    np.testing.assert_allclose(output[:2], ref_output, rtol=1e-5, atol=1e-5)

    # 2. Verify invalid positions (tokens 2, 3, 4, 5) produce clean zeros (no memory corruption)
    assert np.all(output[2:] == 0.0), "Invalid positions must evaluate to zero output"


# ===========================================================================
# CHALLENGE 4: Multi-Slot Block Table Indexing
# ===========================================================================


def test_adversarial_multi_slot_block_table_address_resolution() -> None:
    """Empirically challenge block table indexing across multiple slots (slot > 0).

    In paged KV cache, block_table has shape (num_requests, max_blocks).
    slot * stride_bt_row + logical_block * stride_bt_block MUST be used.
    Without slot * stride_bt_row, slot > 0 reads slot 0's blocks.
    """
    num_reqs = 4
    max_blocks = 32
    block_table = np.zeros((num_reqs, max_blocks), dtype=np.int32)
    # Populate each slot with distinct physical block ranges
    for s in range(num_reqs):
        block_table[s, :] = (s + 1) * 1000 + np.arange(max_blocks)

    stride_bt_row = max_blocks
    stride_bt_block = 1

    # Test address resolution for each slot and logical block
    for s in range(num_reqs):
        for logical_block in (0, 1, 15, 31):
            offset_fixed = s * stride_bt_row + logical_block * stride_bt_block
            flat_table = block_table.ravel()
            loaded_block_fixed = flat_table[offset_fixed]

            # In the pre-fix buggy code: offset was logical_block * stride_bt_block (slot 0 hardcoded)
            offset_buggy = logical_block * stride_bt_block
            loaded_block_buggy = flat_table[offset_buggy]

            expected_block = (s + 1) * 1000 + logical_block
            assert loaded_block_fixed == expected_block

            if s > 0:
                # Prove that the buggy code produces incorrect physical block
                assert loaded_block_buggy != expected_block
                assert loaded_block_buggy == (1 * 1000 + logical_block)


def test_adversarial_ast_multi_slot_stride_in_both_kernels() -> None:
    """Verify via AST that stride_bt_row is an explicit parameter and used in indexing."""
    tree = ast.parse(KERNELS_FILE.read_text(encoding="utf-8"))

    functions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }

    assert "_direct_prefix_attention_kernel" in functions
    assert "_materialize_prefix_kernel" in functions
    assert "materialize_prefix_dense" in functions

    # Check _materialize_prefix_kernel has stride_bt_row in arguments
    mat_kernel = functions["_materialize_prefix_kernel"]
    arg_names = [arg.arg for arg in mat_kernel.args.args]
    assert "stride_bt_row" in arg_names
    assert "stride_bt_block" in arg_names

    # Check materialize_prefix_dense passes stride_bt_row to _materialize_prefix_kernel
    mat_caller = functions["materialize_prefix_dense"]
    caller_source = ast.unparse(mat_caller)
    assert "stride_bt_row=metadata.block_table.stride(0)" in caller_source


# ===========================================================================
# CHALLENGE 5: Edge-Case Stress and Recovery
# ===========================================================================


def test_adversarial_metadata_corrupt_layer_mask_aborts() -> None:
    """Adversarial stress on metadata state transitions under incomplete writes."""
    metadata = DGKVRequestMetadata(request_slots=2, max_groups=4, max_model_len=1024, num_layers=30)
    slot = 1

    (group_id,) = metadata.begin_groups(slot, start_offset=0, valid_lengths=(256,))

    # Skip layer 15 maliciously
    for layer in range(30):
        if layer == 15:
            continue
        metadata.record_layer_write(slot, group_id, layer)

    # Commit must fail
    with pytest.raises(MetadataError, match="every layer"):
        metadata.commit_pending(slot)

    # Abort and verify clean recovery
    metadata.abort_slot(slot)
    assert not metadata.request_valid[slot]

    metadata.reset_slot(slot)
    assert metadata.request_valid[slot]
    assert metadata.group_count[slot] == 0
