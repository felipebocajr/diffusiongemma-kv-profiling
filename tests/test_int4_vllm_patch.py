from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).parents[1]
PATCH = ROOT / "patches" / "vllm" / "0002-dgkv-int4-cache-contract.patch"
EOS_PATCH = ROOT / "patches" / "vllm" / "0003-dgkv-int4-eos-and-scheduler-metadata.patch"
MIN_OUTPUT_PATCH = ROOT / "patches" / "vllm" / "0004-dgkv-min-output-contract.patch"
PROFILE_PATCH = ROOT / "patches" / "vllm" / "0005-dgkv-profile-breakdown.patch"


def test_int4_vllm_patch_declares_storage_and_metadata_contract() -> None:
    patch = PATCH.read_text(encoding="utf-8")

    assert "ee0da84ab9e04ac7610e28580af62c365e898389" in patch
    assert '"dgkv_int4_canvas256"' in patch
    assert "DGKV_INT4_CANVAS256" in patch
    assert "self.head_size // 2" in patch
    assert '"dgkv_scale_bank"' in patch
    assert "dgkv_token_to_group" in patch
    assert "dgkv_original_position" in patch
    assert "dgkv_layer_write_mask" in patch
    assert "q = self.rotary_emb(positions, q, None)[0]" in patch
    assert "class FullAttentionSpec(AttentionSpec):" in patch
    assert "class SlidingWindowSpec(AttentionSpec):" in patch
    assert "((self.head_size // 2) + (self.head_size_v // 2))" in patch
    assert "dgkv_committed_tokens" in patch



def test_int4_branch_rotates_query_alone_before_the_backend() -> None:
    """On CUDA ``ops.rotary_embedding`` rotates its key argument in place.

    The INT4 branch once passed ``k`` and kept only the rotated Q; the backend
    then received post-RoPE K and rotated it again in the current-token FA and
    in the packed reader.  Every INT4 mechanism counter stayed clean while the
    model produced degenerate text (diagnostic D3, 2026-09-19).
    """
    patch = PATCH.read_text(encoding="utf-8")
    added = [line[1:] for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")]
    int4_branch = "\n".join(added)

    assert "q = self.rotary_emb(positions, q, k)[0]" not in int4_branch
    assert "q = self.rotary_emb(positions, q, None)[0]" in int4_branch
    # The validation mode alone takes vLLM's own rotation of a K clone as the
    # reference the backend compares its current-token RoPE against.
    assert "positions, q.clone(), k.clone()" in int4_branch
    assert '_DGKV_INT4_VALIDATE_MODE = "INT4_DEQUANT_BF16_VALIDATE"' in int4_branch


def test_int4_vllm_patch_does_not_claim_missing_attention_implementation() -> None:
    patch = PATCH.read_text(encoding="utf-8")

    assert "reader/writer and GPU parity gate remain required" in patch
    assert "class DGKVInt4Backend" not in patch


def test_eos_patch_limits_causal_write_before_attention_metadata_is_built() -> None:
    patch = EOS_PATCH.read_text(encoding="utf-8")
    added_lines = "\n".join(
        line[1:] for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")
    )

    assert "input_batch.num_draft_tokens > 0" in patch
    assert "inside_query" in patch
    assert "(canvas == 1) | (canvas == 106) | (canvas == 50)" in patch
    assert "dgkv_pending_valid_tokens" in patch
    assert "seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound" in patch
    assert "GPU-resident" in added_lines
    assert "scheduler or sampler CPU mirror" in added_lines
    assert "_dgkv_committed_tokens_cpu" not in added_lines
    assert ".cpu().numpy()" not in added_lines
    assert "committed_group_rewrites" in added_lines
    assert "invalid_nibble_codes" in added_lines


def test_minimum_output_patch_masks_all_stop_ids_before_sampling_and_commit() -> None:
    patch = MIN_OUTPUT_PATCH.read_text(encoding="utf-8")

    assert "self.logit_bias_state = sampler.logit_bias_state" in patch
    assert "self.logit_bias_state.add_request(req_idx, prompt_len, sampling_params)" in patch
    assert "self.logit_bias_state.apply_staged_writes()" in patch
    assert "self.logit_bias_state.apply_logit_bias(" in patch
    assert "frozenset({1, 106, 50})" in patch
    assert "states.min_output_tokens" in patch
    assert "eos_eligible" in patch
    assert "generated_before[:, None] + canvas_offsets[None, :] + 1" in patch


def test_profile_patch_uses_one_terminal_sync_and_schema_two() -> None:
    patch = PROFILE_PATCH.read_text(encoding="utf-8")
    added = "\n".join(
        line[1:] for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")
    )

    assert "DGKV_V1_TEST_TELEMETRY_SCHEMA = 2" in patch
    assert added.count("torch.cuda.synchronize()") == 0
    assert "component_profile" in patch
    assert '"steps": steps' in patch
    assert '"kv_attention_total"' in patch
