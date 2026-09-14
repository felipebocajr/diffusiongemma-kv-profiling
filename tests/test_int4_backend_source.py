from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).parents[1]
BACKEND = ROOT / "src" / "dgkv" / "int4_runtime" / "vllm_backend.py"
KERNELS = ROOT / "src" / "dgkv" / "int4_runtime" / "triton_kernels.py"
WORKER = ROOT / "src" / "dgkv" / "int4_runtime" / "experiment_worker.py"
PYPROJECT = ROOT / "pyproject.toml"


def test_backend_is_registered_as_a_vllm_general_plugin() -> None:
    project = PYPROJECT.read_text(encoding="utf-8")

    assert '[project.entry-points."vllm.general_plugins"]' in project
    assert 'dgkv_int4 = "dgkv.int4_runtime.vllm_plugin:register"' in project


def test_direct_backend_has_no_sdpa_or_alternate_cache_reader() -> None:
    source = BACKEND.read_text(encoding="utf-8")

    assert 'return "CUSTOM"' in source
    assert 'return "DGKV_INT4_CANVAS256"' not in source
    assert "forward_includes_kv_cache_update: bool = True" in source
    assert "direct_prefix_attention(" in source
    assert "materialize_prefix_f16(" in source
    assert "current_output = torch.empty_like(query)" in source
    assert "prefix_lse,\n                current_output," in source
    assert "self.mode == CACHE_MODE_VALIDATE" in source
    assert "dynamic_causal=prefix_causal" in source
    assert "scaled_dot_product_attention" not in source



def test_worker_resolves_the_registered_custom_backend_path() -> None:
    source = WORKER.read_text(encoding="utf-8")

    assert 'if backend_name == "CUSTOM":' in source
    assert "backend_path = str(resolved_backend.get_path())" in source
    assert "sampler_source = _validate_sampler_source()" in source


def test_writer_uses_explicit_group_metadata_and_f16_rounded_divisor() -> None:
    source = KERNELS.read_text(encoding="utf-8")

    assert "pending_start_ptr" in source
    assert "token_to_group_ptr" in source
    assert "scale0_f16" in source
    assert "normalized0 = tl.where(" in source
    assert "scale0_f64[None, :] > 0" in source
    assert "quant0 & 15" in source
    assert "state == COMMITTED" in source
    assert "original_position_ptr" in source
    assert "group_count = (valid_tokens + GROUP_SIZE - 1) // GROUP_SIZE" in source
    assert "local_group < pending_count" in source


def test_direct_attention_uses_runtime_triton_loop() -> None:
    source = KERNELS.read_text(encoding="utf-8")

    assert "for start in tl.range(0, max_model_len, block_n):" in source
    assert "for start in range(0, max_model_len, block_n):" not in source


def test_triton_kernels_use_constexpr_module_constants() -> None:
    source = KERNELS.read_text(encoding="utf-8")

    assert "GROUP_SIZE = tl.constexpr(256)" in source
    assert "FREE = tl.constexpr(0)" in source
    assert "WRITING = tl.constexpr(1)" in source
    assert "COMMITTED = tl.constexpr(2)" in source
    assert "ALL_LAYER_BITS = tl.constexpr((1 << 30) - 1)" in source


def test_triton_writer_grid_is_3d_flattened() -> None:
    source = KERNELS.read_text(encoding="utf-8")

    assert "grid = (2 * key.shape[1], num_groups, triton.cdiv(head_dim // 2, 32))" in source
    assert "kind_and_head = tl.program_id(0)" in source
    assert "kind = kind_and_head // num_kv_heads" in source
    assert "kv_head = kind_and_head % num_kv_heads" in source
    assert "tl.program_id(3)" not in source


def test_triton_kernels_avoid_missing_tl_any() -> None:
    source = KERNELS.read_text(encoding="utf-8")

    assert "tl.any" not in source
    assert "tl.max((signed_k == -8).to(tl.int32), axis=1) > 0" in source
    assert "tl.max((signed_v == -8).to(tl.int32), axis=1) > 0" in source


def test_materialize_kernel_casts_to_f16_before_rope() -> None:
    source = KERNELS.read_text(encoding="utf-8")

    assert "k = (signed_k.to(tl.float32) * scale_k).to(tl.float16).to(tl.float32)" in source
    assert "v = (signed_v.to(tl.float32) * scale_v).to(tl.float16).to(tl.float32)" in source
    assert "paired = (signed_pair.to(tl.float32) * pair_scale).to(tl.float16).to(tl.float32)" in source

