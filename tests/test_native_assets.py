from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[1]


def test_native_core_and_runner_assets_are_versioned() -> None:
    core_patch = (PROJECT_ROOT / "patches" / "0001-dgkv-persistent-cache-core.patch").read_text(
        encoding="utf-8"
    )
    runner_patch = (PROJECT_ROOT / "patches" / "0002-dgkv-native-runners.patch").read_text(
        encoding="utf-8"
    )
    int4_patch = (PROJECT_ROOT / "patches" / "0003-dgkv-int4-canvas256.patch").read_text(
        encoding="utf-8"
    )
    profiler = (PROJECT_ROOT / "native" / "dgkv-profiler.cpp").read_text(encoding="utf-8")
    memory = (PROJECT_ROOT / "native" / "dgkv-memory.cpp").read_text(encoding="utf-8")

    assert "pkv_valid" in core_patch
    assert "kv_cache_prepared" in core_patch
    assert "llama_diffusion_pkv_copy_head_f32" in core_patch
    assert "llama-dgkv-profiler" in runner_patch
    assert "llama-dgkv-memory" in runner_patch
    assert "PKV_INT4_CANVAS256" in int4_patch
    assert "GGML_TYPE_I8" in int4_patch
    assert "k_pre_rope" in int4_patch
    assert "pkv_group_meta" in int4_patch
    assert "pkv_token_group" in int4_patch
    assert "pkv_token_pos" in int4_patch
    assert "pkv_unpack_lut" in int4_patch
    assert "ggml_get_rows(ctx0, scale_rows, inp_pkv_group)" in int4_patch
    assert "ggml_cast(ctx0, packed_prefix, GGML_TYPE_F32)" in int4_patch
    assert "pkv_host_k" not in int4_patch
    assert "pkv_host_v" not in int4_patch
    assert "GGML_TYPE_I8 && src1_type == GGML_TYPE_F32" in int4_patch
    assert "DGKV_INT4_GROUP_SIZE = 256" in int4_patch
    assert "causal_append" in profiler
    assert "LLAMA_DIFFUSION_PKV_KEY" in profiler
    assert "trim_canvas" in profiler
    assert "llama_model_size" in memory
    assert "ggml_nbytes" in memory
    assert "payload_int4_bytes" in memory
    assert "group_size\\\": 256" in memory


def test_native_profiler_hard_codes_the_experiment_boundary() -> None:
    profiler = (PROJECT_ROOT / "native" / "dgkv-profiler.cpp").read_text(encoding="utf-8")

    for required in (
        "k_canvas_length = 256",
        "k_canvas_count  = 4",
        "args.seed == 42",
        "args.n_gpu_layers == 99",
        "eb.t_min = 0.4f",
        "eb.t_max = 0.8f",
        "eb.entropy_bound = 0.1f",
        "eb.confidence_threshold = 0.005f",
        "eb.kv_cache_prepared = true",
        "eb.gpu_sampling = false",
        "eb.gpu_sample_reduce = false",
        "refusing to append it",
        '"remaining_canvases"',
        "LLAMA_DIFFUSION_PKV_INT4_CANVAS256",
        "llama_diffusion_pkv_copy_head_reference_f32",
        "llama_diffusion_pkv_set_correctness_capture",
        "refinement_and_commits",
    ):
        assert required in profiler


def test_native_build_validates_and_applies_incremental_patches_in_one_loop() -> None:
    build_script = (PROJECT_ROOT / "scripts" / "build_native.sh").read_text(encoding="utf-8")

    assert build_script.count('for patch in "${PATCHES[@]}"; do') == 1
    check_index = build_script.index('git -C "${LLAMA_ROOT}" apply --check "${patch}"')
    apply_index = build_script.index('git -C "${LLAMA_ROOT}" apply "${patch}"')
    assert check_index < apply_index
