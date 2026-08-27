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
    profiler = (PROJECT_ROOT / "native" / "dgkv-profiler.cpp").read_text(encoding="utf-8")
    memory = (PROJECT_ROOT / "native" / "dgkv-memory.cpp").read_text(encoding="utf-8")

    assert "pkv_valid" in core_patch
    assert "kv_cache_prepared" in core_patch
    assert "llama_diffusion_pkv_copy_head_f32" in core_patch
    assert "llama-dgkv-profiler" in runner_patch
    assert "llama-dgkv-memory" in runner_patch
    assert "causal_append" in profiler
    assert "LLAMA_DIFFUSION_PKV_KEY" in profiler
    assert "trim_canvas" in profiler
    assert "llama_model_size" in memory
    assert "ggml_nbytes" in memory


def test_native_profiler_hard_codes_the_experiment_boundary() -> None:
    profiler = (PROJECT_ROOT / "native" / "dgkv-profiler.cpp").read_text(encoding="utf-8")

    for required in (
        "k_canvas_length = 256",
        "k_canvas_count  = 4",
        "eb.t_min = 0.4f",
        "eb.t_max = 0.8f",
        "eb.entropy_bound = 0.1f",
        "eb.confidence_threshold = 0.005f",
        "eb.kv_cache_prepared = true",
        "eb.gpu_sampling = false",
        "eb.gpu_sample_reduce = false",
        "refusing to append it",
        '"remaining_canvases"',
    ):
        assert required in profiler
