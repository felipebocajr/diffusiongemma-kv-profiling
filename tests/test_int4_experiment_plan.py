from __future__ import annotations

from pathlib import Path

from dgkv.int4_runtime.experiment import DEFAULT_CONFIG, build_parser, build_process_plan
from dgkv.int4_runtime.layout import CACHE_MODE_BF16, CACHE_MODE_DIRECT

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "h100_fp8_int4.yaml"
GPU_VALIDATION = ROOT / "src" / "dgkv" / "int4_runtime" / "gpu_validation.py"
WORKER = ROOT / "src" / "dgkv" / "int4_runtime" / "experiment_worker.py"


def test_complete_plan_has_isolated_memory_throughput_profile_and_quality_processes() -> None:
    plan = build_process_plan(CONFIG)

    memory = [item for item in plan if item.stage == "memory"]
    throughput = [item for item in plan if item.stage == "throughput"]
    profiles = [item for item in plan if item.stage == "profile"]
    profile_reports = [item for item in plan if item.stage == "profile-report"]
    quality = [item for item in plan if item.stage == "quality"]

    assert len(memory) == 8
    assert {(item.capacity, item.mode) for item in memory} == {
        (capacity, mode)
        for capacity in (1024, 16384, 65536, 131072)
        for mode in (CACHE_MODE_BF16, CACHE_MODE_DIRECT)
    }
    assert [item.mode for item in throughput] == [
        CACHE_MODE_BF16,
        CACHE_MODE_DIRECT,
        CACHE_MODE_DIRECT,
        CACHE_MODE_BF16,
        CACHE_MODE_BF16,
        CACHE_MODE_DIRECT,
    ]
    assert len({item.process_id for item in throughput}) == 6
    assert {item.mode for item in profiles} == {CACHE_MODE_BF16, CACHE_MODE_DIRECT}
    assert all(item.profile_cuda for item in profiles)
    assert len(profile_reports) == 1
    assert profile_reports[0].depends_on == tuple(item.process_id for item in profiles)
    assert {item.mode for item in quality} == {CACHE_MODE_BF16, CACHE_MODE_DIRECT}
    assert len(quality) == 4
    assert {item.benchmark for item in quality} == {"gsm8k", "humaneval"}
    assert [item.process_id for item in quality] == [
        "25-quality-gsm8k-kv_bf16",
        "26-quality-gsm8k-int4_canvas256",
        "27-quality-humaneval-kv_bf16",
        "28-quality-humaneval-int4_canvas256",
    ]
    assert len(plan) == 30


def test_plan_never_contains_a_runpod_lifecycle_stage() -> None:
    stages = {item.stage for item in build_process_plan(CONFIG)}

    assert not stages.intersection({"create_pod", "start_pod", "stop_pod", "terminate_pod"})


def test_default_config_is_anchored_to_the_installed_project() -> None:
    args = build_parser().parse_args(["--all"])

    assert Path(args.config) == DEFAULT_CONFIG
    assert DEFAULT_CONFIG == CONFIG


def test_numerical_error_artifact_contains_reconstruction_and_attention_metrics() -> None:
    validation_source = GPU_VALIDATION.read_text(encoding="utf-8")
    worker_source = WORKER.read_text(encoding="utf-8")

    for field in (
        "key_reconstruction_max_abs_error",
        "value_reconstruction_max_abs_error",
        "materialized_key_max_abs_error",
        "materialized_value_max_abs_error",
        "max_attention_abs_error",
        "max_lse_abs_error",
    ):
        assert field in validation_source
        assert field in worker_source
    assert '"results" / "numerical_error.csv"' in worker_source


def test_h100_kernel_gate_covers_full_capacity_noncontiguous_eos_and_slot_reuse() -> None:
    validation_source = GPU_VALIDATION.read_text(encoding="utf-8")

    assert "5120" in validation_source
    assert "noncontiguous_physical_blocks_checked" in validation_source
    assert "eos_intra_canvas" in validation_source
    assert "sequential_slot_reuse" in validation_source
    assert "mechanism_cases" in validation_source


def test_generation_resume_preserves_numbered_telemetry_attempts() -> None:
    source = WORKER.read_text(encoding="utf-8")

    assert 'f"vllm_telemetry_attempt_{attempt:02d}.jsonl"' in source
    assert "refusing to append to existing telemetry" not in source


def test_orchestrator_recovers_a_finished_worker_after_state_write_interruption() -> None:
    source = (ROOT / "src" / "dgkv" / "int4_runtime" / "experiment.py").read_text(
        encoding="utf-8"
    )

    assert "if resume and process_result.is_file():" in source
    assert '"recovered_on_resume": True' in source


def test_image_commit_is_embedded_and_checked_before_a_run() -> None:
    orchestrator = (
        ROOT / "src" / "dgkv" / "int4_runtime" / "experiment.py"
    ).read_text(encoding="utf-8")
    dockerfile = (ROOT / "docker" / "h100-fp8-int4.Dockerfile").read_text(
        encoding="utf-8"
    )

    assert 'embedded_commit_path = PROJECT_ROOT / "SOURCE_COMMIT"' in orchestrator
    assert "DGKV_SOURCE_COMMIT does not match the commit embedded" in orchestrator
    assert "> /opt/dgkv/SOURCE_COMMIT" in dockerfile
