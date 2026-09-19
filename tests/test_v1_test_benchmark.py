from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from dgkv.v1_test_benchmark import (
    BENCHMARK_ID,
    BENCHMARK_NAME,
    V1TestBenchmarkError,
    _load_telemetry_record,
    _resolved_attention_backend,
    _validate_gpu_runtime_isolation,
    _validate_platform,
    build_model_stage_manifest,
    derive_metrics,
    load_prompt_lock,
    load_v1_test_config,
    run_v1_test_smoke,
    summarize_measurements,
    token_ids_sha256,
    validate_fp8_model_config,
    validate_offline_model_stage,
    validate_resolved_generation_config,
)

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "h100_fp8_v1_test.yaml"
PROMPT_LOCK = ROOT / "prompts" / "pg19_instruct_4096_redhat_fp8.json"


def test_v1_test_config_pins_the_report_aligned_h100_contract() -> None:
    config = load_v1_test_config(CONFIG)

    assert BENCHMARK_NAME == "v1-test benchmark"
    assert config.model_repository == "RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic"
    assert config.vllm_version == "0.24.0"
    assert config.vllm_revision == "ee0da84ab9e04ac7610e28580af62c365e898389"
    assert (config.input_tokens, config.max_output_tokens) == (4096, 1024)
    assert config.honor_eos is True
    assert config.kv_cache_dtype == "fp16"
    assert config.engine_kwargs()["kv_cache_dtype"] == "float16"
    assert (config.warmup_runs, config.measurement_runs) == (1, 3)
    assert config.engine_kwargs()["override_generation_config"] == {
        "max_new_tokens": None,
        "max_denoising_steps": 48,
        "t_min": 0.4,
        "t_max": 0.8,
        "confidence_threshold": 0.005,
        "stability_threshold": 1,
        "sampler_config": {
            "_cls_name": "EntropyBoundSamplerConfig",
            "entropy_bound": 0.1,
        },
    }
    assert "temperature" not in config.engine_kwargs()


@pytest.mark.parametrize(
    ("section", "field", "replacement", "message"),
    [
        ("runtime", "flash_attn_version", 3, "flash_attn_version"),
        ("generation", "honor_eos", False, "honor_eos"),
        ("generation", "t_min", 0.0, "t_min"),
        ("generation", "measurement_runs", 1, "measurement_runs"),
        ("prompt", "dataset_revision", "main", "dataset_revision"),
    ],
)
def test_v1_test_config_rejects_protocol_drift(
    tmp_path: Path, section: str, field: str, replacement: object, message: str
) -> None:
    payload = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    payload[section][field] = replacement
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(V1TestBenchmarkError, match=message):
        load_v1_test_config(path)


def test_prompt_lock_contains_a_pinned_4096_token_pg19_input() -> None:
    config = load_v1_test_config(CONFIG)
    prompt = load_prompt_lock(PROMPT_LOCK, config)

    assert prompt["source"] == {
        "dataset_repository": "emozilla/pg19",
        "dataset_revision": "c021754c8e01c5b1cc83a1f549c1f97fbbb756b8",
        "split": "test",
        "document_index": 0,
        "token_offset": 0,
    }
    assert len(prompt["token_ids"]) == 4096
    assert prompt["token_ids_sha256"] == token_ids_sha256(prompt["token_ids"])
    assert "text" not in prompt
    assert len(prompt["document"]["text_sha256"]) == 64
    assert len(prompt["tokenizer"]["tokenizer_json_sha256"]) == 64


def test_prompt_lock_rejects_bad_hash_or_length(tmp_path: Path) -> None:
    config = load_v1_test_config(CONFIG)
    payload = yaml.safe_load(PROMPT_LOCK.read_text(encoding="utf-8"))
    payload["token_ids"] = payload["token_ids"][:-1]
    path = tmp_path / "prompt.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(V1TestBenchmarkError, match="4096"):
        load_prompt_lock(path, config)

    payload = yaml.safe_load(PROMPT_LOCK.read_text(encoding="utf-8"))
    payload["token_ids_sha256"] = "0" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(V1TestBenchmarkError, match="token_ids_sha256"):
        load_prompt_lock(path, config)


def _telemetry(
    finalized_tokens: int = 512, causal_encoder_forwards: int = 2
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "finalized_tokens": finalized_tokens,
        "denoising_forwards": 20,
        "causal_encoder_forwards": causal_encoder_forwards,
        "prefill_wall_seconds": 0.05,
        "denoise_wall_seconds": 0.2,
        "causal_append_wall_seconds": 0.03,
    }


def test_derived_metrics_keep_observed_and_report_style_tps_separate() -> None:
    config = load_v1_test_config(CONFIG)
    metrics = derive_metrics(
        output_tokens=512,
        generation_seconds=0.4,
        telemetry=_telemetry(),
        config=config,
    )

    assert metrics["canvases"] == 2
    assert metrics["report_causal_append_forwards"] == 1
    assert metrics["report_forward_equivalents"] == 21
    assert metrics["actual_forward_equivalents"] == 22
    assert metrics["tpf"] == pytest.approx(512 / 21)
    assert metrics["t_fwd_denoise_seconds"] == pytest.approx(0.01)
    assert metrics["tps_observed"] == pytest.approx(1280.0)
    assert metrics["tps_report_style"] == pytest.approx((512 / 21) / 0.01)
    assert metrics["tps_decode_effective"] == pytest.approx(512 / 0.23)


def test_derived_metrics_accept_early_eos_but_reject_counter_drift() -> None:
    config = load_v1_test_config(CONFIG)
    metrics = derive_metrics(
        output_tokens=17,
        generation_seconds=0.4,
        telemetry=_telemetry(finalized_tokens=17, causal_encoder_forwards=1),
        config=config,
    )
    assert metrics["canvases"] == 1
    assert metrics["report_causal_append_forwards"] == 0

    bad = _telemetry(finalized_tokens=16)
    with pytest.raises(V1TestBenchmarkError, match="telemetry finalized"):
        derive_metrics(output_tokens=17, generation_seconds=0.4, telemetry=bad, config=config)
    bad = _telemetry()
    bad["denoising_forwards"] = 0
    with pytest.raises(V1TestBenchmarkError, match="forward counters"):
        derive_metrics(output_tokens=512, generation_seconds=0.4, telemetry=bad, config=config)


@pytest.mark.parametrize("schema_version", [1, 2])
def test_load_telemetry_record_matches_the_v2_request_id_suffix(
    tmp_path: Path, schema_version: int
) -> None:
    path = tmp_path / "telemetry.jsonl"
    record = {
        "schema_version": schema_version,
        "request_id": "0-94cf023f",
        "finalized_tokens": 3,
        "denoising_forwards": 35,
        "causal_encoder_forwards": 1,
        "prefill_wall_seconds": 0.06,
        "denoise_wall_seconds": 0.04,
        "causal_append_wall_seconds": 0.001,
    }
    # The patched vLLM writes strict JSONL: json.dumps(...) + a real newline.
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    loaded = _load_telemetry_record(path, "0", timeout_seconds=0.1)
    assert loaded["request_id"] == "0-94cf023f"
    assert loaded["finalized_tokens"] == 3


def test_load_telemetry_record_preserves_an_embedded_newline(tmp_path: Path) -> None:
    """A newline inside a string value must survive the round trip.

    The loader used to substitute every backslash-n in the whole file before
    splitting it.  json.dumps writes an embedded newline as that same two-character
    escape, so such a record was split across lines and became unparseable.  No
    telemetry field carries free text today, which is the only reason the
    substitution never corrupted a run.
    """
    path = tmp_path / "telemetry.jsonl"
    record = {
        "schema_version": 2,
        "request_id": "7",
        "finalized_tokens": 1,
        "note": "first line\nsecond line",
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    loaded = _load_telemetry_record(path, "7", timeout_seconds=0.1)

    assert loaded["note"] == "first line\nsecond line"


def test_summary_requires_three_measurements() -> None:
    metrics = [
        derive_metrics(output_tokens=512, generation_seconds=0.4, telemetry=_telemetry(), config=load_v1_test_config(CONFIG))
        for _ in range(3)
    ]
    summary = summarize_measurements(metrics)

    assert summary["tps_report_style_median"] == pytest.approx((512 / 21) / 0.01)
    with pytest.raises(V1TestBenchmarkError, match="exactly three"):
        summarize_measurements(metrics[:2])


def _fp8_payload() -> dict[str, object]:
    return {
        "architectures": ["DiffusionGemmaForBlockDiffusion"],
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "quantization_status": "compressed",
            "config_groups": {
                "group_0": {
                    "weights": {"num_bits": 8, "type": "float", "dynamic": False},
                    "input_activations": {
                        "num_bits": 8,
                        "type": "float",
                        "dynamic": True,
                    },
                }
            },
        },
    }


def test_fp8_metadata_and_resolved_sampler_are_strict() -> None:
    config = load_v1_test_config(CONFIG)
    validate_fp8_model_config(_fp8_payload())
    invalid = deepcopy(_fp8_payload())
    invalid["quantization_config"]["config_groups"]["group_0"]["input_activations"][  # type: ignore[index]
        "dynamic"
    ] = False
    with pytest.raises(V1TestBenchmarkError, match="input_activations.dynamic"):
        validate_fp8_model_config(invalid)

    generation = {
        "max_denoising_steps": 48,
        "t_min": 0.4,
        "t_max": 0.8,
        "confidence_threshold": 0.005,
        "stability_threshold": 1,
        "sampler_config": {"_cls_name": "EntropyBoundSamplerConfig", "entropy_bound": 0.1},
    }
    validate_resolved_generation_config(generation, config)
    generation["t_max"] = 0.7
    with pytest.raises(V1TestBenchmarkError, match="t_max"):
        validate_resolved_generation_config(generation, config)


def test_platform_and_attention_contracts_are_explicit() -> None:
    config = load_v1_test_config(CONFIG)
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda index: "NVIDIA H100 80GB HBM3",
        get_device_capability=lambda index: (9, 0),
        get_device_properties=lambda index: SimpleNamespace(total_memory=80 * 1024**3),
    )
    assert _validate_platform(SimpleNamespace(cuda=cuda), config)["compute_capability"] == "9.0"
    backend = SimpleNamespace(
        name="FLASH_ATTN",
        value="vllm.v1.attention.backends.flash_attn.FlashAttentionBackend",
    )
    assert _resolved_attention_backend(backend)[0] == "FLASH_ATTN"

    too_small = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda index: "NVIDIA H100 80GB HBM3",
            get_device_capability=lambda index: (9, 0),
            get_device_properties=lambda index: SimpleNamespace(total_memory=79 * 10**9),
        )
    )
    with pytest.raises(V1TestBenchmarkError, match="80 GB"):
        _validate_platform(too_small, config)

    idle_nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda index: object(),
        nvmlSystemGetDriverVersion=lambda: b"570.00",
        nvmlDeviceGetComputeRunningProcesses=lambda handle: [],
    )
    assert _validate_gpu_runtime_isolation(idle_nvml)["driver_version"] == "570.00"
    busy_nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda index: object(),
        nvmlSystemGetDriverVersion=lambda: "570.00",
        nvmlDeviceGetComputeRunningProcesses=lambda handle: [SimpleNamespace(pid=1)],
    )
    with pytest.raises(V1TestBenchmarkError, match="compute processes"):
        _validate_gpu_runtime_isolation(busy_nvml)


def test_offline_stage_accepts_standard_hf_snapshot_blob_links_and_checks_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_v1_test_config(CONFIG)
    root = tmp_path / "volume"
    hf_home = root / "hf"
    snapshot = (
        hf_home
        / "hub"
        / "models--RedHatAI--diffusiongemma-26B-A4B-it-FP8-dynamic"
        / "snapshots"
        / config.model_revision
    )
    snapshot.mkdir(parents=True)
    blobs = snapshot.parent.parent / "blobs"
    blobs.mkdir()
    weights = snapshot / "model.safetensors"
    blob = blobs / "pinned-fp8-weights"
    blob.write_bytes(b"pinned-fp8-weights")
    weights.symlink_to(Path("../..") / "blobs" / blob.name)
    (root / "artifacts").mkdir()
    manifest = build_model_stage_manifest(hf_home, config, snapshot)
    (hf_home / "dgkv-v1-test-model-manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    monkeypatch.setenv("DGKV_PERSISTENT_ROOT", str(root))
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr("dgkv.v1_test_benchmark.MIN_VOLUME_FREE_BYTES", 1)
    validated = validate_offline_model_stage(root / "artifacts" / "preflight", config)
    assert validated["model_bytes"] == len(b"pinned-fp8-weights")

    weights.write_bytes(b"mutate-fp8-weights")
    with pytest.raises(V1TestBenchmarkError, match="checksum mismatch"):
        validate_offline_model_stage(root / "artifacts" / "preflight", config)


def test_offline_stage_rejects_snapshot_links_outside_its_model_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_v1_test_config(CONFIG)
    root = tmp_path / "volume"
    hf_home = root / "hf"
    snapshot = (
        hf_home
        / "hub"
        / "models--RedHatAI--diffusiongemma-26B-A4B-it-FP8-dynamic"
        / "snapshots"
        / config.model_revision
    )
    snapshot.mkdir(parents=True)
    outside = root / "outside-model-cache.safetensors"
    outside.write_bytes(b"not-in-the-model-cache")
    (snapshot / "model.safetensors").symlink_to(outside)
    (root / "artifacts").mkdir()
    manifest = build_model_stage_manifest(hf_home, config, snapshot)
    (hf_home / "dgkv-v1-test-model-manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    monkeypatch.setenv("DGKV_PERSISTENT_ROOT", str(root))
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr("dgkv.v1_test_benchmark.MIN_VOLUME_FREE_BYTES", 1)

    with pytest.raises(V1TestBenchmarkError, match="escapes its snapshot"):
        validate_offline_model_stage(root / "artifacts" / "preflight", config)


def test_offline_stage_rejects_missing_cache_or_output_outside_volume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_v1_test_config(CONFIG)
    root = tmp_path / "volume"
    hf_home = root / "hf"
    hf_home.mkdir(parents=True)
    (root / "artifacts").mkdir()
    monkeypatch.setenv("DGKV_PERSISTENT_ROOT", str(root))
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr("dgkv.v1_test_benchmark.MIN_VOLUME_FREE_BYTES", 1)
    with pytest.raises(V1TestBenchmarkError, match="model-stage manifest"):
        validate_offline_model_stage(root / "artifacts" / "preflight", config)
    with pytest.raises(V1TestBenchmarkError, match="output_root"):
        validate_offline_model_stage(tmp_path / "ephemeral", config)


def test_smoke_rejects_a_completion_without_a_finish_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Sampling:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    config = load_v1_test_config(CONFIG)
    initialized = {
        "config": config,
        "llm": object(),
        "sampling_params_type": Sampling,
        "prompt_ids": [1],
    }
    monkeypatch.setenv("DGKV_IMAGE_REFERENCE", "ghcr.io/felipebocajr/diffusiongemma-kv-profiling@sha256:" + "a" * 64)
    monkeypatch.setenv("DGKV_SOURCE_COMMIT", "b" * 40)
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setattr("dgkv.v1_test_benchmark._initialize_engine", lambda *args: initialized)
    monkeypatch.setattr(
        "dgkv.v1_test_benchmark._one_generation",
        lambda *args: {"finish_reason": ""},
    )
    with pytest.raises(V1TestBenchmarkError, match="finish reason"):
        run_v1_test_smoke(CONFIG, tmp_path / "smoke")


def test_v1_test_standalone_pipeline_files_are_retired() -> None:
    retired_paths = (
        ROOT / "scripts" / "run_h100_fp8_v1_test.sh",
        ROOT / "scripts" / "check_h100_fp8_v1_release.sh",
        ROOT / "docker" / "h100-fp8-v1-test.Dockerfile",
        ROOT / "docker" / "start-h100-fp8-v1-test.sh",
        ROOT / "prompts" / "pg19_test_4096_redhat_fp8.json",
        ROOT / ".github" / "workflows" / "publish-h100-v1-test-image.yml",
    )
    assert not any(path.exists() for path in retired_paths)

    patch = (ROOT / "patches" / "vllm" / "0001-dgkv-v1-test-telemetry.patch").read_text(
        encoding="utf-8"
    )
    assert "DGKV_V1_TEST_TELEMETRY_SCHEMA = 1" in patch
    profile_patch = (
        ROOT / "patches" / "vllm" / "0005-dgkv-profile-breakdown.patch"
    ).read_text(encoding="utf-8")
    assert "DGKV_V1_TEST_TELEMETRY_SCHEMA = 2" in profile_patch
    assert "logits.cpu(" not in patch
    assert "torch.cuda.synchronize()" in patch

    stage = (ROOT / "src" / "dgkv" / "v1_test_model_stage.py").read_text(encoding="utf-8")
    assert "snapshot_download" in stage
    assert "create-pod" not in stage


def test_legacy_h100_phase_zero_files_are_absent() -> None:
    legacy_paths = (
        ROOT / "configs" / ("h100_fp8_" + "baseline.yaml"),
        ROOT / "src" / "dgkv" / ("base" + "line.py"),
        ROOT / "scripts" / ("run_h100_fp8_" + "baseline.sh"),
        ROOT / "docker" / ("h100-fp8-" + "baseline.Dockerfile"),
        ROOT / ".github" / "workflows" / ("publish-h100-" + "baseline-image.yml"),
        ROOT / "artifacts" / ("h100-fp8-" + "baseline-20260911"),
    )
    assert not any(path.exists() for path in legacy_paths)
    assert BENCHMARK_ID == "v1_test_benchmark"
