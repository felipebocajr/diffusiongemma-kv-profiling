from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from dgkv.baseline import (
    BaselineError,
    fixed_token_ids,
    load_baseline_config,
    summarize_measurements,
    token_ids_sha256,
    validate_fp8_model_config,
)

CONFIG = Path(__file__).parents[1] / "configs" / "h100_fp8_baseline.yaml"


def test_baseline_config_pins_real_fp8_h100_vllm_fa4_contract() -> None:
    config = load_baseline_config(CONFIG)

    assert config.model_repository == "RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic"
    assert len(config.model_revision) == 40
    assert config.vllm_version == "0.24.0"
    assert config.model_runner == "v2"
    assert config.flash_attn_version == 4
    assert (config.input_tokens, config.output_tokens) == (4096, 1024)
    assert (config.warmup_runs, config.measurement_runs) == (1, 3)
    assert config.engine_kwargs()["attention_config"] == {
        "backend": "FLASH_ATTN",
        "flash_attn_version": 4,
    }


@pytest.mark.parametrize(
    ("section", "field", "replacement", "message"),
    [
        ("model", "revision", "main", "model.revision"),
        ("runtime", "flash_attn_version", 3, "flash_attn_version"),
        ("generation", "input_tokens", 2048, "input_tokens"),
        ("generation", "measurement_runs", 1, "measurement_runs"),
    ],
)
def test_baseline_config_rejects_protocol_drift(
    tmp_path, section: str, field: str, replacement: object, message: str
) -> None:
    payload = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    payload[section][field] = replacement
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(BaselineError, match=message):
        load_baseline_config(path)


def test_fixed_input_has_exact_length_and_stable_hash() -> None:
    config = load_baseline_config(CONFIG)

    class Tokenizer:
        bos_token_id = 2
        eos_token_id = 1
        pad_token_id = 0

        @staticmethod
        def encode(text: str, add_special_tokens: bool) -> list[int]:
            assert text and add_special_tokens is False
            return [10, 11, 1, 12]

    token_ids = fixed_token_ids(Tokenizer(), config)

    assert len(token_ids) == 4096
    assert token_ids[:7] == [2, 10, 11, 12, 10, 11, 12]
    assert 1 not in token_ids
    assert token_ids_sha256(token_ids) == token_ids_sha256(list(token_ids))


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


def test_fp8_model_metadata_requires_dynamic_activations() -> None:
    validate_fp8_model_config(_fp8_payload())
    invalid = deepcopy(_fp8_payload())
    invalid["quantization_config"]["config_groups"]["group_0"]["input_activations"][  # type: ignore[index]
        "dynamic"
    ] = False

    with pytest.raises(BaselineError, match="input_activations.dynamic"):
        validate_fp8_model_config(invalid)


def test_summary_uses_three_measurements_and_observed_tps() -> None:
    measurements = [
        {"observed_tps": 900.0, "generation_seconds": 1.13},
        {"observed_tps": 1000.0, "generation_seconds": 1.02},
        {"observed_tps": 1100.0, "generation_seconds": 0.93},
    ]

    summary = summarize_measurements(measurements)

    assert summary == {
        "observed_tps_median": 1000.0,
        "observed_tps_min": 900.0,
        "observed_tps_max": 1100.0,
        "generation_seconds_median": 1.02,
    }
    with pytest.raises(BaselineError, match="exactly three"):
        summarize_measurements(measurements[:1])


def test_platform_contract_accepts_only_one_h100_sm90(monkeypatch) -> None:
    from dgkv import baseline

    config = load_baseline_config(CONFIG)
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda index: "NVIDIA H100 80GB HBM3",
        get_device_capability=lambda index: (9, 0),
        get_device_properties=lambda index: SimpleNamespace(total_memory=80 * 1024**3),
    )

    result = baseline._validate_platform(SimpleNamespace(cuda=cuda), config)

    assert result["compute_capability"] == "9.0"
    assert result["memory_total_bytes"] == 80 * 1024**3


def test_resolved_attention_backend_uses_enum_name_and_records_path() -> None:
    from dgkv import baseline

    backend = SimpleNamespace(
        name="FLASH_ATTN",
        value="vllm.v1.attention.backends.flash_attn.FlashAttentionBackend",
    )

    assert baseline._resolved_attention_backend(backend) == (
        "FLASH_ATTN",
        "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend",
    )


def test_baseline_shell_script_never_manages_runpod_infrastructure() -> None:
    root = Path(__file__).parents[1]
    source = (root / "scripts" / "run_h100_fp8_baseline.sh").read_text(encoding="utf-8")

    assert "python3 -m dgkv.baseline" in source
    assert "runpodctl" not in source
    assert "create-pod" not in source
    assert "DGKV_IMAGE_REFERENCE" in source


def test_h100_container_enables_ssh_but_never_starts_inference() -> None:
    root = Path(__file__).parents[1]
    dockerfile = (root / "docker" / "h100-fp8-baseline.Dockerfile").read_text(
        encoding="utf-8"
    )
    entrypoint = (root / "docker" / "start-h100-fp8-baseline.sh").read_text(
        encoding="utf-8"
    )

    assert "openssh-server" in dockerfile
    assert "vllm/vllm-openai:v0.24.0@sha256:" in dockerfile
    assert "VLLM_USE_V2_MODEL_RUNNER=1" in dockerfile
    assert "python3 -c" in dockerfile
    assert "EXPOSE 22" in dockerfile
    assert 'CMD ["sleep", "infinity"]' in dockerfile
    assert "PUBLIC_KEY" in entrypoint
    assert "ssh-keygen -A" in entrypoint
    assert "/usr/sbin/sshd" in entrypoint
    assert 'exec "$@"' in entrypoint
    assert "python -m dgkv.baseline" not in entrypoint
    assert "run_h100_fp8_baseline.sh" not in entrypoint
