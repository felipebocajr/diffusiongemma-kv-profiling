from __future__ import annotations

from pathlib import Path

import pytest

from dgkv.config import ConfigError, load_profile_config


def test_versioned_config_fixes_group_size_and_modes() -> None:
    config = load_profile_config(Path(__file__).parents[1] / "configs" / "profile.yaml")

    assert config.quant_group_size == 256
    assert config.cache_modes == ("standard_f16", "int4_canvas256")


def test_non_256_group_size_fails_instead_of_becoming_an_ablation(tmp_path) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text("quantization:\n  group_size: 128\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="group_size=256"):
        load_profile_config(path)


def test_versioned_prompt_seed_model_and_runtime_cannot_drift(tmp_path) -> None:
    source = (Path(__file__).parents[1] / "configs" / "profile.yaml").read_text(
        encoding="utf-8"
    )
    cases = (
        ("seed: 42", "seed: 41", "prompt and seed 42"),
        ("Q8_0.gguf", "Q4_K_M.gguf", "Q8_0 filename"),
        ("cuda_architecture: 80", "cuda_architecture: 90", "sm_80 target"),
    )
    for index, (old, new, message) in enumerate(cases):
        path = tmp_path / f"invalid_{index}.yaml"
        path.write_text(source.replace(old, new), encoding="utf-8")
        with pytest.raises(ConfigError, match=message):
            load_profile_config(path)
