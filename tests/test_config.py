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


@pytest.mark.parametrize(
    ("yaml_text", "message"),
    [
        ("profile:\n  seed: 7\n", "seed 42"),
        ("profile:\n  prompt: a different prompt\n", "fixed prompt"),
    ],
)
def test_seed_and_prompt_are_fixed_scientific_inputs(
    tmp_path, yaml_text: str, message: str
) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml_text, encoding="utf-8")

    with pytest.raises(ConfigError, match=message):
        load_profile_config(path)
