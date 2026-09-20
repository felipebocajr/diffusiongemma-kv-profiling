from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from dgkv.int4_runtime.config import INT4ConfigError, load_h100_int4_config
from dgkv.int4_runtime.layout import (
    CACHE_MODE_BF16,
    CACHE_MODE_DIRECT,
    CACHE_MODE_VALIDATE,
)

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "h100_fp8_int4.yaml"


def test_h100_int4_config_loads_all_three_execution_modes() -> None:
    config = load_h100_int4_config(CONFIG_PATH)

    assert config.formal_comparison_modes == (CACHE_MODE_BF16, CACHE_MODE_DIRECT)
    assert config.validation_mode == CACHE_MODE_VALIDATE
    assert config.max_groups == 20
    assert config.torch_version == "2.11.0+cu130"
    assert config.torch_cuda_version == "13.0"
    assert config.min_output_tokens == 512
    assert config.gsm8k_revision == "a8402b897b382048aed4a75738da3c83e908a7f9"


def test_engine_kwargs_keep_model_fp8_separate_from_kv_cache_format() -> None:
    config = load_h100_int4_config(CONFIG_PATH)
    baseline = config.engine_kwargs(CACHE_MODE_BF16)
    direct = config.engine_kwargs(CACHE_MODE_DIRECT)
    validation = config.engine_kwargs(CACHE_MODE_VALIDATE)

    assert baseline["model"] == direct["model"] == validation["model"]
    # The model runs at its native bfloat16 precision in every mode; only the
    # persistent KV-cache format differs between the two formal modes.
    assert baseline["dtype"] == direct["dtype"] == validation["dtype"] == "bfloat16"
    assert baseline["kv_cache_dtype"] == "bfloat16"
    assert direct["kv_cache_dtype"] == validation["kv_cache_dtype"] == (
        "dgkv_int4_canvas256"
    )
    assert direct["attention_config"] == validation["attention_config"] == {
        "backend": "CUSTOM",
        "flash_attn_version": 4,
    }
    assert direct["enable_prefix_caching"] is False
    assert direct["enable_chunked_prefill"] is False
    assert baseline.get("enforce_eager") is True
    assert direct.get("enforce_eager") is True
    assert validation.get("enforce_eager") is True


def test_config_rejects_cuda_graph_or_eager_policy_drift(tmp_path: Path) -> None:
    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    data["runtime"]["enforce_eager"] = False
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(INT4ConfigError, match="enforce_eager"):
        load_h100_int4_config(path)


def test_config_rejects_group_size_drift(tmp_path: Path) -> None:
    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    data["cache"]["group_size"] = 128
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(INT4ConfigError, match="group_size"):
        load_h100_int4_config(path)


@pytest.mark.parametrize("minimum", [0, 511, 513, 1025])
def test_config_rejects_minimum_output_drift(tmp_path: Path, minimum: int) -> None:
    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    data["generation"]["min_output_tokens"] = minimum
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(INT4ConfigError, match="min_output_tokens"):
        load_h100_int4_config(path)
