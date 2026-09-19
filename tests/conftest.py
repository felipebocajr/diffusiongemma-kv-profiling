"""Shared pytest configuration.

``--strict-markers`` is enabled in ``pyproject.toml``, so every custom marker
must be registered here before it can be used.
"""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "patched_vllm: requires a patched vLLM checkout via DGKV_PATCHED_VLLM_ROOT",
    )
