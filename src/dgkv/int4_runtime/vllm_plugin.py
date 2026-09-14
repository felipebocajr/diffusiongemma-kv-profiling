"""Register the project-specific vLLM attention backend.

vLLM loads this function through the ``vllm.general_plugins`` entry-point
group.  Importing the regular :mod:`dgkv` package does not import vLLM or
PyTorch, so CPU-only analysis remains available.
"""

from __future__ import annotations


def register() -> None:
    """Bind vLLM's ``CUSTOM`` selector to the DGKV backend."""
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )

    register_backend(
        AttentionBackendEnum.CUSTOM,
        "dgkv.int4_runtime.vllm_backend.DGKVInt4Backend",
    )
