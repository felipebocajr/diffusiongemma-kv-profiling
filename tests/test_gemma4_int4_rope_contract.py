"""Behavioural audit of the patched Gemma4 attention RoPE contract.

The INT4 backend is handed *pre-RoPE* K: it rotates the current tokens itself
and rotates dequantized K on read, using each token's original position.  The
patched branch therefore has to rotate Q alone.  It once called
``self.rotary_emb(positions, q, k)`` and kept only the rotated Q, which is the
upstream idiom for KV-shared layers where K is discarded.  On CUDA
``ops.rotary_embedding`` updates its key argument **in place**, so K reached
the backend already rotated and was rotated a second time.  Every INT4
mechanism counter stayed clean — ``request_valid`` true, no fallback, no
rewrite — while the model emitted degenerate text (pod diagnostic D3 of
2026-09-19: three distinct tokens in 1,024).

Patch-text assertions cannot catch this class of defect: the call looked
correct in isolation.  This module executes the **real** patched
``Gemma4Attention.forward`` against a rotary stand-in that mutates its key the
way the CUDA kernel does, and checks what the attention layer actually
receives.

Point ``DGKV_PATCHED_VLLM_ROOT`` at a vLLM checkout with ``patches/vllm/0001``
through ``0005`` applied; the tests skip when it is unset.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dgkv.int4_runtime.layout import CACHE_MODE_DIRECT, CACHE_MODE_VALIDATE

pytestmark = pytest.mark.patched_vllm

_TARGET = Path("vllm/model_executor/models/gemma4.py")
_CACHE_DTYPE = "dgkv_int4_canvas256"


def _patched_source() -> str:
    root = os.environ.get("DGKV_PATCHED_VLLM_ROOT", "").strip()
    if not root:
        pytest.skip("DGKV_PATCHED_VLLM_ROOT is unset; no patched vLLM to audit")
    path = Path(root) / _TARGET
    if not path.is_file():
        pytest.skip(f"patched vLLM source not found at {path}")
    text = path.read_text(encoding="utf-8")
    if "_DGKV_INT4_CACHE_DTYPE" not in text:
        pytest.skip(f"{path} carries no DGKV branch; patches are not applied")
    return text


def _forward() -> Any:
    """Execute the patched ``Gemma4Attention.forward`` in isolation."""
    source = _patched_source()
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Gemma4Attention":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "forward":
                    namespace: dict[str, Any] = {
                        "_DGKV_INT4_CACHE_DTYPE": _CACHE_DTYPE,
                        "_DGKV_PROFILE_COMPONENTS": False,
                    }
                    exec(ast.unparse(item), namespace)  # noqa: S102
                    return namespace["forward"]
    pytest.skip("patched gemma4 has no Gemma4Attention.forward to audit")


class _Vector:
    """Minimal stand-in for one projection's tensor, with in-place rotation."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.rotated = 0

    def unflatten(self, *_args: object) -> _Vector:
        return self

    def flatten(self, *_args: object) -> _Vector:
        return self

    def split(self, *_args: object, **_kwargs: object) -> tuple[_Vector, ...]:
        return (_Vector("q"), _Vector("k"), _Vector("v"))

    def clone(self) -> _Vector:
        copy = _Vector(f"{self.name}-clone")
        copy.rotated = self.rotated
        return copy


class _InPlaceRotary:
    """Reproduce ``ops.rotary_embedding``: both arguments are updated in place."""

    def __init__(self) -> None:
        self.calls: list[str | None] = []

    def __call__(
        self, positions: object, query: _Vector, key: _Vector | None = None
    ) -> tuple[_Vector, _Vector | None]:
        del positions
        self.calls.append(None if key is None else key.name)
        query.rotated += 1
        if key is not None:
            key.rotated += 1
        return query, key


class _Attention:
    """Stand-in for the vLLM ``Attention`` module the backend receives as ``layer``."""

    def __init__(self, seen: dict[str, Any]) -> None:
        self.kv_cache_dtype = _CACHE_DTYPE
        self._seen = seen

    def __call__(self, query: _Vector, key: _Vector, value: _Vector) -> str:
        self._seen.update(q=query, k=key, v=value)
        return "attention-output"


def _run(mode: str) -> tuple[_InPlaceRotary, dict[str, Any], _Attention]:
    forward = _forward()
    rotary = _InPlaceRotary()
    seen: dict[str, Any] = {}
    attention = _Attention(seen)
    layer = SimpleNamespace(
        qkv_proj=lambda hidden: (_Vector("qkv"), None),
        q_size=1,
        kv_size=1,
        num_heads=16,
        num_kv_heads=8,
        head_dim=256,
        q_norm=lambda value: value,
        k_norm=lambda value: value,
        v_norm=lambda value: value,
        rotary_emb=rotary,
        is_kv_shared_layer=False,
        attn=attention,
        o_proj=lambda value: (value, None),
        dgkv_profile_layer_index=0,
        _dgkv_rope_reference=mode == CACHE_MODE_VALIDATE,
    )
    forward(layer, positions=object(), hidden_states=object())
    return rotary, seen, attention


@pytest.mark.parametrize("mode", [CACHE_MODE_DIRECT, CACHE_MODE_VALIDATE])
def test_int4_branch_hands_the_backend_pre_rope_key(mode: str) -> None:
    rotary, seen, _ = _run(mode)

    assert seen["q"].rotated == 1, "the query must be rotated exactly once"
    assert seen["k"].rotated == 0, "the backend must receive pre-RoPE K"
    assert rotary.calls[-1] is None, "the INT4 branch must rotate Q alone"


def test_validation_mode_publishes_vllms_own_rotation_of_a_key_clone() -> None:
    """The backend compares its current-token RoPE against vLLM's own kernel.

    The reference is taken from clones, so the in-place kernel cannot touch
    the query it rotates next or the pre-RoPE K it hands the backend.
    """
    rotary, _, attention = _run(CACHE_MODE_VALIDATE)

    assert rotary.calls == ["k-clone", None]
    assert attention.dgkv_rope_reference.rotated == 1


def test_direct_mode_pays_for_no_reference_rotation() -> None:
    rotary, _, attention = _run(CACHE_MODE_DIRECT)

    assert rotary.calls == [None]
    assert not hasattr(attention, "dgkv_rope_reference")
