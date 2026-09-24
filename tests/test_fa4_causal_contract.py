"""The patched vLLM passes DiffusionGemma's causal flag where FA4 reads it.

Patch text cannot show what the backend computes.  This executes the
window-and-flag block of the patched ``FlashAttentionImpl.forward`` for both
DiffusionGemma layer kinds, and requires it to choose exactly what
``INT4_CANVAS256`` chooses, so both caches mask alike.  It then checks, in
their own functions, that the model state keeps the flag as an int32 buffer
updated in place and that adaptive stopping compares consecutive argmaxes.

Point ``DGKV_PATCHED_VLLM_ROOT`` at a vLLM checkout with ``patches/vllm/0001``
through ``0006`` applied; the tests skip when it is unset.
"""

from __future__ import annotations

import ast
import os
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dgkv.int4_runtime.layout import SLIDING_WINDOW, current_attention_mask

pytestmark = pytest.mark.patched_vllm

_FLASH = Path("vllm/v1/attention/backends/flash_attn.py")
_MODEL = Path("vllm/model_executor/models/diffusion_gemma.py")


def _patched(relative: Path) -> str:
    root = os.environ.get("DGKV_PATCHED_VLLM_ROOT", "").strip()
    if not root:
        pytest.skip("DGKV_PATCHED_VLLM_ROOT is unset; no patched vLLM to audit")
    path = Path(root) / relative
    if not path.is_file():
        pytest.skip(f"patched vLLM source not found at {path}")
    return path.read_text(encoding="utf-8")


def _method(source: str, class_name: str, method: str) -> str:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method:
                    return ast.get_source_segment(source, item) or ""
    raise AssertionError(f"{class_name}.{method} not found")


def _whole_lines(text: str, first: str, stop: str) -> str:
    """The lines from the one holding ``first`` up to the one holding ``stop``."""
    start = text.rindex("\n", 0, text.index(first)) + 1
    end = text.rindex("\n", 0, text.index(stop, start)) + 1
    return textwrap.dedent(text[start:end])


class _FlagTensor:
    """Stands in for the model's per-request GPU flag."""


def _run_flag_block(sliding_window: tuple[int, int], causal: Any) -> dict[str, Any]:
    forward = _method(_patched(_FLASH), "FlashAttentionImpl", "forward")
    block = _whole_lines(forward, "sliding_window_size = (", "flash_attn_varlen_func(")
    namespace: dict[str, Any] = {
        "self": SimpleNamespace(sliding_window=sliding_window, vllm_flash_attn_version=4),
        "attn_metadata": SimpleNamespace(causal=causal, mm_prefix_range_tensor=None),
        "torch": SimpleNamespace(Tensor=_FlagTensor),
    }
    exec(compile(block, str(_FLASH), "exec"), namespace)  # noqa: S102 - the patched source under audit
    return namespace


@pytest.mark.parametrize(
    ("layer_window", "sliding_window"),
    # vLLM stores a decoder's window as (window - 1, 0), and none as (-1, -1).
    [((SLIDING_WINDOW - 1, 0), SLIDING_WINDOW), ((-1, -1), None)],
)
def test_the_backend_passes_the_flag_in_the_mode_int4_uses(layer_window, sliding_window) -> None:
    flag = _FlagTensor()
    namespace = _run_flag_block(layer_window, flag)
    assert namespace["dynamic_causal"] is flag
    assert (namespace["causal"], list(namespace["sliding_window_size"])) == current_attention_mask(sliding_window)


def test_the_global_layers_use_the_causal_mode_the_unpatched_backend_skipped() -> None:
    namespace = _run_flag_block((-1, -1), _FlagTensor())
    # The unpatched block set ``causal = False``: a mode whose mask never reads the flag.
    assert namespace["causal"] is True


def test_a_request_without_a_per_request_flag_keeps_its_mask() -> None:
    namespace = _run_flag_block((SLIDING_WINDOW - 1, 0), True)
    assert namespace["causal"] is True and namespace["dynamic_causal"] is None
    assert list(namespace["sliding_window_size"]) == [SLIDING_WINDOW - 1, 0]


class _Tensor:
    def __init__(self, dtype: str) -> None:
        self.dtype = dtype


def _builder_dtype_check() -> str:
    """The statement of the patched builder that refuses a flag it would copy."""
    build = _method(_patched(_FLASH), "FlashAttentionMetadataBuilder", "build")
    for node in ast.walk(ast.parse(textwrap.dedent(build))):
        if isinstance(node, ast.If) and "causal.dtype != torch.int32" in ast.unparse(node.test):
            return ast.unparse(node)
    raise AssertionError("the builder has no causal dtype check")


@pytest.mark.parametrize(
    ("causal", "refused"),
    [
        # DiffusionGemma's buffer, on every path: requests, warmup, graph capture.
        (_Tensor("int32"), False),
        # The unpatched bool buffer: casting it detached the captured graph.
        (_Tensor("bool"), True),
        # Every other model state passes a Python bool, never a tensor.
        (True, False),
    ],
)
def test_the_metadata_builder_refuses_only_a_flag_it_would_have_to_copy(causal: Any, refused: bool) -> None:
    check = _builder_dtype_check()
    assert "causal.to(torch.int32)" not in check
    namespace = {"causal": causal, "torch": SimpleNamespace(Tensor=_Tensor, int32="int32")}
    if refused:
        with pytest.raises(ValueError, match="must be int32"):
            exec(compile(check, str(_FLASH), "exec"), namespace)  # noqa: S102 - the patched source under audit
    else:
        exec(compile(check, str(_FLASH), "exec"), namespace)  # noqa: S102 - the patched source under audit


def test_every_diffusion_gemma_metadata_build_passes_the_int32_buffer() -> None:
    prepare = _method(_patched(_MODEL), "DiffusionGemmaModelState", "prepare_attn")
    # Real requests, warmup requests, and graph capture all build here.
    assert "causal: bool | torch.Tensor = self._causal_buf[:num_reqs]" in prepare
    assert prepare.count("causal=causal") == 1


def test_the_model_keeps_the_flag_as_an_int32_buffer_updated_in_place() -> None:
    source = _patched(_MODEL)
    constructor = _method(source, "DiffusionGemmaModelState", "__init__")
    allocation = _whole_lines(constructor, "self._causal_buf = torch.zeros(", "# Persistent inputs_embeds buffer")
    assert "dtype=torch.int32" in allocation and "torch.bool" not in allocation
    prepare = _method(source, "DiffusionGemmaModelState", "prepare_attn")
    assert "self._causal_buf[:actual_num_reqs].copy_(" in prepare
    assert "self._causal_buf[:actual_num_reqs] =" not in prepare
    assert "self._causal_buf[actual_num_reqs:num_reqs] = 0" in prepare


def test_adaptive_stopping_compares_the_argmax_with_the_previous_step() -> None:
    constructor = _method(_patched(_MODEL), "DiffusionGemmaModelState", "__init__")
    # Algorithm 1, line 18: n > 1 and the argmax equal to the previous step's.
    # vLLM's history holds the current step, so a window of 1 compares nothing.
    assert 'stability_threshold=self.gen_config["stability_threshold"] + 1' in constructor
