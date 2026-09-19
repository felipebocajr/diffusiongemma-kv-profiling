"""Behavioural audit of the DGKV v1 telemetry request lifecycle.

The rest of the patch coverage in this suite asserts on the text of the
``.patch`` files.  That cannot catch a lifecycle defect: patch 0005 added
``dgkv telemetry prefix reconstruction mismatch`` while the telemetry hooks
still admitted vLLM's synthetic ``_warmup_`` requests, and every text assertion
still passed.  The failure only appeared on the H100, at stage
``03-numerical-validation``.

This module drives the **real** patched code instead.  Importing
``diffusion_gemma`` outright would pull in all of vLLM and torch, which the
CPU runner does not have, so the definitions under audit are extracted from the
patched source and executed against list-backed stand-ins for the per-slot GPU
tensors.  The admission logic, the reconstruction arithmetic, and the strict
``RuntimeError`` invariants are the genuine article.

Point ``DGKV_PATCHED_VLLM_ROOT`` at a vLLM checkout with ``patches/vllm/0001``
through ``0005`` applied; the tests skip when it is unset.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.patched_vllm

_TARGET = Path("vllm/model_executor/models/diffusion_gemma.py")
_REQUIRED_CONSTANTS = (
    "DGKV_V1_TEST_TELEMETRY_SCHEMA",
    "_DGKV_V1_PREFILL",
    "_DGKV_V1_DENOISE",
    "_DGKV_V1_CAUSAL_APPEND",
    "_DGKV_INT4_COUNTER_NAMES",
)
_REQUIRED_HOOKS = (
    "add_request",
    "remove_request",
    "begin_dgkv_v1_step",
    "finish_dgkv_v1_step",
)
# Helpers the guard introduced.  They are extracted when present so the audit
# still runs — and still reports the defect — against an unguarded tree.
_OPTIONAL_CONSTANTS = ("_DGKV_V1_SYNTHETIC_REQUEST_PREFIX",)
_OPTIONAL_HOOKS = ("_dgkv_v1_step_request",)


def _patched_source() -> str:
    root = os.environ.get("DGKV_PATCHED_VLLM_ROOT", "").strip()
    if not root:
        pytest.skip("DGKV_PATCHED_VLLM_ROOT is unset; no patched vLLM to audit")
    path = Path(root) / _TARGET
    if not path.is_file():
        pytest.skip(f"patched vLLM source not found at {path}")
    text = path.read_text(encoding="utf-8")
    if "_DgkvV1Telemetry" not in text:
        pytest.skip(f"{path} carries no DGKV telemetry; patches are not applied")
    return text


def _lifecycle_namespace() -> dict[str, Any]:
    """Execute the telemetry class and the model-state hooks in isolation."""
    source = _patched_source()
    tree = ast.parse(source)
    wanted: dict[str, str] = {}
    hook_sources: list[str] = []
    found: list[str] = []

    constants = (*_REQUIRED_CONSTANTS, *_OPTIONAL_CONSTANTS)
    hooks = (*_REQUIRED_HOOKS, *_OPTIONAL_HOOKS)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in constants:
                    wanted[target.id] = ast.get_source_segment(source, node) or ""
        elif isinstance(node, ast.ClassDef) and node.name == "_DgkvV1Telemetry":
            wanted[node.name] = ast.get_source_segment(source, node) or ""
        elif isinstance(node, ast.ClassDef) and node.name == "DiffusionGemmaModelState":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in hooks:
                    segment = ast.get_source_segment(source, item)
                    assert segment is not None
                    # get_source_segment drops the indentation of the opening
                    # line only; the body keeps its original class-level depth.
                    hook_sources.append(f"    {segment}")
                    found.append(item.name)

    missing = [
        name
        for name in ("_DgkvV1Telemetry", *_REQUIRED_CONSTANTS)
        if name not in wanted
    ]
    assert not missing, f"patched source is missing {missing}"
    absent = [name for name in _REQUIRED_HOOKS if name not in found]
    assert not absent, f"patched source is missing hooks {absent}"

    torch_stub = ModuleType("torch")
    torch_stub.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        synchronize=lambda: None,
        Event=lambda **_: (_ for _ in ()).throw(
            AssertionError("CUDA events must not be created on the CPU audit")
        ),
    )
    namespace: dict[str, Any] = {
        "__name__": "dgkv_lifecycle_audit",
        "annotations": __import__("__future__").annotations,
        "torch": torch_stub,
        "Any": Any,
        "Path": Path,
    }
    body = "\n\n".join(
        [
            "from __future__ import annotations",
            "import json, os, time",
            "from pathlib import Path",
            "from typing import Any",
            "from dgkv.int4_runtime.profiling import (",
            "    begin_profile_step, end_profile_step, finish_profile_request,",
            ")",
            *[wanted[name] for name in constants if name in wanted],
            wanted["_DgkvV1Telemetry"],
            "class _ModelStateHooks:",
            *hook_sources,
        ]
    )
    exec(compile(body, "<patched diffusion_gemma>", "exec"), namespace)  # noqa: S102
    return namespace


# --- list-backed stand-ins for the per-slot GPU tensors ----------------------


class _Row:
    def __init__(self, values: list[int]) -> None:
        self._values = values

    def fill_(self, value: int) -> None:
        self._values[:] = [value] * len(self._values)

    def zero_(self) -> None:
        self.fill_(0)

    def cpu(self) -> _Row:
        return self

    def tolist(self) -> list[int]:
        return list(self._values)


class _Scalar:
    def __init__(self, value: int) -> None:
        self._value = value

    def item(self) -> int:
        return self._value


class _Vector:
    def __init__(self, size: int) -> None:
        self._values = [0] * size

    def __setitem__(self, index: int, value: int) -> None:
        self._values[index] = value

    def __getitem__(self, index: int) -> _Scalar:
        return _Scalar(self._values[index])

    def add(self, index: int, delta: int) -> None:
        self._values[index] += delta


class _Matrix:
    def __init__(self, rows: int, cols: int) -> None:
        self._rows = [[0] * cols for _ in range(rows)]

    def __getitem__(self, key: Any) -> _Row:
        if isinstance(key, tuple):
            row, span = key
            return _Row(self._rows[row][span])
        return _Row(self._rows[key])

    def set(self, row: int, col: int, value: int) -> None:
        self._rows[row][col] = value


class _DiffusionStates:
    def __init__(self, max_reqs: int) -> None:
        self.prompt_len = _Vector(max_reqs)
        self.added: list[int] = []
        self.removed: list[int] = []

    def add_request(self, slot: int) -> None:
        self.added.append(slot)

    def remove_request(self, slot: int) -> None:
        self.removed.append(slot)


class _Harness:
    """Drives the extracted hooks the way vLLM's model runner drives them."""

    def __init__(self, namespace: dict[str, Any], telemetry_path: Path, *, slots: int = 2):
        self._ns = namespace
        self._max_events = 64
        state = namespace["_ModelStateHooks"]()
        state._req_id_to_index = {}
        state._dgkv_int4_enabled = False
        state.diffusion_states = _DiffusionStates(slots)
        state._dgkv_v1_event_counts = _Vector(slots)
        state._dgkv_v1_phase_codes = _Matrix(slots, self._max_events)
        state._dgkv_v1_finalized_tokens_by_event = _Matrix(slots, self._max_events)
        state._dgkv_v1_denoising_forwards = _Vector(slots)
        state._dgkv_v1_causal_encoder_forwards = _Vector(slots)
        state._dgkv_v1_finalized_tokens = _Vector(slots)
        state._dgkv_v1_telemetry = namespace["_DgkvV1Telemetry"](telemetry_path, False)
        self.state = state
        self.telemetry = state._dgkv_v1_telemetry

    def add(self, req_id: str, prompt_tokens: int, slot: int = 0) -> None:
        self.state.add_request(
            slot, SimpleNamespace(req_id=req_id, prompt_token_ids=[0] * prompt_tokens)
        )

    def step(self, req_id: str, query_tokens: int) -> None:
        batch = SimpleNamespace(
            num_reqs=1, req_ids=[req_id], num_scheduled_tokens=[query_tokens]
        )
        self.state.begin_dgkv_v1_step(batch)
        self.state.finish_dgkv_v1_step(batch)

    def record(self, slot: int, phase: int, finalized_tokens: int = 0) -> None:
        """Stand in for ``record_dgkv_v1_phases`` on a single slot.

        The real hook is a batched ``index_add_`` over GPU tensors; only its
        per-slot effect matters for the reconstruction arithmetic under audit.
        """
        counts = self.state._dgkv_v1_event_counts
        index = counts[slot].item()
        self.state._dgkv_v1_phase_codes.set(slot, index, phase)
        self.state._dgkv_v1_finalized_tokens_by_event.set(slot, index, finalized_tokens)
        counts.add(slot, 1)
        if phase == self._ns["_DGKV_V1_DENOISE"]:
            self.state._dgkv_v1_denoising_forwards.add(slot, 1)
        elif phase == self._ns["_DGKV_V1_CAUSAL_APPEND"]:
            self.state._dgkv_v1_causal_encoder_forwards.add(slot, 1)
        self.state._dgkv_v1_finalized_tokens.add(slot, finalized_tokens)

    def remove(self, req_id: str) -> None:
        self.state.remove_request(req_id)

    def generate(self, req_id: str, prompt_tokens: int, canvases: int, slot: int = 0) -> None:
        """Run one full request: prefill, then ``canvases`` denoise/commit cycles."""
        self.add(req_id, prompt_tokens, slot)
        self.step(req_id, prompt_tokens)
        self.record(slot, self._ns["_DGKV_V1_PREFILL"])
        for _ in range(canvases):
            for _ in range(3):
                self.step(req_id, 256)
                self.record(slot, self._ns["_DGKV_V1_DENOISE"])
            self.step(req_id, 256)
            self.record(slot, self._ns["_DGKV_V1_CAUSAL_APPEND"], 256)
        self.remove(req_id)

    def assert_no_leaked_state(self) -> None:
        assert self.telemetry._active == {}, "a telemetry step outlived its request"
        assert self.telemetry._events == {}, "telemetry events were never drained"
        assert self.telemetry._request_wall_started == {}, "a request was never finalized"


@pytest.fixture
def harness(tmp_path: Path) -> Any:
    namespace = _lifecycle_namespace()

    def build(slots: int = 2) -> _Harness:
        return _Harness(namespace, tmp_path / "telemetry.jsonl", slots=slots)

    return build


def _records(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.is_file() else []


# --- scenarios ---------------------------------------------------------------


def test_warmup_request_is_never_measured(harness: Any, tmp_path: Path) -> None:
    """``warmup_kernels`` prefills, decodes and finishes a synthetic request.

    This is the exact sequence from ``vllm/v1/worker/gpu/warmup.py``.  Before
    the telemetry hooks were guarded it ended in
    ``RuntimeError: dgkv telemetry prefix reconstruction mismatch``, because
    the synthetic request never registers ``prompt_len``.
    """
    driver = harness()
    driver.add("_warmup_0_", prompt_tokens=8)
    driver.step("_warmup_0_", 8)
    driver.record(0, driver._ns["_DGKV_V1_PREFILL"])
    driver.step("_warmup_0_", 1)
    driver.record(0, driver._ns["_DGKV_V1_DENOISE"])
    driver.remove("_warmup_0_")

    assert _records(tmp_path / "telemetry.jsonl") == []
    driver.assert_no_leaked_state()


def test_profiler_dummy_run_steps_are_ignored(harness: Any, tmp_path: Path) -> None:
    """The memory profiler's ``_dummy_run`` never reaches ``add_request``.

    Its ids look like ``req_<n>_<uuid>``, so a prefix test alone would admit
    them and leak an events list that nothing ever drains.
    """
    driver = harness()
    driver.step("req_0_2f6c1e9a", 512)
    driver.step("req_0_2f6c1e9a", 512)

    assert _records(tmp_path / "telemetry.jsonl") == []
    driver.assert_no_leaked_state()


def test_real_request_is_measured_end_to_end(harness: Any, tmp_path: Path) -> None:
    driver = harness()
    driver.generate("cmpl-abc", prompt_tokens=4096, canvases=2)

    records = _records(tmp_path / "telemetry.jsonl")
    assert len(records) == 1
    driver.assert_no_leaked_state()


def test_real_request_survives_early_eos_in_the_first_canvas(harness: Any) -> None:
    """A single committed canvas must still reconstruct its prefix exactly."""
    driver = harness()
    driver.generate("cmpl-eos", prompt_tokens=4096, canvases=1)
    driver.assert_no_leaked_state()


def test_warmup_leaves_no_residue_in_the_slot_it_reused(harness: Any, tmp_path: Path) -> None:
    """A real request landing on a warmed-up slot must still reconstruct.

    ``prompt_len`` is slot state that outlives its request, and the per-slot
    event accumulators are shared, so a synthetic occupant must not bias the
    real request that reuses the slot.
    """
    driver = harness()
    driver.add("_warmup_0_", prompt_tokens=8)
    driver.step("_warmup_0_", 8)
    driver.record(0, driver._ns["_DGKV_V1_PREFILL"])
    driver.remove("_warmup_0_")

    driver.generate("cmpl-after-warmup", prompt_tokens=4096, canvases=1, slot=0)

    assert len(_records(tmp_path / "telemetry.jsonl")) == 1
    driver.assert_no_leaked_state()


def test_interleaved_warmup_and_real_requests_on_separate_slots(harness: Any, tmp_path: Path) -> None:
    driver = harness()
    driver.add("cmpl-real", prompt_tokens=4096, slot=0)
    driver.step("cmpl-real", 4096)
    driver.record(0, driver._ns["_DGKV_V1_PREFILL"])

    driver.add("_warmup_1_", prompt_tokens=8, slot=1)
    driver.step("_warmup_1_", 8)
    driver.remove("_warmup_1_")

    for _ in range(3):
        driver.step("cmpl-real", 256)
        driver.record(0, driver._ns["_DGKV_V1_DENOISE"])
    driver.step("cmpl-real", 256)
    driver.record(0, driver._ns["_DGKV_V1_CAUSAL_APPEND"], 256)
    driver.remove("cmpl-real")

    assert len(_records(tmp_path / "telemetry.jsonl")) == 1
    driver.assert_no_leaked_state()


def test_reconstruction_mismatch_is_still_enforced_for_real_requests(harness: Any) -> None:
    """The guard must not weaken the invariant it was added to protect.

    A real request whose prefill accounting disagrees with ``prompt_len`` — the
    shape a chunked prefill or a prefix-cache hit would produce — must still
    abort rather than emit a silently wrong measurement.
    """
    driver = harness()
    driver.add("cmpl-short", prompt_tokens=4096, slot=0)
    driver.step("cmpl-short", 1024)
    driver.record(0, driver._ns["_DGKV_V1_PREFILL"])

    with pytest.raises(RuntimeError, match="prefix reconstruction mismatch"):
        driver.remove("cmpl-short")
