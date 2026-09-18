"""Deferred CUDA Event profiling for the two diagnostic profile processes.

The recorder never synchronizes.  vLLM's terminal telemetry hook performs the
single request-finalization synchronization and only then drains these events.
Formal throughput processes leave ``DGKV_PROFILE_COMPONENTS`` unset, so the
context manager is a cheap no-op and creates neither CUDA Events nor NVTX
ranges.
"""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

PROFILE_COMPONENTS_ENV = "DGKV_PROFILE_COMPONENTS"
PROFILE_COMPONENT_NAMES = frozenset(
    {
        "kv_attention_total",
        "current_rope",
        "current_fa4",
        "packed_prefix_attention",
        "attention_merge",
        "int4_writer_kernel",
    }
)


@dataclass(frozen=True)
class _PendingComponent:
    step_index: int
    layer_index: int
    component: str
    start_event: Any
    end_event: Any


class _DeferredCudaRecorder:
    def __init__(self) -> None:
        self._active_request_id: str | None = None
        self._active_step_index: int | None = None
        self._pending: dict[str, list[_PendingComponent]] = defaultdict(list)

    def begin_step(self, request_id: str, step_index: int) -> None:
        if self._active_request_id is not None:
            raise RuntimeError("a DGKV profile step is already active")
        self._active_request_id = request_id
        self._active_step_index = step_index

    def end_step(self, request_id: str) -> None:
        if self._active_request_id != request_id:
            raise RuntimeError("DGKV profile step ended for the wrong request")
        self._active_request_id = None
        self._active_step_index = None

    @contextmanager
    def component(self, name: str, layer_index: int) -> Iterator[None]:
        if name not in PROFILE_COMPONENT_NAMES:
            raise ValueError(f"unsupported DGKV profile component: {name}")
        request_id = self._active_request_id
        step_index = self._active_step_index
        if request_id is None or step_index is None:
            # vLLM executes model warmups while constructing the engine. The
            # profile flag is already set at import time, but those forwards do
            # not belong to the measured request and have no telemetry step.
            yield
            return
        import torch

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        label = f"dgkv::{name}::layer_{layer_index}"
        torch.cuda.nvtx.range_push(label)
        start.record()
        try:
            yield
        finally:
            end.record()
            torch.cuda.nvtx.range_pop()
            self._pending[request_id].append(
                _PendingComponent(step_index, layer_index, name, start, end)
            )

    def finish_request(self, request_id: str) -> list[dict[str, int | str | float]]:
        if self._active_request_id == request_id:
            raise RuntimeError("cannot finish DGKV profiling with an active step")
        pending = self._pending.pop(request_id, [])
        return [
            {
                "step_index": record.step_index,
                "layer_index": record.layer_index,
                "component": record.component,
                "cuda_seconds": float(
                    record.start_event.elapsed_time(record.end_event) / 1000.0
                ),
            }
            for record in pending
        ]

    def discard_request(self, request_id: str) -> None:
        self._pending.pop(request_id, None)
        if self._active_request_id == request_id:
            self._active_request_id = None
            self._active_step_index = None


_RECORDER = _DeferredCudaRecorder()


def profile_components_enabled() -> bool:
    return os.environ.get(PROFILE_COMPONENTS_ENV) == "1"


def begin_profile_step(request_id: str, step_index: int) -> None:
    if profile_components_enabled():
        _RECORDER.begin_step(request_id, step_index)


def end_profile_step(request_id: str) -> None:
    if profile_components_enabled():
        _RECORDER.end_step(request_id)


@contextmanager
def profile_component(name: str, layer_index: int) -> Iterator[None]:
    if not profile_components_enabled():
        yield
        return
    with _RECORDER.component(name, layer_index):
        yield


def finish_profile_request(request_id: str) -> list[dict[str, int | str | float]]:
    if not profile_components_enabled():
        return []
    return _RECORDER.finish_request(request_id)


def discard_profile_request(request_id: str) -> None:
    _RECORDER.discard_request(request_id)
