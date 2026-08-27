"""Strict contracts separating causal persistent cache data from denoiser state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .constants import CANVAS_LENGTH


@dataclass(frozen=True)
class LayerSpec:
    index: int
    number: int
    attention_type: str
    channels: int

    @property
    def graph_label(self) -> str:
        return (
            f"DiffusionGemma - Layer {self.number} "
            f"(idx {self.index}, {self.attention_type} Attention)"
        )


LAYER_SPECS = (
    LayerSpec(index=14, number=15, attention_type="Sliding", channels=256),
    LayerSpec(index=29, number=30, attention_type="Full", channels=512),
)
LAYER_BY_INDEX = {layer.index: layer for layer in LAYER_SPECS}

SEGMENT_NAMES = (
    "prompt",
    "canvas_1",
    "canvas_2",
    "canvas_3",
    "remaining_canvases",
)

_ALLOWED_EVENTS = {"causal_prefill_commit", "causal_canvas_commit"}


class ContractError(ValueError):
    """Raised when a raw capture does not prove the requested measurement boundary."""


@dataclass(frozen=True)
class SegmentMetadata:
    segment: str
    segment_order: int
    canvas_ids: tuple[int, ...]
    event: str
    phase: str
    start_token: int
    end_token_exclusive: int
    batch_index: int
    kv_head_index: int
    cache_storage_dtype: str
    cache_valid_after: int
    token_position_ids: tuple[int, ...]

    @property
    def token_count(self) -> int:
        return self.end_token_exclusive - self.start_token

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> SegmentMetadata:
        required = {
            "segment",
            "segment_order",
            "canvas_ids",
            "event",
            "phase",
            "start_token",
            "end_token_exclusive",
            "batch_index",
            "kv_head_index",
            "cache_storage_dtype",
            "cache_valid_after",
            "token_position_ids",
        }
        missing = sorted(required - set(data))
        if missing:
            raise ContractError(f"raw metadata is missing required keys: {', '.join(missing)}")
        return cls(
            segment=str(data["segment"]),
            segment_order=int(data["segment_order"]),
            canvas_ids=tuple(int(value) for value in data["canvas_ids"]),
            event=str(data["event"]),
            phase=str(data["phase"]),
            start_token=int(data["start_token"]),
            end_token_exclusive=int(data["end_token_exclusive"]),
            batch_index=int(data["batch_index"]),
            kv_head_index=int(data["kv_head_index"]),
            cache_storage_dtype=str(data["cache_storage_dtype"]),
            cache_valid_after=int(data["cache_valid_after"]),
            token_position_ids=tuple(int(value) for value in data["token_position_ids"]),
        )

    def validate(self) -> None:
        if self.segment not in SEGMENT_NAMES:
            raise ContractError(f"unknown segment: {self.segment}")
        if self.segment_order != SEGMENT_NAMES.index(self.segment):
            raise ContractError(
                f"unexpected segment order for {self.segment}: {self.segment_order}"
            )
        if self.event not in _ALLOWED_EVENTS:
            raise ContractError(
                f"capture event is not a causal persistent-cache commit: {self.event}"
            )
        expected_event = (
            "causal_prefill_commit" if self.segment == "prompt" else "causal_canvas_commit"
        )
        if self.event != expected_event:
            raise ContractError(
                f"segment {self.segment} must use {expected_event}, got {self.event}"
            )
        if self.phase != "causal_prefill_append":
            raise ContractError(
                "raw capture phase must be causal_prefill_append; denoiser/refinement state is forbidden"
            )
        if self.start_token < 0 or self.end_token_exclusive <= self.start_token:
            raise ContractError("segment token range must be non-empty and non-negative")
        if self.token_count != len(self.token_position_ids):
            raise ContractError("token_position_ids length does not match the segment range")
        if tuple(range(self.start_token, self.end_token_exclusive)) != self.token_position_ids:
            raise ContractError(
                "token positions must be the contiguous new cache slice, preserving offsets"
            )
        if self.batch_index != 0 or self.kv_head_index != 0:
            raise ContractError("only batch 0 and KV head 0 are allowed")
        if self.cache_storage_dtype.upper() != "F16":
            raise ContractError("persistent KV cache must be unquantized F16")
        if self.cache_valid_after != self.end_token_exclusive:
            raise ContractError("cache_valid_after must equal the end of the committed slice")
        if self.segment == "prompt":
            if self.canvas_ids:
                raise ContractError("prompt must not have canvas IDs")
        elif self.segment == "remaining_canvases":
            if self.canvas_ids != (4,):
                raise ContractError(
                    "remaining_canvases must contain only canvas 4 in this experiment"
                )
        elif self.canvas_ids != (self.segment_order,):
            raise ContractError(f"{self.segment} has invalid canvas IDs: {self.canvas_ids}")
        if self.segment != "prompt" and self.token_count != CANVAS_LENGTH * len(self.canvas_ids):
            raise ContractError(
                f"{self.segment} must be a {CANVAS_LENGTH}-token finalized canvas slice; "
                f"got {self.token_count} tokens for canvases {self.canvas_ids}"
            )


@dataclass(frozen=True)
class RawSegment:
    metadata: SegmentMetadata
    values: Mapping[tuple[int, str], np.ndarray]
    source_dir: Path

    def validate(self) -> None:
        self.metadata.validate()
        for layer in LAYER_SPECS:
            for tensor_kind in ("key", "value"):
                key = (layer.index, tensor_kind)
                if key not in self.values:
                    raise ContractError(f"missing layer {layer.index} {tensor_kind} array")
                value = self.values[key]
                if value.dtype != np.float32:
                    raise ContractError(f"{key} must be exported as float32, got {value.dtype}")
                if value.shape != (self.metadata.token_count, layer.channels):
                    raise ContractError(
                        f"{key} has shape {value.shape}, expected "
                        f"({self.metadata.token_count}, {layer.channels})"
                    )
                if not np.isfinite(value).all():
                    raise ContractError(f"{key} contains NaN or Inf")
