"""Counters that separate validation behavior from throughput-eligible behavior."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .layout import CACHE_MODE_DIRECT, CACHE_MODE_VALIDATE


class TelemetryContractError(RuntimeError):
    """Raised when recorded behavior contradicts the declared cache mode."""


@dataclass
class INT4Telemetry:
    whole_cache_f16_materializations: int = 0
    whole_cache_f16_bytes: int = 0
    f16_shadow_bytes: int = 0
    attention_fallbacks: int = 0
    denoiser_persistent_writes: int = 0
    committed_group_rewrites: int = 0
    cpu_sampling_events: int = 0
    packed_payload_bytes_read: int = 0
    scale_bytes_read: int = 0

    def record_whole_cache_materialization(self, byte_count: int) -> None:
        if byte_count <= 0:
            raise TelemetryContractError("materialized dense byte count must be positive")
        self.whole_cache_f16_materializations += 1
        self.whole_cache_f16_bytes += byte_count

    def record_packed_read(self, payload_bytes: int, scale_bytes: int) -> None:
        if payload_bytes <= 0 or scale_bytes <= 0:
            raise TelemetryContractError("packed payload and scale reads must be positive")
        self.packed_payload_bytes_read += payload_bytes
        self.scale_bytes_read += scale_bytes

    def as_dict(self) -> dict[str, int]:
        return asdict(self)

    def assert_mode_contract(self, mode: str) -> None:
        if mode == CACHE_MODE_VALIDATE:
            if self.whole_cache_f16_materializations <= 0 or self.whole_cache_f16_bytes <= 0:
                raise TelemetryContractError(
                    "validation mode must record complete committed-cache dense materialization"
                )
            # The validation path keeps no copy of the original K/V: readers
            # are compared with each other in-engine instead.
            if self.f16_shadow_bytes != 0:
                raise TelemetryContractError("validation mode must not allocate an F16 shadow")
            return
        if mode != CACHE_MODE_DIRECT:
            raise TelemetryContractError(f"unsupported INT4 telemetry mode: {mode}")
        prohibited = {
            "whole_cache_f16_materializations": self.whole_cache_f16_materializations,
            "whole_cache_f16_bytes": self.whole_cache_f16_bytes,
            "f16_shadow_bytes": self.f16_shadow_bytes,
            "attention_fallbacks": self.attention_fallbacks,
            "denoiser_persistent_writes": self.denoiser_persistent_writes,
            "committed_group_rewrites": self.committed_group_rewrites,
            "cpu_sampling_events": self.cpu_sampling_events,
        }
        nonzero = {name: value for name, value in prohibited.items() if value != 0}
        if nonzero:
            raise TelemetryContractError(
                f"INT4_CANVAS256 contains throughput-ineligible behavior: {nonzero}"
            )
        if self.packed_payload_bytes_read <= 0 or self.scale_bytes_read <= 0:
            raise TelemetryContractError(
                "INT4_CANVAS256 must read packed payload bytes and F16 scale bytes"
            )
