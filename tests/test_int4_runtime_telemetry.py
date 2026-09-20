from __future__ import annotations

import pytest

from dgkv.int4_runtime.layout import CACHE_MODE_DIRECT, CACHE_MODE_VALIDATE
from dgkv.int4_runtime.telemetry import INT4Telemetry, TelemetryContractError


def test_direct_mode_requires_packed_payload_and_scale_reads() -> None:
    telemetry = INT4Telemetry()
    with pytest.raises(TelemetryContractError, match="must read"):
        telemetry.assert_mode_contract(CACHE_MODE_DIRECT)

    telemetry.record_packed_read(1024, 256)
    telemetry.assert_mode_contract(CACHE_MODE_DIRECT)


@pytest.mark.parametrize(
    "field",
    [
        "whole_cache_f16_materializations",
        "whole_cache_f16_bytes",
        "f16_shadow_bytes",
        "attention_fallbacks",
        "denoiser_persistent_writes",
        "committed_group_rewrites",
        "cpu_sampling_events",
    ],
)
def test_direct_mode_rejects_each_prohibited_behavior(field: str) -> None:
    telemetry = INT4Telemetry(packed_payload_bytes_read=1, scale_bytes_read=1)
    setattr(telemetry, field, 1)
    with pytest.raises(TelemetryContractError, match="throughput-ineligible"):
        telemetry.assert_mode_contract(CACHE_MODE_DIRECT)


def test_validation_mode_requires_materialization_and_no_shadow_copy() -> None:
    telemetry = INT4Telemetry()
    with pytest.raises(TelemetryContractError, match="materialization"):
        telemetry.assert_mode_contract(CACHE_MODE_VALIDATE)

    telemetry.record_whole_cache_materialization(4096)
    telemetry.assert_mode_contract(CACHE_MODE_VALIDATE)

    # The validation path compares the two readers in-engine; it keeps no copy
    # of the original K/V, so a recorded shadow means an unexpected mirror.
    telemetry.f16_shadow_bytes = 8192
    with pytest.raises(TelemetryContractError, match="shadow"):
        telemetry.assert_mode_contract(CACHE_MODE_VALIDATE)
