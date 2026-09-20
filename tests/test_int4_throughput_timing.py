"""CPU checks for telemetry excluded from the formal throughput interval."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from dgkv.int4_runtime import experiment_worker as worker

ROOT = Path(__file__).parents[1]


def test_terminal_request_timing_excludes_post_request_telemetry() -> None:
    request_seconds, post_terminal_seconds = worker._terminal_generation_timing(
        {"request_wall_seconds": 1.25},
        llm_return_wall_seconds=1.75,
    )

    assert request_seconds == pytest.approx(1.25)
    assert post_terminal_seconds == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("telemetry", "outer_seconds", "match"),
    [
        ({}, 1.0, "missing"),
        ({"request_wall_seconds": True}, 1.0, "numeric"),
        ({"request_wall_seconds": 0.0}, 1.0, "positive"),
        ({"request_wall_seconds": 1.1}, 1.0, "exceeds"),
    ],
)
def test_terminal_request_timing_fails_closed_on_invalid_evidence(
    telemetry: dict[str, object], outer_seconds: float, match: str
) -> None:
    with pytest.raises(worker.ExperimentWorkerError, match=match):
        worker._terminal_generation_timing(
            telemetry,
            llm_return_wall_seconds=outer_seconds,
        )


def test_one_generation_reports_terminal_scope_not_telemetry_finalize_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    class _Completion:
        token_ids = [77]
        finish_reason = "stop"
        stop_reason = "eos"

    class _Request:
        request_id = "request-1"
        outputs = [_Completion()]

    class _LLM:
        @staticmethod
        def generate(*_args: object, **_kwargs: object) -> list[_Request]:
            return [_Request()]

    def fake_metrics(**kwargs: object) -> dict[str, float]:
        captured.update(kwargs)
        return {"generation_wall_seconds": float(kwargs["generation_seconds"])}

    ticks = iter((100.0, 105.0))
    monkeypatch.setattr(worker.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(
        worker,
        "_load_telemetry_record",
        lambda *_args: {"request_wall_seconds": 2.0},
    )
    monkeypatch.setattr(worker, "derive_metrics", fake_metrics)
    result = worker._one_generation(
        {
            "llm": _LLM(),
            "prompt_ids": [1],
            "sampling": object(),
            "v1_config": object(),
        },
        SimpleNamespace(eos_token_ids=(1,), min_output_tokens=1, max_output_tokens=1024),
        tmp_path / "telemetry.jsonl",
    )

    assert captured["generation_seconds"] == pytest.approx(2.0)
    assert result["generation_wall_seconds"] == pytest.approx(2.0)
    assert result["llm_generate_return_wall_seconds"] == pytest.approx(5.0)
    assert result["post_terminal_telemetry_seconds"] == pytest.approx(3.0)
    assert result["timing_scope"] == "request_terminal_excludes_post_request_telemetry"


def test_main_generation_rejects_early_eos_after_keeping_its_evidence() -> None:
    """An early stop is a contract failure, but only after the tokens are saved.

    ``_run_generation_stage`` writes ``generation_attempt_NN.json`` and only
    then calls ``_assert_minimum_output``; the check used to live inside
    ``_one_generation`` and raised before any evidence reached the disk.
    """
    config = SimpleNamespace(min_output_tokens=512)
    with pytest.raises(worker.ExperimentWorkerError, match="min_output_tokens"):
        worker._assert_minimum_output(config, {"generated_token_ids": [1, 2, 3]})
    worker._assert_minimum_output(config, {"generated_token_ids": list(range(512))})

    source = (ROOT / "src" / "dgkv" / "int4_runtime" / "experiment_worker.py").read_text(
        encoding="utf-8"
    )
    stage = source.split("def _run_generation_stage(", maxsplit=1)[1].split("\ndef ", maxsplit=1)[0]
    assert stage.index("generation_attempt_") < stage.index("_assert_minimum_output(")
    one_generation = source.split("def _one_generation(", maxsplit=1)[1].split("\ndef ", maxsplit=1)[0]
    assert "min_output_tokens" not in one_generation


def test_patches_mark_the_terminal_before_counter_readback_and_serialization() -> None:
    telemetry_patch = (ROOT / "patches" / "vllm" / "0001-dgkv-v1-test-telemetry.patch").read_text(
        encoding="utf-8"
    )
    int4_patch = (
        ROOT / "patches" / "vllm" / "0003-dgkv-int4-eos-and-scheduler-metadata.patch"
    ).read_text(encoding="utf-8")
    profile_patch = (
        ROOT / "patches" / "vllm" / "0005-dgkv-profile-breakdown.patch"
    ).read_text(encoding="utf-8")

    assert "def begin_request" in telemetry_patch
    assert "def mark_request_terminal" in telemetry_patch
    assert '"request_wall_seconds": request_wall_seconds' in telemetry_patch
    assert telemetry_patch.index("mark_request_terminal(req_id)") < telemetry_patch.index(
        "event_count = int(self._dgkv_v1_event_counts[idx].item())"
    )
    assert int4_patch.index("mark_request_terminal(req_id)") < int4_patch.index(
        "layer_counters = torch.stack"
    )
    assert int4_patch.index("request_wall_seconds,") < int4_patch.index("int4_runtime,")
    assert profile_patch.index("torch.cuda.synchronize()") < profile_patch.index(
        "finish_profile_request(req_id)"
    )
    assert "begin_profile_step" in profile_patch
    assert "end_profile_step" in profile_patch
