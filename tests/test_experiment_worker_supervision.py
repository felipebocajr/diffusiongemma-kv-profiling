"""CPU coverage for the orchestrator's supervision of a stage worker.

Before this guard both the read loop and ``wait()`` were unbounded, so a
deadlocked engine hung the whole 29-stage run and kept billing the pod until a
human noticed.  These tests pin the silence budget's behaviour without a GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from dgkv.int4_runtime.experiment import (
    DEFAULT_WORKER_SILENCE_TIMEOUT_SECONDS,
    WORKER_SILENCE_TIMEOUT_ENV,
    ExperimentOrchestrationError,
    _run_logged_command,
    _worker_silence_timeout,
)


def _python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_silent_worker_is_stopped_once_the_budget_expires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(WORKER_SILENCE_TIMEOUT_ENV, "0.5")
    log_path = tmp_path / "process.log"

    with (
        log_path.open("a", encoding="utf-8") as log,
        pytest.raises(ExperimentOrchestrationError, match="no output"),
    ):
        _run_logged_command(_python("import time; time.sleep(600)"), log)


def test_worker_that_keeps_logging_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chatter shorter than the budget must not be mistaken for a hang."""
    monkeypatch.setenv(WORKER_SILENCE_TIMEOUT_ENV, "2")
    log_path = tmp_path / "process.log"
    program = (
        "import time\n"
        "for index in range(6):\n"
        "    print(f'tick {index}', flush=True)\n"
        "    time.sleep(0.4)\n"
    )

    with log_path.open("a", encoding="utf-8") as log:
        returncode = _run_logged_command(_python(program), log)

    assert returncode == 0
    assert log_path.read_text(encoding="utf-8").count("tick ") == 6


def test_worker_exit_code_is_propagated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(WORKER_SILENCE_TIMEOUT_ENV, "30")
    log_path = tmp_path / "process.log"

    with log_path.open("a", encoding="utf-8") as log:
        returncode = _run_logged_command(
            _python("import sys; print('boom', flush=True); sys.exit(3)"), log
        )

    assert returncode == 3
    assert "boom" in log_path.read_text(encoding="utf-8")


def test_budget_of_zero_disables_the_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(WORKER_SILENCE_TIMEOUT_ENV, "0")
    assert _worker_silence_timeout() is None

    log_path = tmp_path / "process.log"
    with log_path.open("a", encoding="utf-8") as log:
        assert _run_logged_command(_python("import time; time.sleep(0.2)"), log) == 0


def test_unset_budget_falls_back_to_the_documented_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(WORKER_SILENCE_TIMEOUT_ENV, raising=False)
    assert _worker_silence_timeout() == DEFAULT_WORKER_SILENCE_TIMEOUT_SECONDS


@pytest.mark.parametrize("value", ["abc", "-1"])
def test_invalid_budget_is_rejected(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(WORKER_SILENCE_TIMEOUT_ENV, value)
    with pytest.raises(ExperimentOrchestrationError, match=WORKER_SILENCE_TIMEOUT_ENV):
        _worker_silence_timeout()
