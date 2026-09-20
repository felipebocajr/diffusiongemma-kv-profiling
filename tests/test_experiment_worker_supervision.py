"""CPU coverage for the orchestrator's supervision of a stage worker.

Before this guard both the read loop and ``wait()`` were unbounded, so a
deadlocked engine hung the whole 29-stage run and kept billing the pod until a
human noticed.  These tests pin the silence budget's behaviour without a GPU.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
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


def test_exited_worker_does_not_leave_its_children_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An orphaned EngineCore once kept the GPU and the stdout pipe after its worker exited."""
    monkeypatch.setenv(WORKER_SILENCE_TIMEOUT_ENV, "30")
    pid_path = tmp_path / "child.pid"
    program = (
        "import subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        f"open({str(pid_path)!r}, 'w').write(str(child.pid))\n"
        "print('spawned', flush=True)\n"
        "sys.exit(4)\n"
    )
    log_path = tmp_path / "process.log"
    started = time.monotonic()

    with log_path.open("a", encoding="utf-8") as log:
        returncode = _run_logged_command(_python(program), log)

    assert returncode == 4
    assert time.monotonic() - started < 20
    child_pid = int(pid_path.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        # A killed child stays a zombie until init reaps it; that is not alive.
        # It may also be reaped between the checks, which ends the wait too.
        try:
            state = Path(f"/proc/{child_pid}/stat").read_text().split(") ", 1)[1]
        except (FileNotFoundError, ProcessLookupError):
            break
        if state.startswith("Z"):
            break
        time.sleep(0.05)
    else:
        pytest.fail("the worker's child survived the worker")


def test_failed_worker_exits_even_when_finalization_would_hang() -> None:
    """The stage-03 worker raised, then hung in teardown with 72 GB allocated."""
    program = (
        "import threading\n"
        "from dgkv.int4_runtime import experiment_worker\n"
        "# A non-daemon thread that never ends blocks interpreter finalization,\n"
        "# the way a live vLLM engine did.\n"
        "threading.Thread(target=threading.Event().wait).start()\n"
        "def fail(args):\n"
        "    raise experiment_worker.ExperimentWorkerError('stage failed')\n"
        "experiment_worker.run_worker = fail\n"
        "experiment_worker.main(['--stage', 'data', '--config', 'x',"
        " '--process-root', 'x', '--artifact-root', 'x'])\n"
    )
    completed = subprocess.run(
        _python(program), capture_output=True, text=True, timeout=60, check=False
    )

    assert completed.returncode == 1
    assert "ExperimentWorkerError: stage failed" in completed.stderr
