from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from dgkv.config import load_profile_config
from dgkv.constants import THROUGHPUT_MEASUREMENT_ORDER
from dgkv.native import run_quantize


def _argument(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def test_quantize_runs_fixed_modes_sequentially_in_independent_processes(
    monkeypatch, tmp_path
) -> None:
    binary = tmp_path / "runner"
    model = tmp_path / "diffusiongemma-26B-A4B-it-Q8_0.gguf"
    binary.touch()
    model.touch()
    commands: list[list[str]] = []

    def fake_run(command, check):
        assert check is False
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("dgkv.native.subprocess.run", fake_run)
    config = load_profile_config(Path(__file__).parents[1] / "configs" / "profile.yaml")
    run_quantize(binary, model, tmp_path / "outputs", config)

    assert [_argument(command, "--cache-mode") for command in commands] == [
        "standard_f16",
        "int4_canvas256",
        *THROUGHPUT_MEASUREMENT_ORDER,
    ]
    assert all("--group-size" not in command for command in commands)
    assert all("--attention-probe" in command for command in commands[:2])
    assert all("--attention-probe" not in command for command in commands[2:])


def test_failed_pair_is_archived_and_both_modes_are_repeated(monkeypatch, tmp_path) -> None:
    binary = tmp_path / "runner"
    model = tmp_path / "diffusiongemma-26B-A4B-it-Q8_0.gguf"
    binary.touch()
    model.touch()
    commands: list[list[str]] = []

    def fake_run(command, check):
        assert check is False
        commands.append(command)
        return SimpleNamespace(returncode=1 if len(commands) == 2 else 0)

    monkeypatch.setattr("dgkv.native.subprocess.run", fake_run)
    config = load_profile_config(Path(__file__).parents[1] / "configs" / "profile.yaml")
    output = tmp_path / "outputs"
    run_quantize(binary, model, output, config)

    assert [_argument(command, "--cache-mode") for command in commands[:4]] == [
        "standard_f16",
        "int4_canvas256",
        "standard_f16",
        "int4_canvas256",
    ]
    assert (output / "failed/pair_00_attempt_01/00_warmup_standard_f16").is_dir()
    assert (output / "failed/pair_00_attempt_01/01_warmup_int4_canvas256").is_dir()
