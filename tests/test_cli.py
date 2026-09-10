from __future__ import annotations

from pathlib import Path

import dgkv.cli as cli


def test_profile_cli_passes_pinned_configuration_to_native(monkeypatch, tmp_path) -> None:
    received: dict[str, object] = {}

    def fake_run_profile(native_bin, model, output_root, config) -> None:
        received.update(
            native_bin=native_bin,
            model=model,
            output_root=output_root,
            config=config,
        )

    monkeypatch.setattr(cli, "run_profile", fake_run_profile)
    config = Path(__file__).parents[1] / "configs" / "profile.yaml"
    cli.main(
        [
            "profile",
            "--config",
            str(config),
            "--native-bin",
            str(tmp_path / "dgkv-profiler"),
            "--model",
            str(tmp_path / "model.gguf"),
            "--output-root",
            str(tmp_path / "outputs"),
        ]
    )

    assert received["config"].canvas_count == 4
    assert received["config"].canvas_length == 256
    assert received["output_root"] == (tmp_path / "outputs").resolve()


def test_render_cli_delegates_to_artifact_only_renderer(monkeypatch, tmp_path) -> None:
    received: dict[str, Path] = {}

    def fake_render(output_root: Path, raw_root: Path) -> None:
        received["output_root"] = output_root
        received["raw_root"] = raw_root

    monkeypatch.setattr(cli, "_render", fake_render)
    cli.main(["render", "--output-root", str(tmp_path / "outputs")])

    assert received["output_root"] == (tmp_path / "outputs").resolve()
    assert received["raw_root"] == (tmp_path / "outputs" / "raw").resolve()


def test_memory_cli_uses_existing_report_without_native_binary(monkeypatch, tmp_path) -> None:
    calls: list[tuple[str, object]] = []
    report = tmp_path / "report.json"

    def fake_write(report_path, output_root):
        calls.append(("write", report_path))
        return None, output_root / "results" / "memory_composition.csv"

    def fake_plot(report_path, output_root):
        calls.append(("plot", report_path))
        return output_root / "figures" / "model_state_memory_composition.png"

    monkeypatch.setattr(cli, "write_memory_composition", fake_write)
    monkeypatch.setattr(cli, "plot_memory_composition", fake_plot)
    monkeypatch.setattr(
        cli, "write_artifact_manifest", lambda *args, **kwargs: tmp_path / "manifest.json"
    )

    cli.main(["memory", "--report", str(report), "--output-root", str(tmp_path / "outputs")])

    assert calls == [("write", report.resolve()), ("plot", report.resolve())]


def test_cli_has_no_aws_or_s3_command() -> None:
    parser = cli.build_parser()
    help_text = parser.format_help().lower()
    assert "s3" not in help_text
    assert "aws" not in help_text


def test_cli_exposes_fixed_quantization_modes_without_group_size_flag() -> None:
    parser = cli.build_parser()
    quantize = parser.parse_args(
        ["quantize", "--native-bin", "/tmp/native", "--model", "/tmp/model"]
    )
    memory = parser.parse_args(["memory", "--cache-mode", "int4_canvas256"])

    assert quantize.command == "quantize"
    assert memory.cache_mode == "int4_canvas256"
    assert "--group-size" not in parser.format_help()


def test_environment_cli_records_explicit_immutable_inputs(monkeypatch, tmp_path) -> None:
    received: dict[str, object] = {}

    def fake_write(model, output_root, image_reference=None, source_commit=None):
        received.update(
            model=model,
            output_root=output_root,
            image_reference=image_reference,
            source_commit=source_commit,
        )
        return output_root / "results" / "environment_manifest.json"

    monkeypatch.setattr(cli, "write_environment_manifest", fake_write)
    cli.main(
        [
            "environment",
            "--model",
            str(tmp_path / "model.gguf"),
            "--output-root",
            str(tmp_path / "outputs"),
            "--image-reference",
            "ghcr.io/example/image@sha256:" + "a" * 64,
            "--source-commit",
            "b" * 40,
        ]
    )

    assert received["model"] == tmp_path / "model.gguf"
    assert received["output_root"] == (tmp_path / "outputs").resolve()
    assert received["source_commit"] == "b" * 40
