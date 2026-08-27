"""Command-line entrypoints for the reproducible analysis workflow."""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

from .analysis import analyze_raw_captures, write_artifact_manifest
from .config import load_profile_config
from .integrity import verify_sha256sums
from .memory import plot_memory_composition, write_memory_composition
from .native import run_memory, run_profile
from .plotting import plot_all_segment_surfaces


def _output_path(value: str) -> Path:
    return Path(value).resolve()


def _all_artifacts(output_root: Path) -> list[Path]:
    excluded = {"SHA256SUMS", "artifact_manifest.json"}
    return [
        path
        for path in output_root.rglob("*")
        if path.is_file() and path.name not in excluded and ".ipynb_checkpoints" not in path.parts
    ]


def _render(output_root: Path, raw_root: Path) -> None:
    segments, result_paths = analyze_raw_captures(raw_root, output_root)
    figure_paths = plot_all_segment_surfaces(segments, output_root)
    write_artifact_manifest(
        output_root,
        [*result_paths, *figure_paths, *_all_artifacts(output_root)],
        extra={"raw_root": str(raw_root)},
    )


def command_profile(arguments: argparse.Namespace) -> None:
    config = load_profile_config(Path(arguments.config))
    run_profile(
        Path(arguments.native_bin),
        Path(arguments.model),
        _output_path(arguments.output_root),
        config,
    )


def command_render(arguments: argparse.Namespace) -> None:
    output_root = _output_path(arguments.output_root)
    raw_root = Path(arguments.raw_root).resolve() if arguments.raw_root else output_root / "raw"
    _render(output_root, raw_root)


def command_memory(arguments: argparse.Namespace) -> None:
    output_root = _output_path(arguments.output_root)
    if bool(arguments.native_bin) != bool(arguments.model):
        raise ValueError("--native-bin and --model must be supplied together")
    if arguments.native_bin and arguments.model:
        report_path = run_memory(Path(arguments.native_bin), Path(arguments.model), output_root)
    else:
        report_path = Path(arguments.report).resolve()
    _, csv_path = write_memory_composition(report_path, output_root)
    figure_path = plot_memory_composition(report_path, output_root)
    write_artifact_manifest(output_root, [*_all_artifacts(output_root), csv_path, figure_path])


def command_verify(arguments: argparse.Namespace) -> None:
    verified = verify_sha256sums(_output_path(arguments.output_root))
    print(f"verified {len(verified)} artifact hashes")


def command_package(arguments: argparse.Namespace) -> None:
    output_root = _output_path(arguments.output_root)
    verify_sha256sums(output_root)
    archive = Path(arguments.archive).resolve()
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(output_root, arcname="outputs")
    print(archive)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dgkv", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    profile = commands.add_parser("profile", help="run the native causal-cache profiler")
    profile.add_argument("--config", default="configs/profile.yaml")
    profile.add_argument("--native-bin", required=True)
    profile.add_argument("--model", required=True)
    profile.add_argument("--output-root", default="outputs")
    profile.set_defaults(func=command_profile)

    render = commands.add_parser("render", help="analyze raw captures and render all KV surfaces")
    render.add_argument("--raw-root")
    render.add_argument("--output-root", default="outputs")
    render.set_defaults(func=command_render)

    memory = commands.add_parser("memory", help="render memory tables and donut figure")
    memory.add_argument("--output-root", default="outputs")
    memory.add_argument("--report", default="outputs/results/memory_runtime.json")
    memory.add_argument("--native-bin")
    memory.add_argument("--model")
    memory.set_defaults(func=command_memory)

    verify = commands.add_parser("verify", help="verify the artifact checksum manifest")
    verify.add_argument("--output-root", default="outputs")
    verify.set_defaults(func=command_verify)

    package = commands.add_parser("package", help="create a verified .tar.gz for manual retrieval")
    package.add_argument("--output-root", default="outputs")
    package.add_argument("--archive", required=True)
    package.set_defaults(func=command_package)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    arguments.func(arguments)
