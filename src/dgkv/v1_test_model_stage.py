"""Explicit CPU-stage utility for the pinned H100/FP8 v1-test model snapshot."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from .capture_io import atomic_write_json
from .v1_test_benchmark import (
    MIN_VOLUME_FREE_BYTES,
    MODEL_STAGE_MANIFEST,
    V1TestBenchmarkError,
    build_model_stage_manifest,
    load_v1_test_config,
)


def _require_authorized_cpu_staging() -> None:
    """Fail before any Hub operation outside the authorized CPU staging lane."""
    if os.environ.get("DGKV_H100_EXPERIMENT_IMAGE") == "1":
        raise V1TestBenchmarkError(
            "model staging is prohibited in the H100 experiment image"
        )
    if os.environ.get("DGKV_INPUT_STAGING_AUTHORIZED") != "1":
        raise V1TestBenchmarkError(
            "model staging requires DGKV_INPUT_STAGING_AUTHORIZED=1"
        )
    try:
        import torch
    except ImportError:  # pragma: no cover - a minimal CPU stager may omit torch
        return
    if torch.cuda.is_available():
        raise V1TestBenchmarkError("model staging is prohibited on a GPU/H100 runtime")


def stage_model_snapshot(config_path: Path, persistent_root: Path) -> Path:
    """Download the exact model revision and save a full checksum manifest.

    This command is intentionally explicit and is for an authorized CPU staging
    Pod only. It does not create or manage any RunPod resource itself.
    """
    _require_authorized_cpu_staging()
    config = load_v1_test_config(config_path)
    root = Path(persistent_root).resolve()
    if not root.is_dir():
        raise V1TestBenchmarkError("persistent_root must be an existing mounted volume")
    hf_home = root / "hf"
    cache_dir = hf_home / "hub"
    # The remote identity lookup is part of the authorized staging operation;
    # clear offline mode before contacting the Hub rather than only before the
    # later snapshot download.
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    model_info = HfApi().model_info(
        repo_id=config.model_repository,
        revision=config.model_revision,
        files_metadata=True,
    )
    expected_model_bytes = 0
    for sibling in model_info.siblings:
        size = getattr(sibling, "size", None)
        if size is None:
            lfs = getattr(sibling, "lfs", None)
            size = getattr(lfs, "size", None)
        if not isinstance(size, int) or size < 0:
            raise V1TestBenchmarkError("unable to determine the pinned model file sizes")
        expected_model_bytes += size
    if expected_model_bytes <= 0:
        raise V1TestBenchmarkError("the pinned model reports no downloadable files")
    expected_free = expected_model_bytes + MIN_VOLUME_FREE_BYTES
    if shutil.disk_usage(root).free < expected_free:
        raise V1TestBenchmarkError("persistent volume lacks model size plus 25 GiB before staging")
    snapshot = Path(
        snapshot_download(
            repo_id=config.model_repository,
            revision=config.model_revision,
            cache_dir=str(cache_dir),
        )
    )
    manifest = build_model_stage_manifest(hf_home, config, snapshot)
    if shutil.disk_usage(root).free < MIN_VOLUME_FREE_BYTES:
        raise V1TestBenchmarkError("persistent volume has less than 25 GiB free after staging")
    destination = hf_home / MODEL_STAGE_MANIFEST
    atomic_write_json(destination, manifest)
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/h100_fp8_v1_test.yaml")
    parser.add_argument("--persistent-root", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    print(stage_model_snapshot(Path(args.config), Path(args.persistent_root)))


if __name__ == "__main__":
    main()
