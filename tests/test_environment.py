from __future__ import annotations

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

import dgkv.environment as environment


class _FakeCuda:
    @staticmethod
    def is_available() -> bool:
        return True

    @staticmethod
    def device_count() -> int:
        return 1

    @staticmethod
    def get_device_name(index: int) -> str:
        assert index == 0
        return environment.EXPECTED_GPU


def test_environment_manifest_pins_gpu_model_image_and_commit(monkeypatch, tmp_path) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"pinned model")
    expected_sha = hashlib.sha256(model.read_bytes()).hexdigest()
    monkeypatch.setattr(environment, "GGUF_SHA256", expected_sha)
    monkeypatch.setattr(environment, "_ram_bytes", lambda: 117 * 1024**3)
    monkeypatch.setattr(
        environment,
        "_command_text",
        lambda command: (
            "NVIDIA A100 80GB PCIe, 81920, 570.00"
            if command[0] == "nvidia-smi"
            else "14"
        ),
    )
    fake_torch = SimpleNamespace(
        __version__="2.8.0",
        version=SimpleNamespace(cuda="12.8"),
        cuda=_FakeCuda(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    image = "ghcr.io/felipebocajr/diffusiongemma-kv-profiling@sha256:" + "a" * 64

    destination = environment.write_environment_manifest(
        model,
        tmp_path / "outputs",
        image_reference=image,
        source_commit="b" * 40,
    )

    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["image_reference"] == image
    assert payload["source_commit"] == "b" * 40
    assert payload["gpu"] == {
        "count": 1,
        "name": "NVIDIA A100 80GB PCIe",
        "memory_total_mib": 81920,
        "driver_version": "570.00",
    }
    assert payload["host"]["logical_vcpus"] == 14
    assert payload["model"]["sha256"] == expected_sha


def test_environment_manifest_rejects_non_digest_image(monkeypatch, tmp_path) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"pinned model")
    monkeypatch.setattr(environment, "GGUF_SHA256", hashlib.sha256(model.read_bytes()).hexdigest())

    with pytest.raises(environment.EnvironmentError, match="immutable GHCR digest"):
        environment.write_environment_manifest(
            model,
            tmp_path / "outputs",
            image_reference="ghcr.io/felipebocajr/diffusiongemma-kv-profiling:latest",
            source_commit="b" * 40,
        )
