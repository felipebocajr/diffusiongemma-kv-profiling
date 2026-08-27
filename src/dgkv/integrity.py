"""Artifact-level integrity checks used before manual retrieval from a pod."""

from __future__ import annotations

from pathlib import Path

from .capture_io import sha256_file


class IntegrityError(ValueError):
    pass


def verify_sha256sums(output_root: Path) -> list[Path]:
    output_root = Path(output_root)
    sums_path = output_root / "SHA256SUMS"
    if not sums_path.is_file():
        raise IntegrityError(f"missing checksum manifest: {sums_path}")
    verified: list[Path] = []
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            expected, relative = line.split("  ", maxsplit=1)
        except ValueError as error:
            raise IntegrityError(f"invalid SHA256SUMS line: {line!r}") from error
        path = output_root / relative
        if not path.is_file():
            raise IntegrityError(f"checksum target does not exist: {relative}")
        actual = sha256_file(path)
        if actual != expected:
            raise IntegrityError(f"checksum mismatch: {relative}")
        verified.append(path)
    if not verified:
        raise IntegrityError("checksum manifest was empty")
    return verified
