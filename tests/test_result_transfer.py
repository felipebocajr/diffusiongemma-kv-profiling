"""Exercise ``fetch_from_pod.sh`` across different pod/local directories."""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("use_rsync", [False, True])
def test_archive_can_be_retrieved_and_verified(tmp_path, use_rsync):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "pod" / "outputs"
    output.mkdir(parents=True)
    payload = b"small experimental result\n"
    (output / "result.txt").write_bytes(payload)
    (output / "SHA256SUMS").write_text(
        f"{hashlib.sha256(payload).hexdigest()}  result.txt\n"
    )
    environment = dict(os.environ)
    # The archive and checksum ``package_h100_fp8_int4_artifact.sh`` leaves on the pod.
    archive_dir = output.parent / "artifacts"
    archive_dir.mkdir()
    archive = archive_dir / "diffusiongemma-kv-profiling-transfer-test.tar.gz"
    subprocess.run(["tar", "-C", str(output.parent), "-czf", str(archive), "outputs"], check=True)
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    Path(f"{archive}.sha256").write_text(f"{checksum}  {archive.name}\n")
    # A transport double copies actual bytes but requires scp's real port flag.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for command in ("bash", "mkdir", "basename", "sha256sum"):
        (bin_dir / command).symlink_to(shutil.which(command))
    transport = (
        f"#!{Path(sys.executable).resolve()}\n"
        "import pathlib, shutil, sys\n"
        "args = sys.argv[1:]\n"
        "if pathlib.Path(sys.argv[0]).name == 'scp':\n"
        "    assert '-P' in args and args[args.index('-P') + 1] == '22022'\n"
        "shutil.copy2(args[-2].split(':', 1)[1], args[-1])\n"
    )
    for name in (["scp", "rsync"] if use_rsync else ["scp"]):
        target = bin_dir / name
        target.write_text(transport)
        target.chmod(0o755)
    key = tmp_path / "test-key"
    key.touch()
    destination = tmp_path / "local"
    subprocess.run(
        [str(root / "scripts/fetch_from_pod.sh"), "test-host", "22022",
         str(key), str(archive), str(destination)],
        env={**environment, "PATH": str(bin_dir)},
        check=True,
    )
    local_archive = destination / archive.name
    assert local_archive.read_bytes() == archive.read_bytes()
    # Use system tar for both gzip and zstd, then inspect the recovered payload.
    recovered = tmp_path / "recovered"
    recovered.mkdir()
    subprocess.run(["tar", "-xf", str(local_archive), "-C", str(recovered)], check=True)
    assert (recovered / "outputs/result.txt").read_bytes() == payload
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=recovered / "outputs", check=True)
