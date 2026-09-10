"""Exercise packaging and transport across different pod/local directories."""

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
    environment = {**os.environ, "DGKV_RUN_ID": "transfer-test"}
    subprocess.run(
        ["bash", str(root / "scripts/package_results.sh"), str(output)],
        env=environment,
        check=True,
    )
    archive = next((output.parent / "artifacts").glob("*.tar.*"))
    if archive.suffix == ".sha256":
        archive = Path(str(archive).removesuffix(".sha256"))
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
