#!/usr/bin/env bash
# Copy every experiment artifact off the network volume to this checkout.
#
# Run artifacts live only on the RunPod network volume until this runs. A Pod
# can be terminated without warning — one was, on 2026-09-20 — and the volume
# is the single copy of every proving run, diagnostic, and result. Retrieval is
# therefore part of finishing a run, not an afterthought.
#
# This script never creates, starts, stops, or terminates a Pod. It needs one
# already running, and it leaves the volume untouched apart from a single
# export archive it writes and then deletes.
#
#   scripts/fetch_h100_artifacts.sh --pod-id <id>
#   scripts/fetch_h100_artifacts.sh --host <ip> --port <port>
#
# The model and datasets are excluded: they are staged inputs, reproducible
# from their pinned revisions, and 27 GB.
set -Eeuo pipefail

POD_ID=""
HOST=""
PORT=""
KEY="${DGKV_SSH_KEY:-$HOME/.ssh/dgkv_runpod}"
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${DGKV_ARTIFACT_DEST:-$PROJECT_ROOT/artifacts/pod-export}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pod-id) POD_ID="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --key) KEY="$2"; shift 2 ;;
    --dest) DEST="$2"; shift 2 ;;
    *) echo "usage: $0 [--pod-id ID | --host IP --port PORT] [--key PATH] [--dest DIR]" >&2; exit 2 ;;
  esac
done

if [[ -n "$POD_ID" ]]; then
  # Read-only lookup; this does not change the Pod's lifecycle.
  read -r HOST PORT < <(runpodctl ssh info "$POD_ID" | python3 -c \
    'import json,sys; p=json.load(sys.stdin); print(p["ip"], p["port"])')
fi
[[ -n "$HOST" && -n "$PORT" ]] || { echo "need --pod-id or --host and --port" >&2; exit 2; }
[[ -f "$KEY" ]] || { echo "ssh key not found: $KEY" >&2; exit 2; }

SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
     -o LogLevel=ERROR -o BatchMode=yes "root@$HOST" -p "$PORT")
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
REMOTE="/workspace/dgkv-data/export-${STAMP}.tar.zst"

echo "packaging on the pod ..."
DIGEST="$("${SSH[@]}" "set -e
  cd /workspace/dgkv-data
  tar -I 'zstd -9 -T0' -cf '${REMOTE}' artifacts diagnostics logs inputs_manifest.json
  sha256sum '${REMOTE}' | cut -d' ' -f1")"
[[ "$DIGEST" =~ ^[0-9a-f]{64}$ ]] || { echo "remote did not report a digest" >&2; exit 1; }

mkdir -p "$DEST"
echo "downloading ..."
scp -i "$KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o LogLevel=ERROR -P "$PORT" "root@$HOST:${REMOTE}" "$DEST/"

LOCAL="$DEST/$(basename "$REMOTE")"
echo "${DIGEST}  ${LOCAL}" | sha256sum -c -

echo "extracting ..."
tar -I zstd -xf "$LOCAL" -C "$DEST"

# The archive on the volume was only a transport; the volume keeps the originals.
"${SSH[@]}" "rm -f '${REMOTE}'"

echo
echo "artifacts retrieved to: $DEST"
find "$DEST" -type f ! -name '*.tar.zst' | wc -l | xargs echo "files:"
