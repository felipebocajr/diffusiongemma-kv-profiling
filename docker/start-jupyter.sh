#!/usr/bin/env bash
set -Eeuo pipefail

: "${JUPYTER_TOKEN:?Set JUPYTER_TOKEN when creating the pod.}"

if ! command -v sshd >/dev/null 2>&1; then
  echo "The image is missing openssh-server; rebuild the RunPod image." >&2
  exit 1
fi

# RunPod injects an account key before the container starts.  When PUBLIC_KEY is
# explicitly supplied by a pod configuration, install it without replacing an
# injected key otherwise.  SSH is used only to retrieve the final archive.
install -d -m 0755 /run/sshd
if [[ -n "${PUBLIC_KEY:-}" ]]; then
  install -d -m 0700 /root/.ssh
  printf '%s\n' "${PUBLIC_KEY}" > /root/.ssh/authorized_keys
  chmod 0600 /root/.ssh/authorized_keys
fi
ssh-keygen -A
if ! pgrep -x sshd >/dev/null 2>&1; then
  /usr/sbin/sshd
fi

mkdir -p "${DGKV_WORKSPACE}" "${DGKV_WORKSPACE}/outputs"
rsync --archive --ignore-existing \
  --exclude '.git/' \
  --exclude '.venv/' \
  --exclude 'venv/' \
  --exclude 'outputs/' \
  --exclude 'artifacts/' \
  "${DGKV_SOURCE}/" "${DGKV_WORKSPACE}/"
cd "${DGKV_WORKSPACE}"
export PYTHONPATH="${DGKV_WORKSPACE}/src${PYTHONPATH:+:${PYTHONPATH}}"

exec jupyter lab \
  --allow-root \
  --no-browser \
  --ServerApp.ip=0.0.0.0 \
  --ServerApp.port=8888 \
  --ServerApp.token="${JUPYTER_TOKEN}" \
  --ServerApp.password='' \
  --ServerApp.trust_xheaders=True \
  --ServerApp.allow_origin_pat='^https://[a-z0-9-]+-[0-9]+\\.proxy\\.runpod\\.net$' \
  --ServerApp.root_dir="${DGKV_WORKSPACE}"
