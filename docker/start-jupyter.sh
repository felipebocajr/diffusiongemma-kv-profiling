#!/usr/bin/env bash
set -Eeuo pipefail

: "${JUPYTER_TOKEN:?Set JUPYTER_TOKEN when creating the pod.}"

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
  --ServerApp.root_dir="${DGKV_WORKSPACE}"
