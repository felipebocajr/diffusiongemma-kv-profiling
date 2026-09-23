#!/usr/bin/env bash
# Run the final benchmarks on the pod, detached from the SSH session.
#
# An SSH session does not inherit the container's environment, so this loads
# the DGKV_, HF_, TRANSFORMERS_, VLLM_ and CUDA variables from PID 1, runs
# scripts/run_final_benchmarks.py from beside this file, and appends progress
# to $DGKV_PERSISTENT_ROOT/diagnostics/final-run.status, whose last line is
# "done" once the run has exited.
#
# This script never creates, starts, stops, or terminates a Pod.
#
#   SCRIPT_COMMIT=<sha> setsid nohup bash final_run_on_pod.sh [--resume DIR] \
#     >/dev/null 2>&1 </dev/null &
set -u

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Each NUL-separated entry is exported whole, so no value is ever evaluated.
while IFS= read -r -d '' entry; do
  case "$entry" in
    DGKV_*|HF_*|HUGGINGFACE_*|TRANSFORMERS_*|VLLM_*|CUDA*|PATH=*|LD_LIBRARY_PATH=*|PYTHONUNBUFFERED=*)
      export "$entry" ;;
  esac
done < "${DGKV_ENV_SOURCE:-/proc/1/environ}"

ROOT="${DGKV_PERSISTENT_ROOT:-/workspace/dgkv-data}"
STATUS="$ROOT/diagnostics/final-run.status"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$ROOT/logs/final-run-$STAMP.log"
mkdir -p "$ROOT/diagnostics" "$ROOT/logs"
if [[ -z "${SCRIPT_COMMIT:-}" ]]; then
  printf 'error: set SCRIPT_COMMIT to the commit of run_final_benchmarks.py\ndone\n' > "$STATUS"
  exit 2
fi
echo "started $STAMP image=${DGKV_IMAGE_REFERENCE:-unknown} commit=$SCRIPT_COMMIT log=$LOG" > "$STATUS"
PYTHONPATH=/opt/dgkv/src python3 "$HERE/run_final_benchmarks.py" \
  --script-commit "$SCRIPT_COMMIT" "$@" > "$LOG" 2>&1
echo "exit=$? $(date -u +%H:%M:%S)" >> "$STATUS"
echo done >> "$STATUS"
