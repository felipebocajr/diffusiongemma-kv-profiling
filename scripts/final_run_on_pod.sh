#!/usr/bin/env bash
# Run the final benchmarks, or the attention diagnostic beside them, on the pod,
# detached from the SSH session.
#
# An SSH session does not inherit the container's environment, so this loads
# the DGKV_, HF_, TRANSFORMERS_, VLLM_ and CUDA variables from PID 1, runs the
# selected script from beside this file, and appends progress to
# $DGKV_PERSISTENT_ROOT/diagnostics/<run>.status, whose last line is "done"
# once the run has exited.  DGKV_RUN selects the script from a fixed list:
#
#   final (default)       run_final_benchmarks.py         final-run.status
#   attention-causality   diagnose_attention_causality.py attention-causality.status
#   kernel-profile        profile_kernels.py              kernel-profile.status
#
# This script never creates, starts, stops, or terminates a Pod.
#
#   SCRIPT_COMMIT=<sha> [DGKV_RUN=attention-causality] setsid nohup \
#     bash final_run_on_pod.sh [--resume DIR] >/dev/null 2>&1 </dev/null &
set -u

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Read before the container's DGKV_ variables are exported below.
RUN="${DGKV_RUN:-final}"
case "$RUN" in
  final) SCRIPT=run_final_benchmarks.py NAME=final-run ;;
  attention-causality) SCRIPT=diagnose_attention_causality.py NAME=attention-causality ;;
  kernel-profile) SCRIPT=profile_kernels.py NAME=kernel-profile ;;
  *) SCRIPT="" NAME=final-run ;;
esac
# Each NUL-separated entry is exported whole, so no value is ever evaluated.
while IFS= read -r -d '' entry; do
  case "$entry" in
    DGKV_*|HF_*|HUGGINGFACE_*|TRANSFORMERS_*|VLLM_*|CUDA*|PATH=*|LD_LIBRARY_PATH=*|PYTHONUNBUFFERED=*)
      export "$entry" ;;
  esac
done < "${DGKV_ENV_SOURCE:-/proc/1/environ}"

ROOT="${DGKV_PERSISTENT_ROOT:-/workspace/dgkv-data}"
STATUS="$ROOT/diagnostics/$NAME.status"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$ROOT/logs/$NAME-$STAMP.log"
mkdir -p "$ROOT/diagnostics" "$ROOT/logs"
if [[ -z "$SCRIPT" ]]; then
  printf 'error: unknown DGKV_RUN %s\ndone\n' "$RUN" > "$STATUS"
  exit 2
fi
if [[ -z "${SCRIPT_COMMIT:-}" ]]; then
  printf 'error: set SCRIPT_COMMIT to the commit of %s\ndone\n' "$SCRIPT" > "$STATUS"
  exit 2
fi
echo "started $STAMP image=${DGKV_IMAGE_REFERENCE:-unknown} commit=$SCRIPT_COMMIT log=$LOG" > "$STATUS"
PYTHONPATH=/opt/dgkv/src python3 "$HERE/$SCRIPT" \
  --script-commit "$SCRIPT_COMMIT" "$@" > "$LOG" 2>&1
echo "exit=$? $(date -u +%H:%M:%S)" >> "$STATUS"
echo done >> "$STATUS"
