"""Find which check invalidates INT4 quality requests on the rebuilt prefix path.

Smoke run ``h100-fp8-int4-smoke-20260922T102120230213Z`` (image ``bac44eaa…``)
passed every stage but the two INT4 quality stages.  Every GSM8K and HumanEval
request there ended with ``request_valid`` false and every fault counter at
zero, while each 4,096-token PG-19 generation stayed valid.  The failing
requests have short prompts and stop at EOS inside a canvas; the PG-19 ones
stop at the token limit on a canvas boundary.

This diagnostic reruns the first GSM8K and HumanEval requests in DIRECT mode
with vLLM's engine core in this process, and wraps the backend's kernel entry
points that can clear the flag.  At layer 0 every call records the forward's
placement inputs; the first call that clears ``request_valid`` records which
placement or per-key metadata condition failed.  It uses only the image's code:

    python3 trace_quality_invalidation.py --script-commit <sha> [--output DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# The backend binds its kernels when vLLM builds it; with the engine core in
# this process, the wrappers below are the functions it binds.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
sys.path.insert(0, "/opt/dgkv/src")

import torch  # noqa: E402

from dgkv.int4_runtime import experiment_worker as worker  # noqa: E402
from dgkv.int4_runtime import triton_kernels as kernels  # noqa: E402
from dgkv.int4_runtime.config import load_h100_int4_config  # noqa: E402

CONFIG = Path("/opt/dgkv/configs/h100_fp8_int4.yaml")
MODE = "INT4_CANVAS256"
COMMITTED = 2
# The entry points that take (layer, metadata) and may clear ``request_valid``.
WRAPPED = ("begin_causal_groups", "quantize_store_groups", "rebuild_prefix_chunk")


class Trace:
    """Append-only JSON lines, flushed per record so a crash keeps them."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.handle = path.open("a", encoding="utf-8")
        self.calls = 0
        self.flips = 0
        self.label = "engine-start"

    def write(self, record: dict[str, Any]) -> None:
        self.handle.write(json.dumps({"request": self.label, **record}, default=str) + "\n")
        self.handle.flush()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _slot_state(layer: Any) -> tuple[int, bool, int]:
    slot = int(layer.dgkv_request_slots[0].item())
    return slot, bool(layer.dgkv_request_valid[slot].item()), int(layer.dgkv_committed_tokens[slot].item())


def _first_failure(mask: torch.Tensor, tokens: torch.Tensor, **values: torch.Tensor) -> dict[str, Any]:
    failing = (~mask).nonzero().flatten()
    if failing.numel() == 0:
        return {"failing_keys": 0}
    first = int(failing[0])
    return {
        "failing_keys": int(failing.numel()),
        "first_failing_token": int(tokens[first]),
        **{name: int(value[first]) for name, value in values.items()},
    }


def _diagnose_rebuild(
    layer: Any, metadata: Any, payload: Any, key_workspace: Any, num_chunks: int, sliding_window: int | None
) -> dict[str, Any]:
    """Every condition the rebuild kernel checks, evaluated in PyTorch."""
    slot, _, committed = _slot_state(layer)
    max_model_len = int(layer.dgkv_token_to_group.shape[1])
    lo = max(committed - (sliding_window - 1), 0) if sliding_window else 0
    rows = int(key_workspace.shape[0])
    positions = metadata.positions
    report: dict[str, Any] = {
        "slot": slot,
        "committed": committed,
        "lo": lo,
        "workspace_rows": rows,
        "num_chunks": num_chunks,
        "block_table_shape": list(metadata.block_table.shape),
        "prefix_in_bounds": 0 <= committed <= max_model_len,
        "first_query_position": int(positions[0]),
        "last_query_position": int(positions[-1]),
        "query_tokens": int(positions.numel()),
        "queries_follow_prefix": int(positions[0]) == committed,
        "chunks_hold_prefix": committed - lo <= num_chunks * rows,
    }
    if committed <= lo:
        return report
    device = layer.dgkv_token_to_group.device
    tokens = torch.arange(lo, committed, device=device)
    group = layer.dgkv_token_to_group[slot, tokens].long()
    max_groups = int(layer.dgkv_group_start.shape[1])
    group_in_range = (group >= 0) & (group < max_groups)
    state = layer.dgkv_group_state[slot, group.clamp(0, max_groups - 1)].long()
    position = layer.dgkv_original_position[slot, tokens].long()
    max_position = int(layer.dgkv_rope_cos_sin_cache.shape[0])
    block_size = int(payload.shape[2])
    num_blocks = int(payload.shape[1])
    report["group_in_range"] = _first_failure(group_in_range, tokens, group=group)
    report["group_committed"] = _first_failure(state == COMMITTED, tokens, group=group, state=state)
    report["position_in_range"] = _first_failure(
        (position >= 0) & (position < max_position), tokens, position=position
    )
    report["position_equals_token"] = _first_failure(position == tokens, tokens, position=position)
    if slot < metadata.block_table.shape[0]:
        block = metadata.block_table[slot, tokens // block_size].long()
        report["block_in_range"] = _first_failure(
            (block >= 0) & (block < num_blocks), tokens, block=block
        )
    else:
        report["block_in_range"] = {"slot_outside_block_table": True}
    groups = sorted({int(value) for value in group[group_in_range].tolist()})
    report["groups"] = {
        str(index): {
            "state": int(layer.dgkv_group_state[slot, index]),
            "start": int(layer.dgkv_group_start[slot, index]),
        }
        for index in groups[:16]
    }
    report["group_count"] = int(layer.dgkv_group_count[slot].item())
    report["pending_group_count"] = int(layer.dgkv_pending_group_count[slot].item())
    return report


def _wrap(trace: Trace, name: str, original: Callable[..., Any]) -> Callable[..., Any]:
    def traced(layer: Any, metadata: Any, *args: Any, **kwargs: Any) -> Any:
        torch.cuda.synchronize()
        _, valid_before, committed_before = _slot_state(layer)
        result = original(layer, metadata, *args, **kwargs)
        torch.cuda.synchronize()
        slot, valid_after, committed_after = _slot_state(layer)
        trace.calls += 1
        index = int(layer.dgkv_layer_index)
        flipped = valid_before and not valid_after
        if not flipped and not (index == 0 and name in ("begin_causal_groups", "rebuild_prefix_chunk")):
            return result
        positions = metadata.positions
        record: dict[str, Any] = {
            "kernel": name,
            "layer": index,
            "slot": slot,
            "valid_before": valid_before,
            "valid_after": valid_after,
            "committed_before": committed_before,
            "committed_after": committed_after,
            "first_query_position": int(positions[0]) if positions.numel() else None,
            "query_tokens": int(positions.numel()),
            "causal": bool(metadata.causal[0].item()),
            "prefix_len_cpu": getattr(metadata, "prefix_len_cpu", None),
            "max_query_len": getattr(metadata, "max_query_len", None),
            "pending_valid_tokens": int(layer.dgkv_pending_valid_tokens[slot].item()),
        }
        if name == "rebuild_prefix_chunk":
            record["chunk_index"] = kwargs.get("chunk_index")
            record["num_chunks"] = kwargs.get("num_chunks")
            record["key_count"] = args[3].tolist()
        if flipped:
            trace.flips += 1
            record["flipped"] = True
            if name == "rebuild_prefix_chunk":
                payload, key_workspace = args[0], args[1]
                try:
                    record["diagnosis"] = _diagnose_rebuild(
                        layer, metadata, payload, key_workspace, kwargs["num_chunks"], kwargs.get("sliding_window")
                    )
                except Exception as error:  # noqa: BLE001 - keep the flip even if diagnosis fails
                    record["diagnosis_error"] = f"{type(error).__name__}: {error}"
        trace.write(record)
        return result

    return traced


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--script-commit", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output
    if output is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output = Path(os.environ["DGKV_PERSISTENT_ROOT"]) / "diagnostics" / f"quality-invalidation-{stamp}"
    output.mkdir(parents=True, exist_ok=True)
    trace = Trace(output / "trace.jsonl")
    for name in WRAPPED:
        setattr(kernels, name, _wrap(trace, name, getattr(kernels, name)))

    os.environ["DGKV_V1_TELEMETRY_PATH"] = str(output / "quality_telemetry.jsonl")
    os.environ["DGKV_V1_TELEMETRY_PROFILE"] = "0"
    os.environ["DGKV_PROFILE_COMPONENTS"] = "0"
    config = load_h100_int4_config(CONFIG)
    summary: dict[str, Any] = {
        "schema_version": 1,
        "kind": "quality_invalidation_trace",
        "formal_result": False,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "script_commit": args.script_commit,
        "script_sha256": _sha256(Path(__file__).resolve()),
        "image_reference": os.environ.get("DGKV_IMAGE_REFERENCE"),
        "source_commit": os.environ.get("DGKV_SOURCE_COMMIT"),
        "requests": [],
    }
    try:
        initialized = worker._initialize_engine(config, MODE, output)
        gsm8k_rows, _ = worker._gsm8k_rows(config)
        humaneval_rows, _ = worker._humaneval_rows(config)
        requests = [
            (f"gsm8k-{index}", worker._gsm8k_user_message(str(gsm8k_rows[index]["question"])))
            for index in (0, 1)
        ] + [("humaneval-0", worker._humaneval_user_message(str(humaneval_rows[0]["prompt"])))]
        for label, message in requests:
            trace.label = label
            flips_before = trace.flips
            request, completion, prompt_ids = worker._generate_chat_request(initialized, message, label)
            token_ids = list(getattr(completion, "token_ids", []) or [])
            entry = {
                "label": label,
                "prompt_tokens": len(prompt_ids),
                "output_tokens": len(token_ids),
                "finish_reason": getattr(completion, "finish_reason", None),
                "last_tokens": token_ids[-8:],
                "flips": trace.flips - flips_before,
            }
            print(json.dumps(entry), flush=True)
            summary["requests"].append(entry)
    except Exception as error:  # noqa: BLE001 - keep the trace written so far
        summary["error"] = f"{type(error).__name__}: {error}"
        summary["traceback"] = traceback.format_exc()[-4000:]
        print(summary["traceback"], file=sys.stderr, flush=True)
    summary["traced_calls"] = trace.calls
    summary["flips"] = trace.flips
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
