"""Measure, on the unchanged image, what rebuilding the INT4 prefix once costs.

The packed reader dequantizes and rotates every committed key once per query
tile: 64 times per global layer and step, 16 times per sliding one.  The
planned replacement rebuilds each key once per step into a bounded BF16
workspace and attends with the FlashAttention-4 kernel ``KV_BF16`` uses.  This
diagnostic answers, before any image change, whether that pays off and whether
FlashAttention-4 behaves as the design assumes.  It uses only the image's
code:

- ``materialize_prefix_dense`` stands in for the rebuild kernel: it performs
  the same dequantize, round, rotate and round per key, loading K twice;
- FlashAttention-4 attends over the rebuilt keys, whole or split into the
  planned chunks, which ``merge_attn_states`` combines;
- the packed reader is timed beside it on the same committed cache.

It also checks FlashAttention-4 on a zero-length key range, on NaN rows past
the key length, and with ``max_seqlen_k`` above the real length, and records
how long each first call takes in a fresh process.  Diagnostic only, never a
result:

    python3 bench_prefix_rebuild.py --script-commit <sha> [--output DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

# The image ships the committed-cache fixture beside its packed-reader bench.
sys.path.insert(0, "/opt/dgkv/scripts")
from bench_packed_reader import (  # noqa: E402
    CANVAS_TOKENS,
    GEOMETRY_LAYERS,
    _committed_layer,
    _time,
)

from dgkv.int4_runtime import triton_kernels  # noqa: E402
from dgkv.int4_runtime.layout import validation_prefix_window  # noqa: E402

PREFIXES = (4096, 4352, 4864)
# The planned chunk capacity: 2048 keys x 2 heads x 512 channels, the size of
# one sliding window of 1024 keys x 8 heads x 256 channels.
CHUNK_KEYS = 2048
SLIDING_WINDOW = 1024
LAYERS = {"sliding": 25, "global": 5}
# How far the scheduler's bound runs ahead of the committed prefix while a
# canvas is being denoised.
BOUND_AHEAD = CANVAS_TOKENS
# Go/no-go: projected prefix attention per step, against 36.8 ms measured for
# the packed reader in diagnostics/kernel-profile-20260921T191900Z.
GO_MAX_STEP_MS = 8.0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _median(times: list[float]) -> float:
    return statistics.median(times)


def _chunks(committed: int, bound: int, lo: int) -> list[tuple[int, int]]:
    """The planned even split: chunk count from the bound, sizes from the prefix."""
    count = math.ceil(bound / CHUNK_KEYS) if lo == 0 else 1
    total = committed - lo
    length = -(-total // count)
    return [(lo + i * length, min(committed, lo + (i + 1) * length)) for i in range(count)]


class Attention:
    """FlashAttention-4 over a rebuilt key range, as the backend calls it."""

    def __init__(self, query: torch.Tensor, window: list[int], max_seqlen_k: int) -> None:
        from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

        self.flash = flash_attn_varlen_func
        self.query = query
        self.window = window
        self.max_seqlen_k = max_seqlen_k
        self.cu_q = torch.tensor([0, query.shape[0]], dtype=torch.int32, device="cuda")
        self.cu_k = torch.zeros(2, dtype=torch.int32, device="cuda")
        self.causal = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.scale = 1.0 / math.sqrt(query.shape[-1])

    def __call__(
        self, key: torch.Tensor, value: torch.Tensor, out: torch.Tensor, max_seqlen_k: int | None = None
    ) -> torch.Tensor:
        result, lse = self.flash(
            q=self.query,
            k=key,
            v=value,
            out=out,
            cu_seqlens_q=self.cu_q,
            cu_seqlens_k=self.cu_k,
            max_seqlen_q=self.query.shape[0],
            max_seqlen_k=max_seqlen_k or self.max_seqlen_k,
            softmax_scale=self.scale,
            causal=False,
            dynamic_causal=self.causal,
            window_size=self.window,
            softcap=0.0,
            return_softmax_lse=True,
            fa_version=4,
        )
        if result.data_ptr() != out.data_ptr():
            out.copy_(result)
        return lse


def _attend_chunks(
    attention: Attention,
    workspace_k: torch.Tensor,
    workspace_v: torch.Tensor,
    key_dense: torch.Tensor,
    value_dense: torch.Tensor,
    chunks: list[tuple[int, int]],
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    lses: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attend chunk by chunk from the workspace and merge in ping-pong buffers."""
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    chunk_out, merged_a, merged_b = outputs
    lse_a, lse_b = lses
    accumulated, accumulated_lse = None, None
    for index, (begin, end) in enumerate(chunks):
        length = end - begin
        # The rebuild kernel writes each chunk to the workspace head; copying
        # from the dense reference stands in for it here.
        workspace_k[:length].copy_(key_dense[begin:end])
        workspace_v[:length].copy_(value_dense[begin:end])
        attention.cu_k[1] = length
        target = chunk_out if index else merged_a
        lse = attention(workspace_k, workspace_v, target)
        if index == 0:
            accumulated, accumulated_lse = merged_a, lse.clone()
            continue
        destination, destination_lse = (merged_b, lse_b) if accumulated is merged_a else (merged_a, lse_a)
        merge_attn_states(destination, accumulated, accumulated_lse, chunk_out, lse, destination_lse)
        accumulated, accumulated_lse = destination, destination_lse
    return accumulated, accumulated_lse


def _first_call_ms(call: Any) -> float:
    torch.cuda.synchronize()
    started = time.perf_counter()
    call()
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - started)


def _measure_prefix(
    name: str, layer_index: int, prefix: int, rng: np.random.Generator, repeats: int, warmup: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    layer, metadata, (payload, query, geometry) = _committed_layer(layer_index, prefix, rng)
    heads, head_dim = geometry.num_kv_heads, geometry.head_dim
    sliding = geometry.sliding_window is not None
    key_dense = torch.empty(prefix, heads, head_dim, dtype=torch.bfloat16, device="cuda")
    value_dense = torch.empty_like(key_dense)

    def materialize(count: int, key: torch.Tensor, value: torch.Tensor) -> None:
        triton_kernels.materialize_prefix_dense(layer, metadata, payload, key, value, prefix_len=count)

    materialize(prefix, key_dense, value_dense)
    torch.cuda.synchronize()
    if not bool(layer.dgkv_request_valid.item()):
        raise RuntimeError(f"{name} {prefix}: materialization invalidated the request")

    # Today's two readers: the packed reader and whole-prefix FlashAttention.
    legacy_out = torch.empty_like(query)
    legacy_lse = torch.empty(geometry.num_query_heads, CANVAS_TOKENS, dtype=torch.float32, device="cuda")

    def legacy() -> None:
        triton_kernels.direct_prefix_attention(
            layer,
            metadata,
            query,
            payload,
            legacy_out,
            legacy_lse,
            scale=1.0 / math.sqrt(head_dim),
            sliding_window=geometry.sliding_window,
            logits_soft_cap=0.0,
            prefix_len_cpu=prefix,
        )

    window = validation_prefix_window(SLIDING_WINDOW, CANVAS_TOKENS) if sliding else [-1, -1]
    whole = Attention(query, window, prefix)
    whole.cu_k[1] = prefix
    whole_out = torch.empty_like(query)

    def attend_whole() -> torch.Tensor:
        return whole(key_dense, value_dense, whole_out)

    whole_first_ms = _first_call_ms(attend_whole)
    whole_lse = attend_whole()

    # The planned path: rebuild the needed keys once, attend per chunk.
    lo = max(0, prefix - (SLIDING_WINDOW - 1)) if sliding else 0
    chunks = _chunks(prefix, prefix + BOUND_AHEAD, lo)
    capacity = SLIDING_WINDOW if sliding else CHUNK_KEYS
    workspace_k = torch.zeros(capacity, heads, head_dim, dtype=torch.bfloat16, device="cuda")
    workspace_v = torch.zeros_like(workspace_k)
    planned = Attention(query, window, capacity)
    outputs = (torch.empty_like(query), torch.empty_like(query), torch.empty_like(query))
    lses = (
        torch.empty(geometry.num_query_heads, CANVAS_TOKENS, dtype=torch.float32, device="cuda"),
        torch.empty(geometry.num_query_heads, CANVAS_TOKENS, dtype=torch.float32, device="cuda"),
    )

    def attend_planned() -> tuple[torch.Tensor, torch.Tensor]:
        return _attend_chunks(planned, workspace_k, workspace_v, key_dense, value_dense, chunks, outputs, lses)

    planned_first_ms = _first_call_ms(attend_planned)
    planned_out, planned_lse = attend_planned()
    torch.cuda.synchronize()
    legacy()
    torch.cuda.synchronize()
    # Compare before timing: the timing loop below reuses these buffers.  The
    # first run of this script (prefix-rebuild-20260921T212257Z) compared
    # afterwards, so its global-layer output differences are meaningless;
    # its LSE differences and every timing stand.
    differences = {
        "max_abs_diff_planned_vs_whole_fa": float((planned_out.float() - whole_out.float()).abs().max()),
        "max_abs_diff_lse_planned_vs_whole_fa": float((planned_lse - whole_lse).abs().max()),
        "max_abs_diff_legacy_vs_whole_fa": float((legacy_out.float() - whole_out.float()).abs().max()),
        "max_abs_diff_lse_legacy_vs_whole_fa": float((legacy_lse - whole_lse).abs().max()),
    }

    rebuild_keys = prefix - lo
    rebuild_k = torch.empty(rebuild_keys, heads, head_dim, dtype=torch.bfloat16, device="cuda")
    rebuild_v = torch.empty_like(rebuild_k)

    def rebuild() -> None:
        materialize(rebuild_keys, rebuild_k, rebuild_v)

    def attend_only() -> None:
        # The same attention and merge launches without the workspace copies.
        for index, (begin, end) in enumerate(chunks):
            planned.cu_k[1] = end - begin
            lse = planned(workspace_k, workspace_v, outputs[0])
            if index:
                merge_attn_states(outputs[1], outputs[2], lses[0], outputs[0], lse, lses[1])

    row = {
        "geometry": name,
        "layer": layer_index,
        "prefix_tokens": prefix,
        "scheduler_bound": prefix + BOUND_AHEAD,
        "chunks": [list(chunk) for chunk in chunks],
        "rebuilt_keys": rebuild_keys,
        "legacy_reader_ms": _median(_time(legacy, repeats, warmup)),
        "rebuild_proxy_ms": _median(_time(rebuild, repeats, warmup)),
        "attention_and_merges_ms": _median(_time(attend_only, repeats, warmup)),
        "whole_prefix_fa_ms": _median(_time(attend_whole, repeats, warmup)),
        "first_call_ms": {"whole_prefix_fa": whole_first_ms, "planned_path": planned_first_ms},
        **differences,
    }
    row["planned_ms"] = row["rebuild_proxy_ms"] + row["attention_and_merges_ms"]
    print(json.dumps(row), flush=True)
    checks = _fa4_edge_checks(planned, workspace_k, workspace_v, query, capacity) if prefix == PREFIXES[0] else {}
    return row, checks


def _geometry_rows(
    name: str, layer_index: int, rng: np.random.Generator, repeats: int, warmup: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    checks: dict[str, Any] = {}
    for prefix in PREFIXES:
        row, prefix_checks = _measure_prefix(name, layer_index, prefix, rng, repeats, warmup)
        rows.append(row)
        checks.update(prefix_checks)
        torch.cuda.empty_cache()
    return rows, checks


def _fa4_edge_checks(
    attention: Attention,
    workspace_k: torch.Tensor,
    workspace_v: torch.Tensor,
    query: torch.Tensor,
    capacity: int,
) -> dict[str, Any]:
    """What FlashAttention-4 does at the edges the design depends on."""
    checks: dict[str, Any] = {}
    out = torch.full_like(query, float("nan"))
    attention.cu_k[1] = 0
    lse = attention(workspace_k, workspace_v, out)
    torch.cuda.synchronize()
    checks["zero_length"] = {
        "output_all_finite": bool(torch.isfinite(out).all()),
        "output_max_abs": float(out.float().nan_to_num(nan=float("inf")).abs().max()),
        "lse_values": sorted({str(value) for value in lse.flatten().tolist()})[:4],
    }

    length = capacity * 2 // 3 + 1
    attention.cu_k[1] = length
    clean_out = torch.empty_like(query)
    workspace_k[length:].zero_()
    workspace_v[length:].zero_()
    clean_lse = attention(workspace_k, workspace_v, clean_out)
    poisoned_k = workspace_k.clone()
    poisoned_v = workspace_v.clone()
    poisoned_k[length:] = float("nan")
    poisoned_v[length:] = float("nan")
    poisoned_out = torch.empty_like(query)
    poisoned_lse = attention(poisoned_k, poisoned_v, poisoned_out)
    exact_out = torch.empty_like(query)
    exact_lse = attention(workspace_k[:length], workspace_v[:length], exact_out, max_seqlen_k=length)
    torch.cuda.synchronize()
    checks["nan_rows_past_length"] = {
        "length": length,
        "output_all_finite": bool(torch.isfinite(poisoned_out).all()),
        "bitwise_equal_to_zeroed": bool(torch.equal(poisoned_out, clean_out))
        and bool(torch.equal(poisoned_lse, clean_lse)),
    }
    checks["max_seqlen_k_above_length"] = {
        "length": length,
        "max_seqlen_k": attention.max_seqlen_k,
        "bitwise_equal_to_exact": bool(torch.equal(exact_out, clean_out))
        and bool(torch.equal(exact_lse, clean_lse)),
    }
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--script-commit", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) != (9, 0):
        print("the prefix-rebuild benchmark needs one sm_90 H100", file=sys.stderr)
        return 2
    output = args.output
    if output is None:
        root = os.environ.get("DGKV_PERSISTENT_ROOT")
        if not root:
            print("pass --output or set DGKV_PERSISTENT_ROOT", file=sys.stderr)
            return 2
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output = Path(root) / "diagnostics" / f"prefix-rebuild-{stamp}"
    output.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    checks: dict[str, Any] = {}
    for name, layer_index in GEOMETRY_LAYERS.items():
        geometry_rows, geometry_checks = _geometry_rows(name, layer_index, rng, args.repeats, args.warmup)
        rows.extend(geometry_rows)
        checks[name] = geometry_checks

    projection = {}
    for prefix in PREFIXES:
        by_name = {row["geometry"]: row for row in rows if row["prefix_tokens"] == prefix}
        projection[str(prefix)] = {
            key: sum(LAYERS[name] * by_name[name][key] for name in LAYERS)
            for key in ("legacy_reader_ms", "planned_ms", "rebuild_proxy_ms", "attention_and_merges_ms")
        }
    worst = max(entry["planned_ms"] for entry in projection.values())
    report = {
        "schema_version": 1,
        "kind": "prefix_rebuild_benchmark",
        "formal_result": False,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "script_commit": args.script_commit,
        "script_sha256": _sha256(Path(__file__).resolve()),
        "image_reference": os.environ.get("DGKV_IMAGE_REFERENCE"),
        "source_commit": os.environ.get("DGKV_SOURCE_COMMIT"),
        "gpu": torch.cuda.get_device_name(0),
        "chunk_keys": CHUNK_KEYS,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "rows": rows,
        "fa4_edge_checks": checks,
        "projected_step_ms": projection,
        "go": {"max_planned_step_ms": worst, "threshold_ms": GO_MAX_STEP_MS, "passed": worst <= GO_MAX_STEP_MS},
    }
    destination = output / "prefix_rebuild_benchmark.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"projected_step_ms": projection, "go": report["go"], "fa4_edge_checks": checks}, indent=2))
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
