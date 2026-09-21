"""Time the packed INT4 reader on the H100 without loading the model.

For each attention geometry this commits a prompt-sized prefix with the real
writer, laid out as vLLM lays out the paged cache, then times
``direct_prefix_attention`` for one 256-token canvas with CUDA events.  It
runs the pinned launch configuration and a grid of alternatives, and records
what the compiler gave each: ``n_regs`` and ``n_spills`` (local memory in
4-byte words), which ``scripts/audit_triton_kernel_resources.py`` predicts
offline for the pinned one.

It is a tuning diagnostic, never a result: the reported per-layer times come
from the profile stage of a full run.  Run it inside the H100 image:

    python3 /opt/dgkv/scripts/bench_packed_reader.py [--quick] [--output DIR]

The JSON goes to ``--output`` or, by default, to a new
``$DGKV_PERSISTENT_ROOT/diagnostics/packed-reader-<UTC time>/`` directory.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import itertools
import json
import os
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from dgkv.int4_runtime import triton_kernels
from dgkv.int4_runtime.gpu_validation import _bf16_normal, _layer_state, _rope_cache, _to_bf16
from dgkv.int4_runtime.layout import diffusion_gemma_layer_geometry

MAX_MODEL_LEN = 5120
BLOCK_SIZE = 16
CANVAS_TOKENS = 256
PREFIXES = (4096, 4864)
GEOMETRY_LAYERS = {"sliding": 14, "global": 29}
# Gemma 4's RoPE table length; it only bounds position loads, and matching it
# compiles the same reader variant the engine uses.
MAX_POSITION = 262_144
GRID = {"block_n": (16, 32, 64), "num_warps": (4, 8), "maxnreg": (None, 255)}


def _committed_layer(layer_index: int, prefix: int, rng: np.random.Generator) -> tuple[Any, Any, Any]:
    """Commit ``prefix`` tokens of one geometry through the real writer."""
    geometry = diffusion_gemma_layer_geometry(layer_index)
    layer = _layer_state(
        torch,
        layer_index=29,
        length=MAX_MODEL_LEN,
        num_kv_heads=geometry.num_kv_heads,
        head_dim=geometry.head_dim,
    )
    rope = torch.zeros(MAX_POSITION, geometry.head_dim, dtype=torch.bfloat16, device="cuda")
    rope[: MAX_MODEL_LEN + CANVAS_TOKENS] = torch.from_numpy(
        _rope_cache(MAX_MODEL_LEN + CANVAS_TOKENS, geometry.head_dim)
    ).to(device="cuda", dtype=torch.bfloat16)
    layer.dgkv_rope_cos_sin_cache = rope
    num_blocks = MAX_MODEL_LEN // BLOCK_SIZE
    # vLLM stores each page as [block, kind, token, head, pair] behind the
    # logical (kind, block, ...) view: DGKVInt4Backend.get_kv_cache_stride_order.
    payload = torch.zeros(
        num_blocks,
        2,
        BLOCK_SIZE,
        geometry.num_kv_heads,
        geometry.head_dim // 2,
        dtype=torch.uint8,
        device="cuda",
    ).permute(1, 0, 2, 3, 4)
    pages = rng.permutation(num_blocks).astype(np.int32)
    logical = np.arange(prefix, dtype=np.int64)
    metadata = SimpleNamespace(
        causal=torch.ones(1, dtype=torch.bool, device="cuda"),
        positions=torch.arange(prefix, dtype=torch.int64, device="cuda"),
        slot_mapping=torch.from_numpy(
            pages[logical // BLOCK_SIZE].astype(np.int64) * BLOCK_SIZE + logical % BLOCK_SIZE
        ).cuda(),
        block_table=torch.from_numpy(pages.reshape(1, -1)).cuda(),
    )
    shape = (prefix, geometry.num_kv_heads, geometry.head_dim)
    layer.dgkv_pending_valid_tokens.fill_(prefix)
    triton_kernels.begin_causal_groups(layer, metadata, prefix)
    layer.dgkv_layer_write_mask.fill_((1 << 29) - 1)
    triton_kernels.quantize_store_groups(
        layer,
        metadata,
        _to_bf16(torch, _bf16_normal(rng, shape)),
        _to_bf16(torch, _bf16_normal(rng, shape)),
        payload,
    )
    torch.cuda.synchronize()
    if not bool(layer.dgkv_request_valid.item()) or int(layer.dgkv_committed_tokens.item()) != prefix:
        raise RuntimeError(f"layer {layer_index}: the writer did not commit {prefix} tokens")
    metadata.positions = torch.arange(prefix, prefix + CANVAS_TOKENS, dtype=torch.int64, device="cuda")
    query = _to_bf16(
        torch, _bf16_normal(rng, (CANVAS_TOKENS, geometry.num_query_heads, geometry.head_dim))
    )
    return layer, metadata, (payload, query, geometry)


def _time(launch: Any, repeats: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        launch()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    for start, end in zip(starts, ends, strict=True):
        start.record()
        launch()
        end.record()
    torch.cuda.synchronize()
    return sorted(start.elapsed_time(end) for start, end in zip(starts, ends, strict=True))


def _configurations(quick: bool) -> list[dict[str, Any] | None]:
    """``None`` is the pinned launch; the rest override it."""
    if quick:
        return [None]
    grid = [
        dict(zip(GRID, values, strict=True))
        for values in itertools.product(*GRID.values())
    ]
    return [None, *grid]


def _read(
    handles: list[Any],
    layer: Any,
    metadata: Any,
    query: Any,
    payload: Any,
    output: Any,
    lse: Any,
    sliding_window: int | None,
    prefix: int,
) -> None:
    handles.append(
        triton_kernels.direct_prefix_attention(
            layer,
            metadata,
            query,
            payload,
            output,
            lse,
            scale=1.0,
            sliding_window=sliding_window,
            logits_soft_cap=0.0,
            prefix_len_cpu=prefix,
        )
    )


def _benchmark_prefix(
    geometry_name: str,
    layer_index: int,
    prefix: int,
    rng: np.random.Generator,
    configurations: list[dict[str, Any] | None],
    repeats: int,
    warmup: int,
) -> list[dict[str, Any]]:
    pinned_launch = triton_kernels.direct_reader_launch
    layer, metadata, (payload, query, geometry) = _committed_layer(layer_index, prefix, rng)
    group_heads = geometry.num_query_heads // geometry.num_kv_heads
    rows = []
    reference = None
    for override in configurations:
        launch_config = pinned_launch(geometry.head_dim, group_heads)
        if override is not None:
            launch_config = dataclasses.replace(launch_config, **override)
        output = torch.empty_like(query)
        lse = torch.empty(geometry.num_query_heads, CANVAS_TOKENS, dtype=torch.float32, device="cuda")
        handles: list[Any] = []
        read = functools.partial(
            _read, handles, layer, metadata, query, payload, output, lse, geometry.sliding_window, prefix
        )
        triton_kernels.direct_reader_launch = lambda head_dim, group_heads, config=launch_config: config
        try:
            times = _time(read, repeats, warmup)
        finally:
            triton_kernels.direct_reader_launch = pinned_launch
        if not bool(layer.dgkv_request_valid.item()):
            raise RuntimeError(f"{geometry_name} {override}: the reader invalidated the request")
        if reference is None:
            reference = output.float()
        row = {
            "geometry": geometry_name,
            "layer": layer_index,
            "prefix_tokens": prefix,
            "pinned": override is None,
            **dataclasses.asdict(launch_config),
            "median_ms": statistics.median(times),
            "p10_ms": times[len(times) // 10],
            "p90_ms": times[(len(times) * 9) // 10],
            "n_regs": getattr(handles[-1], "n_regs", None),
            "n_spills": getattr(handles[-1], "n_spills", None),
            "max_abs_diff_vs_pinned": float((output.float() - reference).abs().max()),
        }
        rows.append(row)
        print(
            f"{geometry_name:7s} prefix={prefix} pinned={row['pinned']!s:5s} "
            f"block_n={row['block_n']:>2} warps={row['num_warps']} maxnreg={row['maxnreg']!s:4s} "
            f"regs={row['n_regs']} spill_words={row['n_spills']} "
            f"median={row['median_ms']:.3f} ms p90={row['p90_ms']:.3f} ms",
            flush=True,
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--quick", action="store_true", help="time the pinned configuration only")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) != (9, 0):
        print("the packed-reader benchmark needs one sm_90 H100", file=sys.stderr)
        return 2
    output = args.output
    if output is None:
        root = os.environ.get("DGKV_PERSISTENT_ROOT")
        if not root:
            print("pass --output or set DGKV_PERSISTENT_ROOT", file=sys.stderr)
            return 2
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output = Path(root) / "diagnostics" / f"packed-reader-{stamp}"
    output.mkdir(parents=True, exist_ok=True)

    import triton

    rng = np.random.default_rng(42)
    rows = []
    for geometry_name, layer_index in GEOMETRY_LAYERS.items():
        for prefix in PREFIXES:
            rows.extend(
                _benchmark_prefix(
                    geometry_name,
                    layer_index,
                    prefix,
                    rng,
                    _configurations(args.quick),
                    args.repeats,
                    args.warmup,
                )
            )
            torch.cuda.empty_cache()

    report = {
        "schema_version": 1,
        "kind": "packed_reader_benchmark",
        "formal_result": False,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__),
        "triton_version": triton.__version__,
        "canvas_tokens": CANVAS_TOKENS,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "rows": rows,
    }
    destination = output / "packed_reader_benchmark.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
