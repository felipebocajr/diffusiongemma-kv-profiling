"""Find out, on the unchanged image, why a poisoned prefix row left FA4 finite.

Stage 03 of smoke run ``h100-fp8-int4-smoke-20260922T020328062992Z`` failed
with ``invalid signed nibble left the prefix attention finite``: the rebuild
kernel invalidated the request and counted the invalid code, yet
FlashAttention-4 over the rebuilt workspace returned finite values.  This
diagnostic separates the possible causes before any image change, using only
the image's code:

1. the stage-03 nibble case exactly: the workspace is read back, then attended
   with FA4's default split count and with one split;
2. a planted-NaN matrix at production shapes -- K only, V only, both, and a
   finite K with a NaN V -- before and after the merge with a current-canvas
   result;
3. how many rows a placement fault poisons, repeated, because the kernel
   reloads a flag that another thread stored;
4. which prefix-call arguments make FA4 compile a new kernel, and how long a
   compile takes.

It also copies the image's FA4 split, softmax and combine sources beside the
report.  Diagnostic only, never a result:

    python3 probe_prefix_fail_closed.py --script-commit <sha> [--output DIR]
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import inspect
import json
import math
import os
import shutil
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dgkv.int4_runtime import gpu_validation as gate
from dgkv.int4_runtime.config import load_h100_int4_config
from dgkv.int4_runtime.layout import (
    diffusion_gemma_layer_geometry,
    prefix_chunk_count,
    prefix_rebuild_rows,
    validation_prefix_window,
)
from dgkv.int4_runtime.prefix_attention import PrefixWorkspace, allocate_prefix_workspace
from dgkv.int4_runtime.triton_kernels import rebuild_prefix_chunk

CONFIG = Path("/opt/dgkv/configs/h100_fp8_int4.yaml")
LAYERS = {"sliding": 14, "global": 29}
CANVAS_TOKENS = 256
# The poison encodings the fix could choose between.
PLANTS = ("clean", "k_nan", "v_nan", "both_nan", "k_zero_v_nan")
RACE_TRIALS = 20
FA4_SOURCES = ("interface.py", "softmax.py", "flash_fwd_combine.py", "flash_fwd.py", "mask.py")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _elapsed_ms(call: Callable[[], Any]) -> float:
    torch.cuda.synchronize()
    started = time.perf_counter()
    call()
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - started)


def _fa4_compile_cache() -> tuple[str | None, dict[Any, Any] | None]:
    """FA4's per-process compile cache, if the vendored interface keeps one."""
    for name, module in list(sys.modules.items()):
        if not name.endswith("cute.interface"):
            continue
        forward = getattr(module, "_flash_attn_fwd", None)
        cache = getattr(forward, "compile_cache", None)
        if isinstance(cache, dict):
            return name, cache
    return None, None


def _copy_fa4_sources(output: Path) -> dict[str, Any]:
    """Copy FA4's split heuristic, softmax finalize and combine next to the report."""
    for name, module in list(sys.modules.items()):
        if name.endswith("cute.interface") and getattr(module, "__file__", None):
            root = Path(module.__file__).parent
            destination = output / "fa4_sources"
            destination.mkdir(exist_ok=True)
            copied = []
            for source in FA4_SOURCES:
                path = root / source
                if path.is_file():
                    shutil.copy2(path, destination / source)
                    copied.append(source)
            return {"module": name, "directory": str(root), "copied": copied}
    return {"module": None, "copied": []}


class Flash:
    """The backend's FA4 prefix call, with an optional forced split count."""

    def __init__(self) -> None:
        from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

        self.function = flash_attn_varlen_func
        self.signature = str(inspect.signature(flash_attn_varlen_func))
        self.accepts_num_splits = "num_splits" in inspect.signature(flash_attn_varlen_func).parameters
        self.causal = torch.zeros(1, dtype=torch.int32, device="cuda")

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_count: torch.Tensor,
        *,
        max_seqlen_k: int,
        window: list[int],
        num_splits: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = torch.empty_like(query)
        arguments: dict[str, Any] = {
            "q": query,
            "k": key,
            "v": value,
            "out": output,
            "cu_seqlens_q": torch.tensor([0, query.shape[0]], dtype=torch.int32, device="cuda"),
            "cu_seqlens_k": key_count,
            "max_seqlen_q": int(query.shape[0]),
            "max_seqlen_k": max_seqlen_k,
            "softmax_scale": 1.0 / math.sqrt(query.shape[-1]),
            "causal": False,
            "dynamic_causal": self.causal,
            "window_size": window,
            "softcap": 0.0,
            "return_softmax_lse": True,
            "fa_version": 4,
        }
        if num_splits is not None:
            arguments["num_splits"] = num_splits
        result, lse = self.function(**arguments)
        if result.data_ptr() != output.data_ptr():
            output.copy_(result)
        return output, lse


def _finiteness(output: torch.Tensor, lse: torch.Tensor, group_heads: int) -> dict[str, Any]:
    """Where an attention result is not finite, by query head and KV group."""
    bad = ~torch.isfinite(output.float()).all(dim=-1)  # [tokens, query heads]
    per_head = bad.sum(dim=0).tolist()
    lse = lse.float()
    return {
        "nonfinite_output_elements": int((~torch.isfinite(output.float())).sum()),
        "nonfinite_token_heads": int(bad.sum()),
        "nonfinite_token_heads_by_query_head": per_head,
        "nonfinite_query_heads_in_kv_group_0": int(sum(per_head[:group_heads])),
        "lse_neg_inf": int((lse == float("-inf")).sum()),
        "lse_nan": int(torch.isnan(lse).sum()),
        "lse_finite": int(torch.isfinite(lse).sum()),
    }


def _rebuild(
    layer: Any, metadata: Any, payload: Any, workspace: PrefixWorkspace, geometry: Any, *, num_chunks: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    rows = prefix_rebuild_rows(geometry.sliding_window)
    key, value = workspace.views(rows, geometry.num_kv_heads, geometry.head_dim)
    rebuild_prefix_chunk(
        layer,
        metadata,
        payload,
        key,
        value,
        workspace.key_count,
        chunk_index=0,
        num_chunks=num_chunks,
        sliding_window=geometry.sliding_window,
    )
    torch.cuda.synchronize()
    return key, value, rows


def _nan_rows(tensor: torch.Tensor, count: int) -> list[list[int]]:
    """``[row, head]`` pairs of the first ``count`` rows holding any NaN."""
    rows = torch.isnan(tensor[:count].float()).any(dim=-1).nonzero().tolist()
    return rows[:64]


def _compile_triggers(flash: Flash, workspace: PrefixWorkspace) -> list[dict[str, Any]]:
    """Which prefix-call arguments compile a new FA4 kernel, in a fresh process.

    Queries are views of a fused QKV buffer, with the strides vLLM's projection
    output hands the backend.  ``window`` is the validation window for the
    call's own query length, as the backend computes it.
    """
    records = []
    module, cache = _fa4_compile_cache()
    for name, layer_index in LAYERS.items():
        geometry = diffusion_gemma_layer_geometry(layer_index)
        rows = prefix_rebuild_rows(geometry.sliding_window)
        key, value = workspace.views(rows, geometry.num_kv_heads, geometry.head_dim)
        key.zero_()
        value.zero_()
        fused = (geometry.num_query_heads + 2 * geometry.num_kv_heads) * geometry.head_dim
        # (query tokens, key rows attended, max_seqlen_k): a short first
        # forward, the canvas primer, a real canvas chunk, a validation
        # reference sized to its prefix, one query, and the canvas again.
        calls = [
            (16, 0, rows),
            (CANVAS_TOKENS, 0, rows),
            (CANVAS_TOKENS, 300, rows),
            (CANVAS_TOKENS, 300, 300),
            (1, 17, rows),
            (CANVAS_TOKENS, 300, rows),
        ]
        for tokens, keys, max_seqlen_k in calls:
            qkv = torch.randn(tokens, fused, dtype=torch.bfloat16, device="cuda")
            query = qkv[:, : geometry.num_query_heads * geometry.head_dim].view(
                tokens, geometry.num_query_heads, geometry.head_dim
            )
            key_count = torch.tensor([0, keys], dtype=torch.int32, device="cuda")
            window = validation_prefix_window(geometry.sliding_window, tokens)
            before = set(cache) if cache is not None else set()
            elapsed = _elapsed_ms(
                functools.partial(flash, query, key, value, key_count, max_seqlen_k=max_seqlen_k, window=window)
            )
            added = [repr(entry)[:600] for entry in (set(cache) - before)] if cache is not None else None
            record = {
                "geometry": name,
                "query_tokens": tokens,
                "query_strides": list(query.stride()),
                "keys": keys,
                "max_seqlen_k": max_seqlen_k,
                "window": window,
                "elapsed_ms": elapsed,
                "compiled_new_kernel": bool(added) if added is not None else elapsed > 1000.0,
                "new_cache_keys": added,
            }
            print(json.dumps(record), flush=True)
            records.append(record)
    return [{"compile_cache_module": module}, *records]


def _nibble_case(config: Any, workspace: PrefixWorkspace, flash: Flash) -> dict[str, Any]:
    """The stage-03 ``invalid_nibble_fault`` case, instrumented."""
    geometry = diffusion_gemma_layer_geometry(14)
    group = geometry.num_query_heads // geometry.num_kv_heads
    report: dict[str, Any] = {}

    # First exactly as the gate runs it.
    layer, metadata, payload, query = gate._direct_fixture_without_shadow(torch, config)
    payload[0, 0, 0, 0, 0] = 8
    gate_output = gate._run_rebuilt_prefix(torch, layer, metadata, payload, query, workspace, prefix_len_cpu=17)
    torch.cuda.synchronize()
    report["gate_reproduction"] = {
        "request_valid": bool(layer.dgkv_request_valid.item()),
        "invalid_nibble_codes": int(layer.dgkv_runtime_counters[9].item()),
        "output": None if gate_output is None else _finiteness(gate_output[0], gate_output[1], group),
    }

    # Then step by step: what the rebuild wrote, and what FA4 makes of it.
    layer, metadata, payload, query = gate._direct_fixture_without_shadow(torch, config)
    payload[0, 0, 0, 0, 0] = 8
    metadata.prefix_len_cpu = 17
    metadata.max_query_len = int(query.shape[0])
    key, value, rows = _rebuild(layer, metadata, payload, workspace, geometry, num_chunks=1)
    count = int(workspace.key_count[1].item())
    report["rebuild"] = {
        "key_count": workspace.key_count.tolist(),
        "request_valid": bool(layer.dgkv_request_valid.item()),
        "invalid_nibble_codes": int(layer.dgkv_runtime_counters[9].item()),
        "nan_key_rows_heads": _nan_rows(key, count),
        "nan_value_rows_heads": _nan_rows(value, count),
    }
    window = validation_prefix_window(geometry.sliding_window, int(query.shape[0]))
    attention = {}
    for label, splits in (("default_splits", None), ("one_split", 1)):
        if splits is not None and not flash.accepts_num_splits:
            attention[label] = {"skipped": "flash_attn_varlen_func has no num_splits parameter"}
            continue
        try:
            output, lse = flash(query, key, value, workspace.key_count, max_seqlen_k=rows, window=window, num_splits=splits)
            torch.cuda.synchronize()
            attention[label] = _finiteness(output, lse, group)
        except Exception as error:  # noqa: BLE001 - the probe records what FA4 refuses
            attention[label] = {"error": f"{type(error).__name__}: {error}"[:400]}
    report["attention"] = attention
    return report


def _plant_matrix(config: Any, workspace: PrefixWorkspace, flash: Flash, rng: np.random.Generator) -> list[dict[str, Any]]:
    """Plant a NaN in one in-range key row and see what reaches the output."""
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    rows_out = []
    for name, layer_index in LAYERS.items():
        geometry = diffusion_gemma_layer_geometry(layer_index)
        group = geometry.num_query_heads // geometry.num_kv_heads
        lengths = (17, 300, 1500) if geometry.sliding_window else (17, 300, 2048)
        for length in lengths:
            for queries in (1, CANVAS_TOKENS):
                layer, metadata, payload, query, _ = gate._committed_fixture(
                    torch, config, layer_index=layer_index, length=length, queries=queries, rng=rng
                )
                chunks = prefix_chunk_count(length, geometry.sliding_window)
                key, value, rows = _rebuild(layer, metadata, payload, workspace, geometry, num_chunks=chunks)
                count = int(workspace.key_count[1].item())
                clean_key = key[:count].clone()
                clean_value = value[:count].clone()
                window = validation_prefix_window(geometry.sliding_window, queries)
                current = torch.randn_like(query)
                current_lse = (torch.randn(geometry.num_query_heads, queries, device="cuda") + 4.0).float()
                # The newest key, like the gate's corrupted token, and one in the middle.
                for plant_row in sorted({count - 1, count // 2}):
                    for plant in PLANTS:
                        key[:count].copy_(clean_key)
                        value[:count].copy_(clean_value)
                        if plant in ("k_nan", "both_nan"):
                            key[plant_row, 0] = float("nan")
                        if plant in ("v_nan", "both_nan", "k_zero_v_nan"):
                            value[plant_row, 0] = float("nan")
                        if plant == "k_zero_v_nan":
                            key[plant_row, 0] = 0.0
                        for label, splits in (("default_splits", None), ("one_split", 1)):
                            if splits is not None and not flash.accepts_num_splits:
                                continue
                            record: dict[str, Any] = {
                                "geometry": name,
                                "prefix_tokens": length,
                                "attended_keys": count,
                                "queries": queries,
                                "plant_row": plant_row,
                                "plant": plant,
                                "splits": label,
                            }
                            try:
                                output, lse = flash(
                                    query, key, value, workspace.key_count, max_seqlen_k=rows, window=window, num_splits=splits
                                )
                                merged = torch.empty_like(query)
                                merge_attn_states(merged, output, lse, current, current_lse)
                                torch.cuda.synchronize()
                                record["attention"] = _finiteness(output, lse, group)
                                record["after_current_merge_nonfinite"] = int((~torch.isfinite(merged.float())).sum())
                            except Exception as error:  # noqa: BLE001
                                record["error"] = f"{type(error).__name__}: {error}"[:400]
                            print(json.dumps(record), flush=True)
                            rows_out.append(record)
                if flash.accepts_num_splits:
                    # A clean input that differs bitwise between the default and
                    # one split shows that the default split the keys.
                    key[:count].copy_(clean_key)
                    value[:count].copy_(clean_value)
                    default, _ = flash(query, key, value, workspace.key_count, max_seqlen_k=rows, window=window)
                    single, _ = flash(query, key, value, workspace.key_count, max_seqlen_k=rows, window=window, num_splits=1)
                    torch.cuda.synchronize()
                    rows_out.append(
                        {
                            "geometry": name,
                            "prefix_tokens": length,
                            "queries": queries,
                            "default_bitwise_equals_one_split": bool(torch.equal(default, single)),
                        }
                    )
                torch.cuda.empty_cache()
    return rows_out


def _placement_race(config: Any, workspace: PrefixWorkspace, rng: np.random.Generator) -> dict[str, Any]:
    """How many active rows a placement fault poisons, trial after trial."""
    report: dict[str, Any] = {}
    for name, layer_index in LAYERS.items():
        geometry = diffusion_gemma_layer_geometry(layer_index)
        layer, metadata, payload, _, _ = gate._committed_fixture(
            torch, config, layer_index=layer_index, length=300, queries=8, rng=rng
        )
        metadata.positions = torch.arange(301, 309, dtype=torch.int64, device="cuda")
        trials = []
        for _ in range(RACE_TRIALS):
            layer.dgkv_request_valid.fill_(1)
            workspace.key.fill_(1.0)
            workspace.value.fill_(1.0)
            key, value, _ = _rebuild(layer, metadata, payload, workspace, geometry, num_chunks=1)
            count = int(workspace.key_count[1].item())
            poisoned_key = torch.isnan(key[:count].float()).all(dim=-1)
            poisoned_value = torch.isnan(value[:count].float()).all(dim=-1)
            trials.append(
                {
                    "request_valid": bool(layer.dgkv_request_valid.item()),
                    "active_row_heads": count * geometry.num_kv_heads,
                    "poisoned_key_row_heads": int(poisoned_key.sum()),
                    "poisoned_value_row_heads": int(poisoned_value.sum()),
                }
            )
        report[name] = trials
        print(json.dumps({"placement_race": name, "trials": trials[:3]}), flush=True)

    # Too few chunks for the committed keys: what key count reaches FA4.
    geometry = diffusion_gemma_layer_geometry(LAYERS["global"])
    layer, metadata, payload, _, _ = gate._committed_fixture(
        torch, config, layer_index=LAYERS["global"], length=3000, queries=8, rng=rng
    )
    _rebuild(layer, metadata, payload, workspace, geometry, num_chunks=1)
    report["too_few_chunks"] = {
        "committed": 3000,
        "workspace_rows": prefix_rebuild_rows(geometry.sliding_window),
        "key_count": workspace.key_count.tolist(),
        "request_valid": bool(layer.dgkv_request_valid.item()),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--script-commit", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) != (9, 0):
        print("the fail-closed probe needs one sm_90 H100", file=sys.stderr)
        return 2
    output = args.output
    if output is None:
        root = os.environ.get("DGKV_PERSISTENT_ROOT")
        if not root:
            print("pass --output or set DGKV_PERSISTENT_ROOT", file=sys.stderr)
            return 2
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output = Path(root) / "diagnostics" / f"prefix-fail-closed-{stamp}"
    output.mkdir(parents=True, exist_ok=True)

    config = load_h100_int4_config(CONFIG)
    workspace = allocate_prefix_workspace(torch, "cuda", torch.bfloat16)
    flash = Flash()
    rng = np.random.default_rng(config.seed + 91)
    report: dict[str, Any] = {
        "schema_version": 1,
        "kind": "prefix_fail_closed_probe",
        "formal_result": False,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "script_commit": args.script_commit,
        "script_sha256": _sha256(Path(__file__).resolve()),
        "image_reference": os.environ.get("DGKV_IMAGE_REFERENCE"),
        "source_commit": os.environ.get("DGKV_SOURCE_COMMIT"),
        "gpu": torch.cuda.get_device_name(0),
        "flash_signature": flash.signature,
        "flash_accepts_num_splits": flash.accepts_num_splits,
    }
    # Compile triggers first, while FA4's compile cache is still empty.
    sections: list[tuple[str, Callable[[], Any]]] = [
        ("compile_triggers", lambda: _compile_triggers(flash, workspace)),
        ("nibble_case", lambda: _nibble_case(config, workspace, flash)),
        ("plant_matrix", lambda: _plant_matrix(config, workspace, flash, rng)),
        ("placement_race", lambda: _placement_race(config, workspace, rng)),
    ]
    for name, section in sections:
        try:
            report[name] = section()
        except Exception as error:  # noqa: BLE001 - keep every section that ran
            report[name] = {"error": f"{type(error).__name__}: {error}"[:800]}
            print(f"section {name} failed: {error}", file=sys.stderr, flush=True)
    report["fa4_sources"] = _copy_fa4_sources(output)
    destination = output / "prefix_fail_closed_probe.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"nibble_case": report.get("nibble_case")}, indent=2))
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
