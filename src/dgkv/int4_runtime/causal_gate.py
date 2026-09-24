"""The FlashAttention-4 per-request causal gate both caches depend on.

DiffusionGemma switches every request between causal attention (the prompt
prefill and each canvas commit) and bidirectional attention (each denoise step)
with one GPU flag, which FlashAttention-4 reads as ``dynamic_causal``.  The
pinned vLLM passed that flag in kernel modes that never read it: the
non-causal mode in the global layers (vllm#46659) and the local mode in the
sliding layers (flash-attention#154).  Both caches therefore attended
bidirectionally on every causal pass.  The earlier gates could not see it: they
read committed prefixes, whose keys all precede every query, where the flag
changes nothing.

This gate runs FA4 with the arguments each cache passes, under both flag
values, against the NumPy oracle.  Every case must also discriminate: its
output must violate the oracle computed with the flag flipped, so the gate
would have failed on the unfixed image.  It also checks that the installed
sources carry each fix.  No throughput or quality number stands without it.

Before the cases it runs INT4_CANVAS256's prefix read with the workspace's own
flag, as the engine does.  FA4 caches each compiled kernel under a key that
omits the flag's dtype, and in a sliding layer the prefix read and the
current-token attention share that key, so every flag in one process must be
int32.  The first fixed image left the prefix flag bool; the engine refused its
first current-token call while this gate, whose cases ran alone, passed.

Everything but :func:`run_causal_gate` imports without a GPU.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dgkv.int4_runtime.layout import (
    current_attention_mask,
    diffusion_gemma_layer_geometry,
    validation_prefix_window,
)
from dgkv.int4_runtime.prefix_attention import allocate_prefix_workspace, flash_prefix_attention
from dgkv.int4_runtime.reference import dense_attention, round_to_bfloat16

# One sliding and one global layer: the two kernel modes the flag must reach.
CAUSAL_GATE_LAYERS = (14, 29)
CANVAS_TOKENS = 256
# Prefix tokens ahead of the canvas in the paged cache.  2,000 plus the canvas
# spans many KV tiles and exceeds the 1,024-token sliding window.
PAGED_PREFIXES = (0, 700, 2000)
# The pinned ``runtime.block_size``.
PAGE_SIZE = 16
# The eager backend lets FA4 choose its split count; CUDA graphs fix it at
# vLLM's ``flash_attn_max_num_splits_for_cuda_graph``.
EAGER_NUM_SPLITS = 0
GRAPH_NUM_SPLITS = 32
SEED = 20260924
# The one dtype every per-request flag in the process may have.
FLAG_DTYPE = "torch.int32"

# The fixes the image must carry, each with a fragment only its fixed source has.
IMAGE_FIXES = (
    ("vllm#46659", "v1/attention/backends/flash_attn.py", "causal = not has_window"),
    ("vllm#51994", "v1/attention/backends/flash_attn.py", "Per-request causal tensor must be int32"),
    ("vllm#51994", "model_executor/models/diffusion_gemma.py", "self._causal_buf[:actual_num_reqs].copy_("),
    ("vllm b136cc2", "model_executor/models/diffusion_gemma.py", 'self.gen_config["stability_threshold"] + 1'),
    ("flash-attention#154", "vllm_flash_attn/cute/mask.py", "causal_row_limit_top"),
)


class CausalGateError(RuntimeError):
    """Raised when the gate cannot run or its evidence is malformed."""


@dataclass(frozen=True)
class CausalCase:
    """One FA4 call: a layer, the path that makes it, and the flag it carries.

    ``current`` is ``INT4_CANVAS256``'s current-token attention, whose keys are
    the canvas itself.  ``paged`` is ``KV_BF16``'s attention over the paged
    cache, which holds the prefix and then the canvas.
    """

    layer_index: int
    form: str
    prefix_tokens: int
    causal: bool
    num_splits: int

    @property
    def key_tokens(self) -> int:
        return self.prefix_tokens + CANVAS_TOKENS


def causal_gate_cases() -> tuple[CausalCase, ...]:
    """Every argument set both caches pass, under both flag values."""
    cases = []
    for layer_index in CAUSAL_GATE_LAYERS:
        for causal in (True, False):
            cases.append(CausalCase(layer_index, "current", 0, causal, EAGER_NUM_SPLITS))
            for prefix in PAGED_PREFIXES:
                for splits in (EAGER_NUM_SPLITS, GRAPH_NUM_SPLITS):
                    cases.append(CausalCase(layer_index, "paged", prefix, causal, splits))
    return tuple(cases)


def case_inputs(case: CausalCase, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Bf16-representable Q for the canvas, and K and V for every key."""
    geometry = diffusion_gemma_layer_geometry(case.layer_index)

    def draw(tokens: int, heads: int) -> np.ndarray:
        values = rng.normal(size=(tokens, heads, geometry.head_dim)).astype(np.float32)
        return round_to_bfloat16(values)

    return {
        "query": draw(CANVAS_TOKENS, geometry.num_query_heads),
        "key": draw(case.key_tokens, geometry.num_kv_heads),
        "value": draw(case.key_tokens, geometry.num_kv_heads),
    }


def oracle(case: CausalCase, inputs: dict[str, np.ndarray], *, causal: bool) -> tuple[np.ndarray, np.ndarray]:
    """Dense attention at original positions, with FA's causal and window rules."""
    geometry = diffusion_gemma_layer_geometry(case.layer_index)
    return dense_attention(
        inputs["query"],
        inputs["key"],
        inputs["value"],
        query_positions=np.arange(case.prefix_tokens, case.key_tokens, dtype=np.int32),
        key_positions=np.arange(case.key_tokens, dtype=np.int32),
        scale=1.0 / math.sqrt(geometry.head_dim),
        sliding_window=geometry.sliding_window,
        causal=causal,
    )


def judge(
    actual: np.ndarray,
    expected: np.ndarray,
    flipped: np.ndarray,
    *,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    """Compare with the oracle, and prove the flag decided the output.

    A case passes when every element is within tolerance of the oracle for its
    flag and some element is outside tolerance of the oracle with the flag
    flipped: a kernel that ignored the flag would match one of the two for
    both flag values, and so fail one of them.
    """
    error = np.abs(actual - expected)
    tolerance = atol + rtol * np.abs(expected)
    flipped_error = np.abs(actual - flipped)
    flipped_tolerance = atol + rtol * np.abs(flipped)
    violations = int((error > tolerance).sum())
    flipped_violations = int((flipped_error > flipped_tolerance).sum())
    nonfinite = int((~np.isfinite(actual)).sum())
    return {
        "elements": int(actual.size),
        "max_abs_error": float(error.max()),
        "max_tolerance_ratio": float((error / tolerance).max()),
        "violations": violations,
        "nonfinite": nonfinite,
        "flipped_flag_violations": flipped_violations,
        "passed": violations == 0 and nonfinite == 0 and flipped_violations > 0,
    }


def paged_block_table(key_tokens: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Logical-to-physical pages for one request, deliberately out of order.

    Returns the ``[1, pages]`` table and the number of physical pages, which
    leaves unused pages between them as a real cache does.
    """
    pages = -(-key_tokens // PAGE_SIZE)
    physical_pages = pages + 3
    table = rng.permutation(physical_pages)[:pages].astype(np.int32)
    return table[None, :], physical_pages


def image_evidence(package_root: Path) -> dict[str, Any]:
    """Check that the installed vLLM sources carry every fix."""
    fixes = []
    for fix, relative, fragment in IMAGE_FIXES:
        path = package_root / relative
        present = path.is_file() and fragment in path.read_text(encoding="utf-8")
        fixes.append({"fix": fix, "file": relative, "fragment": fragment, "present": present})
    return {"package_root": str(package_root), "fixes": fixes, "passed": all(item["present"] for item in fixes)}


def prefix_priming_verdict(flag_dtype: str, layers: list[dict[str, Any]]) -> dict[str, Any]:
    """The prefix read ran in every gate layer, with an int32 flag."""
    return {
        "flag_dtype": flag_dtype,
        "layers": layers,
        "passed": flag_dtype == FLAG_DTYPE
        and len(layers) == len(CAUSAL_GATE_LAYERS)
        and all("error" not in layer for layer in layers),
    }


def summarize(
    image: dict[str, Any],
    prefix: dict[str, Any],
    cases: list[dict[str, Any]],
    *,
    rtol: float,
    atol: float,
    lse_max: float,
) -> dict[str, Any]:
    """The gate's verdict and its evidence."""
    if len(cases) != len(causal_gate_cases()):
        raise CausalGateError(f"{len(cases)} case results for {len(causal_gate_cases())} cases")
    return {
        "schema_version": 2,
        "kind": "fa4_dynamic_causal_gate",
        "tolerances": {"rtol": rtol, "atol": atol, "lse_max_abs_error": lse_max},
        "image": image,
        "prefix_priming": prefix,
        "cases": cases,
        "failed_cases": sum(not case["passed"] for case in cases),
        "max_tolerance_ratio": max(case["max_tolerance_ratio"] for case in cases),
        "min_flipped_flag_violations": min(case["flipped_flag_violations"] for case in cases),
        "passed": image["passed"] and prefix["passed"] and all(case["passed"] for case in cases),
    }


def _prime_prefix_path(torch: Any, flash: Any, rng: np.random.Generator) -> dict[str, Any]:
    """Run INT4_CANVAS256's prefix read in each gate layer, as the engine does first.

    Its kernels then sit in FA4's compile cache when the cases run, so a flag
    whose dtype differs from the cases' makes the sliding layer's current case
    fail as the engine did.  Numerics of this read are the INT4 gate's.
    """
    workspace = allocate_prefix_workspace(torch, "cuda", torch.bfloat16)
    prefix_tokens = PAGED_PREFIXES[-1]

    def draw(tokens: int, heads: int, head_dim: int) -> Any:
        values = rng.normal(size=(tokens, heads, head_dim)).astype(np.float32)
        return torch.from_numpy(values).cuda().to(torch.bfloat16)

    layers = []
    for layer_index in CAUSAL_GATE_LAYERS:
        geometry = diffusion_gemma_layer_geometry(layer_index)
        window = validation_prefix_window(geometry.sliding_window, CANVAS_TOKENS)
        try:
            query = draw(CANVAS_TOKENS, geometry.num_query_heads, geometry.head_dim)
            flash_prefix_attention(
                flash,
                query,
                draw(prefix_tokens, geometry.num_kv_heads, geometry.head_dim),
                draw(prefix_tokens, geometry.num_kv_heads, geometry.head_dim),
                cu_seqlens_q=torch.tensor([0, CANVAS_TOKENS], dtype=torch.int32, device="cuda"),
                cu_seqlens_k=torch.tensor([0, prefix_tokens], dtype=torch.int32, device="cuda"),
                max_seqlen_q=CANVAS_TOKENS,
                max_seqlen_k=prefix_tokens,
                window=window,
                output=torch.empty_like(query),
                softmax_scale=1.0 / math.sqrt(geometry.head_dim),
                softcap=0.0,
                prefix_causal=workspace.prefix_causal,
            )
            torch.cuda.synchronize()
            layers.append({"layer_index": layer_index, "window": window})
        except Exception as error:
            layers.append({"layer_index": layer_index, "window": window, "error": f"{type(error).__name__}: {error}"})
    return prefix_priming_verdict(str(workspace.prefix_causal.dtype), layers)


def _run_case(torch: Any, flash: Any, case: CausalCase, rng: np.random.Generator, config: Any) -> dict[str, Any]:
    geometry = diffusion_gemma_layer_geometry(case.layer_index)
    inputs = case_inputs(case, rng)
    expected, expected_lse = oracle(case, inputs, causal=case.causal)
    flipped, _ = oracle(case, inputs, causal=not case.causal)
    # The rule both the patched vLLM backend and INT4_CANVAS256 apply.
    causal, window = current_attention_mask(geometry.sliding_window)

    def to_gpu(values: np.ndarray) -> Any:
        return torch.from_numpy(np.ascontiguousarray(values)).cuda().to(torch.bfloat16)

    query = to_gpu(inputs["query"])
    key = to_gpu(inputs["key"])
    value = to_gpu(inputs["value"])
    # The model's flag: an int32 buffer, never a cast copy.
    flag = torch.tensor([int(case.causal)], dtype=torch.int32, device="cuda")
    cu_seqlens_q = torch.tensor([0, CANVAS_TOKENS], dtype=torch.int32, device="cuda")
    output = torch.empty_like(query)
    lse = None
    if case.form == "current":
        # DGKVInt4Impl._current_attention's call.
        result, lse = flash(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_q,
            max_seqlen_q=CANVAS_TOKENS,
            max_seqlen_k=CANVAS_TOKENS,
            softmax_scale=1.0 / math.sqrt(geometry.head_dim),
            causal=causal,
            dynamic_causal=flag,
            window_size=window,
            softcap=0.0,
            return_softmax_lse=True,
            fa_version=4,
        )
        if result.data_ptr() != output.data_ptr():
            output.copy_(result)
    else:
        # FlashAttentionImpl.forward's call over the paged cache.
        table, physical_pages = paged_block_table(case.key_tokens, rng)
        pages = table.shape[1]
        cache_shape = (physical_pages, PAGE_SIZE, geometry.num_kv_heads, geometry.head_dim)
        key_cache = torch.zeros(cache_shape, dtype=torch.bfloat16, device="cuda")
        value_cache = torch.zeros(cache_shape, dtype=torch.bfloat16, device="cuda")
        physical = torch.from_numpy(table[0].astype(np.int64)).cuda()
        padded = torch.zeros(
            (pages * PAGE_SIZE, geometry.num_kv_heads, geometry.head_dim), dtype=torch.bfloat16, device="cuda"
        )
        padded[: case.key_tokens] = key
        key_cache[physical] = padded.view(pages, PAGE_SIZE, geometry.num_kv_heads, geometry.head_dim)
        padded.zero_()
        padded[: case.key_tokens] = value
        value_cache[physical] = padded.view(pages, PAGE_SIZE, geometry.num_kv_heads, geometry.head_dim)
        flash(
            q=query,
            k=key_cache,
            v=value_cache,
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=CANVAS_TOKENS,
            seqused_k=torch.tensor([case.key_tokens], dtype=torch.int32, device="cuda"),
            max_seqlen_k=case.key_tokens,
            softmax_scale=1.0 / math.sqrt(geometry.head_dim),
            causal=causal,
            window_size=window,
            block_table=torch.from_numpy(table).cuda(),
            softcap=0.0,
            fa_version=4,
            dynamic_causal=flag,
            num_splits=case.num_splits,
        )
    torch.cuda.synchronize()
    actual = output.float().cpu().numpy()
    verdict = judge(
        actual,
        expected,
        flipped,
        rtol=config.direct_attention_rtol,
        atol=config.direct_attention_atol,
    )
    if lse is not None:
        actual_lse = lse.float().cpu().numpy().T
        lse_error = float(np.max(np.abs(actual_lse - expected_lse)))
        verdict["lse_max_abs_error"] = lse_error
        verdict["passed"] = verdict["passed"] and lse_error <= config.lse_max_abs_error
    return {**asdict(case), "fa4_causal": causal, "window": window, **verdict}


def run_causal_gate(config: Any) -> dict[str, Any]:
    """Run every case on the H100 and check the installed sources.

    ``config`` supplies the direct-attention tolerances the other H100 gates
    use.  The result carries ``passed``; the caller records it before acting.
    """
    import torch
    import vllm
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

    if not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) != (9, 0):
        raise CausalGateError("the causal gate requires one sm_90 H100: dynamic_causal is FA4 on Hopper only")
    image = image_evidence(Path(vllm.__file__).resolve().parent)
    rng = np.random.default_rng(SEED)
    prefix = _prime_prefix_path(torch, flash_attn_varlen_func, rng)
    cases = []
    for case in causal_gate_cases():
        try:
            cases.append(_run_case(torch, flash_attn_varlen_func, case, rng, config))
        except Exception as error:
            # A kernel that refuses a call both caches make fails that case,
            # and the evidence keeps the reason.
            cases.append(
                {
                    **asdict(case),
                    "error": f"{type(error).__name__}: {error}",
                    "max_tolerance_ratio": float("inf"),
                    "flipped_flag_violations": 0,
                    "passed": False,
                }
            )
    result = summarize(
        image,
        prefix,
        cases,
        rtol=config.direct_attention_rtol,
        atol=config.direct_attention_atol,
        lse_max=config.lse_max_abs_error,
    )
    result["gpu"] = torch.cuda.get_device_name(0)
    return result
