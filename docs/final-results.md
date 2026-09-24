# Final results: persistent INT4 KV cache for DiffusionGemma on one H100

This is the research's result. Every number below comes from committed scripts run on
a hash-addressed image, and the artifacts were retrieved with verified checksums. The
figures are those rendered by the scripts named in [Reproduce](#reproduce).
[`h100-fp8-int4-run-status.md`](h100-fp8-int4-run-status.md) records how the
experiment got here, including every earlier run and every defect found on the way.

## Summary

- **Memory.** `INT4_CANVAS256` stores the persistent KV cache in **3.94× less memory**
  than the native BF16 cache at every capacity from 1K to 128K tokens.
- **Quality.** Thinking-mode GSM8K and HumanEval show **no statistically detectable
  accuracy change**. GSM8K is 96.4% against 97.0% (−0.7 pp, McNemar p = 0.11) and
  HumanEval is 95.7% against 98.2% (−2.4 pp, p = 0.29), both paired on the same
  examples.
- **Speed.** Both caches run eager, and there an INT4 denoising forward takes
  **1.47× as long** as a BF16 one: 55.40 ms against 37.74 ms at a 4,096-token prompt.
  - The GPU work differs by only 1.16× (18.3 ms against 15.8 ms of kernels per step).
    The rest is host launch overhead, which INT4's extra kernels multiply.
  - In vLLM's default CUDA-graph mode, BF16 runs 2.52× faster than eager. The INT4
    backend cannot yet be captured in a graph.
- **Reproducing the model card.** With the per-request causal flag honored,
  DiffusionGemma reproduces the technical report's Table 4 (Think column) on these
  two benchmarks in tokens per forward and denoising steps. On GSM8K, TPF is 23.14
  against 23.2 and DNS is 9.72 against 9.1.
- **A defect in the attention path.** The pinned vLLM's FlashAttention-4 path ignored
  that flag. Before the fix, every prefill and canvas commit ran bidirectionally, and
  the model needed 2.5× more denoising steps. The fix combines three upstream changes,
  checked by a kernel-level gate. It is the main engineering finding
  ([below](#the-causal-flag-defect)).

## Question

The question is whether a discrete diffusion language model's persistent (committed)
KV cache can be stored as 4-bit integers, grouped by the model's own 256-token
generation canvas. Does that cut cache memory by close to 4× without a detectable
quality loss, and what does it cost in throughput on Hopper?

## System

| | |
|---|---|
| Model | `google/diffusiongemma-26B-A4B-it` (MoE, 30 layers: 25 sliding-window with window 1,024 and head dim 256, 5 global with head dim 512) |
| Weights executed | `RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic` @ `3b3dae4`, FP8 W8A8 dynamic |
| Activations | bfloat16, the model's native precision |
| Runtime | vLLM 0.24.0 @ `ee0da84`, with six project patches and one FlashAttention-4 overlay; FA4 attention; Triton MoE |
| GPU | 1× NVIDIA H100 80GB HBM3 (sm_90), RunPod |
| Image / commit | `sha256:cd33681c…f755` / `b52bc3e` (scripts), profile script `298ba59` |
| Engine | batch 1, `max_model_len` 9,216, no prefix caching, no chunked prefill |

`INT4_CANVAS256` (design in [`h100-fp8-int4-architecture.md`](h100-fp8-int4-architecture.md)):

- **Format.** Symmetric signed INT4 in [−7, 7], two values per byte. Per-channel F16
  scales for each group, KV head, and tensor. A group is one 256-token canvas; prompt
  groups are contiguous chunks of at most 256 tokens.
- **Keys.** Normalized K is quantized before RoPE, and RoPE is re-applied at the
  original positions on read, bit-identical to vLLM's rotation.
- **Lifecycle.** Groups go FREE → WRITING → COMMITTED, and committed groups are
  immutable. Only causal prefill and canvas-commit passes write the persistent cache.
  The active canvas's denoiser K/V is transient.
- **Read path.**
  - Every denoising step rebuilds the committed prefix once from packed INT4 into a
    fixed 8 MiB BF16 workspace.
  - FA4 attends the prefix chunk by chunk, and attends the current canvas in a
    separate call.
  - The partial results are merged by log-sum-exp.
  - There is no dense mirror, no fallback, and no host synchronization.

## Protocol of the final run

- **Benchmarks.** GSM8K test (1,319) and HumanEval (164), complete, pass@1.
  - Thinking on (`enable_thinking=True`), seed 42, up to 8,192 output tokens.
  - The answer is the text after the model's last channel marker. A thought that
    never closes counts as no answer.
- **Configurations.** Each pair differs in one factor:
  1. `KV_BF16` in vLLM's default mode (torch.compile and CUDA graphs);
  2. `KV_BF16` eager;
  3. `INT4_CANVAS256` eager.

  All three use FA4 attention and vLLM's Triton MoE kernel.
- **Forward time (t_fwd).** Median over 5 repetitions, after 1 warm-up, of the
  per-forward time on a pinned 4,096-token PG-19 prompt with 2,048 forced output
  tokens.
- **Metrics, as in the technical report's Table 4.**
  - TPF: tokens per forward, counting only committed canvases.
  - TPS = TPF / t_fwd of the same configuration.
  - DNS: denoising steps per canvas.
  - E2E: per-sample time excluding the prefill.
- **Gates.** No number stands unless both gates pass.
  - The FA4 causal gate.
  - The INT4 reader-parity gate at the longest context used.
  - A step guard also stops any execution whose first 32 examples average more than
    16 denoising steps per full canvas.
- **Statistics.** Accuracy changes are paired on the same examples: exact McNemar
  test and paired bootstrap 95% CI.

## Results

Run `final-run-20260924T161316Z`, 2026-09-24, all five executions complete.

### Table 4 layout (averages per sample)

| Configuration | Benchmark | Accuracy | TPF | TPS | DNS | Forwards | Tokens | E2E (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `KV_BF16`, default mode | GSM8K | 96.8% | 23.14 | 1,546 | 9.72 | 44.2 | 916 | 0.63 |
| `KV_BF16`, eager | GSM8K | 97.0% | 23.16 | 614 | 9.70 | 42.6 | 897 | 1.68 |
| `INT4_CANVAS256`, eager | GSM8K | 96.4% | 22.53 | 407 | 10.00 | 47.2 | 947 | 2.96 |
| Technical report, Think | GSM8K | 96.3% | 23.2 | 1,866.2 | 9.1 | 43.4 | 883 | 0.47 |
| `KV_BF16`, default mode | HumanEval | 97.6% | 24.77 | 1,655 | 9.27 | 58.6 | 1,325 | 0.82 |
| `KV_BF16`, eager | HumanEval | 98.2% | 25.04 | 663 | 9.18 | 54.9 | 1,284 | 2.14 |
| `INT4_CANVAS256`, eager | HumanEval | 95.7% | 23.91 | 432 | 9.70 | 65.6 | 1,384 | 4.01 |
| Technical report, Think | HumanEval | 94.5% | 23.0 | 1,838.2 | 9.4 | 55.6 | 1,174 | 0.64 |

### Forward time and throughput

| Configuration | t_fwd (ms) | Range (ms) | TPS GSM8K | TPS HumanEval |
|---|---:|---:|---:|---:|
| `KV_BF16`, default mode | 14.97 | 14.92–15.32 | 1,546 | 1,655 |
| `KV_BF16`, eager | 37.74 | 37.41–38.22 | 614 | 663 |
| `INT4_CANVAS256`, eager | 55.40 | 55.19–55.43 | 407 | 432 |

- **INT4 against BF16, both eager:** an INT4 forward takes 1.47× as long.
- **Default mode against eager, for `KV_BF16`:** 2.52× faster.
- **Comparison with the report:** its t_fwd is 13.56 ms, timed with 1,024 output
  tokens; this run times 2,048.
- **The TPS gap to the report comes from step time, not TPF.** The default mode's
  t_fwd is 1.10× the report's, and its TPF matches the report's.

### Paired comparisons (same examples)

| Comparison | Benchmark | Accuracy change | 95% CI | McNemar p | E2E after / before |
|---|---|---:|---:|---:|---:|
| `KV_BF16` → `INT4_CANVAS256` (both eager) | GSM8K | −0.7 pp | [−1.4, +0.1] | 0.108 | 1.76× |
| `KV_BF16` → `INT4_CANVAS256` (both eager) | HumanEval | −2.4 pp | [−6.1, +0.6] | 0.289 | 1.87× |
| eager → default mode (both `KV_BF16`) | GSM8K | −0.2 pp | [−0.9, +0.5] | 0.648 | 0.37× |
| eager → default mode (both `KV_BF16`) | HumanEval | −0.6 pp | [−3.0, +1.2] | 1.000 | 0.38× |

- **Conclusion from these tests:** no detectable quality loss. This is not a claim of
  equivalence, because no equivalence margin was pre-registered.
- **Where INT4 generates more:** it takes more forwards and tokens (47.2 against 42.6
  forwards on GSM8K). That is why its E2E ratio (1.76×) is above its t_fwd ratio
  (1.47×).

### Thinking

| Configuration | Benchmark | Thought never closed | At 8,192 tokens | Thinking tokens | Answer tokens |
|---|---|---:|---:|---:|---:|
| `KV_BF16`, default mode | GSM8K | 2 | 2 | 632 | 273 |
| `KV_BF16`, eager | GSM8K | 1 | 1 | 619 | 272 |
| `INT4_CANVAS256`, eager | GSM8K | 5 | 5 | 648 | 272 |
| `KV_BF16`, default mode | HumanEval | 0 | 0 | 1,082 | 242 |
| `KV_BF16`, eager | HumanEval | 0 | 0 | 1,042 | 241 |
| `INT4_CANVAS256`, eager | HumanEval | 0 | 0 | 1,141 | 244 |

### Memory

Capacity-only KV reservation, in exact logical bytes, from the formal run of
2026-09-22. Thinking and the attention fix do not change it.

| Token capacity | `KV_BF16` | `INT4_CANVAS256` | Ratio |
|---:|---:|---:|---:|
| 1,024 | 0.231 GB | 0.059 GB | 3.938× |
| 16,384 | 3.691 GB | 0.937 GB | 3.938× |
| 65,536 | 14.764 GB | 3.749 GB | 3.938× |
| 131,072 | 29.528 GB | 7.498 GB | 3.938× |

- **The shortfall from 4×** is the F16 scales.
- **The fixed 8 MiB staging workspace** is reported separately, as overhead that does
  not grow with context.

### Where the time goes: kernel profile

These are GPU kernel milliseconds per 256-token denoising step at a ~4,096-token
prefix, with both caches eager and the Triton MoE kernel. The profile ran on the same
pod right after the final run (`diagnostics/kernel-profile-20260924T161316Z`).

| Component | `KV_BF16` | `INT4_CANVAS256` | Report |
|---|---:|---:|---:|
| MoE experts | 6.73 | 6.67 | 4.66 |
| Attention (backend, RoPE, cache writes) | 2.29 | 4.76 | 1.84 |
| Sampling (incl. lm_head) | 2.78 | 2.83 | 3.06 |
| Shared expert | 0.97 | 0.96 | 1.12 |
| Attention output projection | 0.60 | 0.60 | 1.06 |
| FFN norm + route | 0.89 | 0.89 | 0.64 |
| Other | 0.43 | 0.49 | 0.25 |
| **Kernel total** | **15.80** | **18.31** | **12.63** |
| Unprofiled step (CUDA events) | 36.70 | 56.36 | |
| GPU idle between launches | 57% | 68% | |

- **Attention is the only component that differs between the caches.** INT4 adds
  2.47 ms per step. Its attention kernels:
  - quantize-and-store, 0.86 ms;
  - the prefix rebuild, 0.56 ms;
  - three FA4 kernel variants, 0.79, 0.50 and 0.32 ms, over the prefix chunks and
    the canvas. In `KV_BF16`, two variants total 1.87 ms.
- **The wall-clock step is dominated by host launch overhead in eager mode.** This is
  why CUDA graphs speed BF16 up 2.52×. The same capture would matter more for INT4,
  which launches more kernels per layer.

### Validity

- **FA4 causal gate.**
  - FA4 matched the causal-mask oracle in all 28 cases (worst element 0.16× its
    tolerance). The cases cover both caches' calls, layers 14 (sliding) and 29
    (global), both flag values, and split counts 0 and 32.
  - Every case violated the flipped-flag oracle, in at least 56,321 elements.
  - The INT4 prefix read ran first with its own int32 flag.
  - The installed sources carry every fix.
- **INT4 reader-parity gate.** 5,120 generated tokens after the 4,096-token prompt.
  The timed reader matched the materialized reference in 29,430 prefix comparisons
  over 30 layers (worst element 1.77× tolerance, LSE error 7.6e-6).
- **Numerics, formal run.** RoPE is bit-identical, the LSE max error is 7.63e-6, and
  111 of 5.21e9 elements are past tolerance.
- **Other checks.**
  - INT4 request-contract violations: 0 on GSM8K, 0 on HumanEval.
  - The engine logs confirm the Triton MoE kernel in all three configurations.
  - Step guard: 10.5 (default mode), 11.7 (INT4), and 11.3 (BF16 eager) denoising
    steps per full canvas.
  - Default mode and eager agree within 0.2% in DNS and TPF. This shows that CUDA
    graphs read the live causal flag.

## The causal-flag defect

DiffusionGemma switches each request between causal attention (the prompt prefill
and each canvas commit) and bidirectional attention (each denoising step). It does so
with one per-request GPU flag, which FlashAttention-4 reads as `dynamic_causal`. The
pinned vLLM `ee0da84` passed that flag in kernel modes that never read it.

| Fix | Defect | Where |
|---|---|---|
| vllm#46659 | Global layers called FA4 with `causal=False`, whose windowless mode ignores the flag | `flash_attn.py`; `layout.current_attention_mask` for INT4 |
| flash-attention#154 | FA4's local (sliding-window) mask ignored the flag | FA4 overlay on FA `803020a8` |
| vllm#51994 | A bool flag was cast to a fresh tensor per build, so a FULL CUDA graph froze it | `diffusion_gemma.py`, `flash_attn.py`; every flag in the process is int32 |
| vLLM b136cc2 | Adaptive stopping never compared consecutive argmaxes (Algorithm 1, line 18) | `diffusion_gemma.py` |

**How it was found.**

1. The first final run (2026-09-23, now labelled pre-fix) measured GSM8K TPF 10.3 and
   DNS 23.7 in `KV_BF16` eager, against the report's 23.2 and 9.1.
2. A diagnostic reran the same configuration with vLLM's Triton attention backend,
   which applies the flag. It covered every fourth GSM8K example and every second
   HumanEval task.
3. TPF rose from 10.32 to 24.52 and DNS fell from 23.65 to 9.19, with accuracy
   unchanged.
4. The fixed FA4 path reproduces Triton on the same examples:
   - GSM8K: DNS 9.68 against 9.19, TPF 23.14 against 24.52;
   - HumanEval: DNS 9.20 against 8.61.

   The residual +0.5 DNS is expected, because the restored argmax check can only add
   steps.

**A second defect, found by the first fixed image.**

- That image passed the causal gate but failed INT4 validation at engine warm-up.
- The INT4 prefix read still passed a bool flag, while the canvas flag had become
  int32.
- FA4 keys its compiled-kernel cache without the flag's dtype. In a sliding layer, the
  two calls share a key, so the second call reused the other dtype's kernel and was
  refused.
- Every flag is now int32. The causal gate runs the prefix read first, as the engine
  does, so it would have caught this.

**What the defect did and did not affect.**

- **Affected:** every earlier TPF, TPS, and DNS in this repository was measured with
  the defect.
- **Unaffected:**
  - memory;
  - the numerical parity of the INT4 reader, which reads committed prefixes whose keys
    all precede every query;
  - the INT4-against-BF16 pairing, because both caches had the same defect.

## Other runtime findings

- **FA4 silently drops NaN keys.**
  - FA4 finalizes a split whose softmax sum is NaN as LSE = −∞ and gives it zero
    weight, so NaN in K vanishes from the output. NaN in V always propagates.
  - Fail-closed poisoning of an invalid INT4 row must therefore travel in V: zero K,
    NaN V.
- **A discarded post-EOS step.**
  - With asynchronous scheduling, vLLM runs one denoising step past a canvas that
    ended at EOS and discards it.
  - TPF must leave it out: the report's Σ N_k counts committed canvases only.
  - This run excluded 1,483 such steps per configuration.
- **Register spilling in the first INT4 reader.** A reader that dequantized each key
  once per query tile spilled registers, and INT4 was 5.4× slower. Rebuilding the
  prefix once per step into the fixed workspace brought INT4 attention from 39.4 to
  4.75 ms per step.
- **Hidden host synchronizations.** Indexing GPU tensors with 0-dim GPU indices
  caused 90 host syncs per step. They were removed.

## Limitations

- **One seed, one run per configuration, one GPU.** Throughput is a median of 5
  forwards-timing repetitions, and quality is a single pass.
- **Two of the report's seven benchmarks,** GSM8K and HumanEval, with thinking on.
- **INT4 under CUDA graphs is unmeasured.** The INT4 prefix chunk loop is planned on
  the host, so a captured graph would replay the capture's chunk count. The
  deployment-relevant comparison, graphs against graphs, remains open.
- **Long context is measured only as capacity.** Memory is measured to 128K tokens;
  quality and throughput go no further than a 4,096-token prompt plus 8,192 generated
  tokens.
- **The executed checkpoint is RedHat's FP8 conversion.** Its equivalence to the
  report's model was desk-checked, not demonstrated. Absolute TPS is therefore not
  directly comparable to the report's; TPF and DNS are.
- **HF's rectangular sliding window during denoising is not reproduced.** vllm#49202
  is an open PR for Triton only. This affects both caches alike.
- **No ablations,** by design: the group size is fixed at 256, and there is no
  post-RoPE, per-token, or vLLM built-in INT4 comparison.
- **INT4 needs more forwards and tokens than BF16,** and INT4 generation is not
  bit-reproducible across processes. The cause is not isolated.

## Reproduce

The commands are in [`CLAUDE.md`](../CLAUDE.md). The artifacts are local to the
repository owner, under `artifacts/h100-fp8-int4/`:

| Artifact | Path |
|---|---|
| Final run (this document) | `final/final-run-20260924T161316Z` |
| Kernel profile | `diagnostics/kernel-profile-20260924T161316Z` |
| Pre-fix final run (evidence) | `final/final-run-20260923T131239Z` |
| Triton attention diagnostic (evidence) | `diagnostics/attention-causality-20260924T081326Z` |
| Formal run: memory, numerics, INT4 gates | `formal/2026-09-22_formal-run_PASSED` |

```bash
uv run python scripts/report_final_run.py artifacts/h100-fp8-int4/final/final-run-20260924T161316Z \
  --formal-root artifacts/h100-fp8-int4/formal/2026-09-22_formal-run_PASSED --markdown report.md
uv run python scripts/report_attention_diagnostic.py \
  artifacts/h100-fp8-int4/diagnostics/attention-causality-20260924T081326Z \
  --final-root artifacts/h100-fp8-int4/final/final-run-20260924T161316Z
uv run python -m dgkv.int4_runtime.kernel_profile \
  artifacts/h100-fp8-int4/diagnostics/kernel-profile-20260924T161316Z --markdown profile.md
```
