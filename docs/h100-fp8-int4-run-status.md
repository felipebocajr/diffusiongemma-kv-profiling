# H100 FP8 INT4 — run status

Operational state of the experiment. `AGENTS.md` holds the invariants and
`CLAUDE.md` the commands and architecture; this file holds what is true *right
now* and what to do next. Update it when the state changes.
[`final-results.md`](final-results.md) holds the research's results; this file
holds how they came about.

Last updated: 2026-09-24. **The experiment is complete.** The fixed final run
`final-run-20260924T161316Z` (image `cd33681c…`, commit `b52bc3e`) passed both
gates and reproduces the technical report's TPF and DNS. It is the result, in
[`final-results.md`](final-results.md). The formal `--all` run on image
`19345fd1…` (commit `a7e5689`) still stands for memory, numerics, and the INT4
gates. Every TPF, TPS, and DNS measured before the causal-flag fix, formal and
final, is not the model's.

Superseded local artifacts were moved on 2026-09-24 to
`../diffusiongemma-kv-profiling-results-backup/2026-09-24_repo-closeout/`, with
their original paths. These are the smoke runs, the 2026-09-16..19 failed
attempts, the raw pod exports, the volume snapshot, and the first fixed-image
attempt. Paths below that point into `artifacts/h100-fp8-int4/smoke/`,
`failed-early-runs/`, `archive/`, or `final/final-run-20260924T150427Z/` now
resolve there.

## Final run, fixed: complete and accepted (2026-09-24)

Root `final-run-20260924T161316Z`, image `cd33681c…`, scripts `b52bc3e`. Pod
`icl6dm2v9z3gv4`, started 14:40 and stopped 17:31 São Paulo time (about 2 h 51 min, US$ 9.87 of balance),
with `SHA256SUMS` verified. The kernel profile ran on the same pod afterwards, from
script `298ba59`, in `diagnostics/kernel-profile-20260924T161316Z`.

- **Gates.**
  - `attention-gate`: 28/28 cases, worst 0.16× tolerance, prefix flag
    `torch.int32`.
  - `int4-validate`: 29,430 prefix comparisons over 30 layers, worst 1.77×
    tolerance.
  - Step guard: 10.5, 11.7, and 11.3 steps per full canvas.
- **Results.**

  | | GSM8K | HumanEval |
  |---|---|---|
  | Accuracy (`KV_BF16` default / eager / `INT4_CANVAS256`) | 96.8 / 97.0 / 96.4% | 97.6 / 98.2 / 95.7% |
  | TPF (same order) | 23.14 / 23.16 / 22.53 | 24.77 / 25.04 / 23.91 |
  | DNS (same order) | 9.72 / 9.70 / 10.00 | 9.27 / 9.18 / 9.70 |

  - t_fwd: 14.97 / 37.74 / 55.40 ms.
  - Report, Think: GSM8K TPF 23.2, DNS 9.1; HumanEval TPF 23.0, DNS 9.4.
- **Acceptance.**
  - Against the Triton diagnostic on the same examples, DNS is +0.49 on GSM8K and
    +0.59 on HumanEval, inside the +1.5 bound.
  - Default mode and eager agree within 0.2%.
  - INT4 against BF16 eager is not significant: −0.7 pp (p = 0.11) on GSM8K and
    −2.4 pp (p = 0.29) on HumanEval.
- **Kernel profile, eager, Triton MoE.**
  - Kernel ms per step: `KV_BF16` 15.80, INT4 18.31.
  - The whole difference is attention: 2.29 against 4.76 ms.
  - Unprofiled steps take 36.70 and 56.36 ms, so the GPU idles 57% and 68% of the
    time.
- **Pod note.** The first start of each new image pulled for about 6–15 min. On
  one host, the first start then failed every `container create` ("exit status
  1") until the pod was stopped; the next start on the same host worked.

## First fixed image on the H100: `int4-validate` failed at warmup (2026-09-24)

Root `final-run-20260924T150427Z` on image `afd1562a…` (commit `d03da5d`),
pod `icl6dm2v9z3gv4`, fetched with `SHA256SUMS` verified to
`artifacts/h100-fp8-int4/final/`.

- **`attention-gate` passed**: 28 cases, 0 failed, worst 0.19x tolerance; every
  case violated the flipped-flag oracle by 56,703 to 1,585,859 elements; every
  fix present. FA4 now honors the flag in both layer kinds.
- **`int4-validate` failed** at the engine's warmup forward, before any example:
  `ValueError: Mismatched Tensor on argument #10 … mDynamicCausal … expected dtype=bool`.
- **Cause:** `PrefixWorkspace.prefix_causal` was still bool, while the canvas
  flag had become int32. FA4 caches each compiled kernel under a key that omits
  the flag's dtype. In a sliding layer, the prefix read (`causal=False`, a
  window) and the current-token attention (`causal=False`, a window) share that
  key, so the second call reused the bool-compiled kernel and was refused. The
  image before the fix used bool for both and never collided.
- **Why the gate passed:** each case ran alone with an int32 flag; nothing ran
  the prefix read in the same process first, as the engine does.
- **Fix (in the tree):** the prefix flag, and the diagnostics' flags, are int32.
  The gate runs INT4's prefix read with the workspace's own flag in both gate
  layers before its cases, records the flag's dtype, and fails unless it is
  int32; the report refuses a gate without that step.
- **Pod note:** the first start pulled the new image (about 15 min) and then
  failed every `container create` ("exit status 1") while RunPod retried and
  billed; about US$ 0.85. The image config equals the previous one's; the
  second start on the same host worked.

## The fix: patch 0006, the FA4 overlay, and the causal gate (2026-09-24, in the tree)

Four upstream fixes, applied to both caches:

| Fix | What was wrong | Where |
|---|---|---|
| vllm#46659 | Global layers called FA4 with `causal=False`, a mode that never reads `dynamic_causal` | `flash_attn.py`, and `layout.current_attention_mask` for INT4 |
| flash-attention#154 | FA4's local (sliding-window) mask ignored `dynamic_causal` | `patches/flash-attention/0001`, applied to FA `803020a8` |
| vllm#51994 (open PR) | A bool `_causal_buf` was cast to a new tensor per build, so a FULL CUDA graph froze the flag | `diffusion_gemma.py`, `flash_attn.py`; `DGKVInt4MetadataBuilder` refuses non-int32 |
| vLLM b136cc2 | Adaptive stopping never compared consecutive argmaxes (Algorithm 1, line 18) | `diffusion_gemma.py` |

- **Not in the pinned FA4 sources:** flash-attention#154 is 2 commits after `803020a8`. The only other commit in between, #150, is a compile-only API.
- **The pinned SM90 kernel's causal mode already honors the flag**, in both its block range and its mask. The global layers needed only vLLM's argument change.
- **The vLLM 0.24.0 wheel matches the pin.** Read by HTTP range from PyPI: its `flash_attn.py` and `diffusion_gemma.py` equal the pinned sources, and its `vllm_flash_attn/cute/mask.py` equals FA `803020a8` with vLLM's import rewrite. The image checks the same before it overlays.
- **The FA4 causal gate** (`causal_gate.py`, the final run's `attention-gate` execution) runs FA4 against the causal-mask oracle:
  - both caches' calls: INT4's current tokens, and `KV_BF16`'s paged cache with prefixes of 0, 700 and 2,000 tokens at split counts 0 and 32;
  - layers 14 and 29, under both flag values, 28 cases;
  - each case must violate the oracle computed with the flag flipped;
  - it also checks the installed sources for every fix.
- **The step guard:** each benchmark execution stops if its first 32 examples average more than 16 denoising steps per full canvas.
- **The report's consistency check** fails a run whose default-mode and eager DNS or TPF differ by more than 15%.
- **Out of scope, documented:**
  - vllm#49202, the HF-style rectangular sliding window in denoise steps: an open PR for Triton only, with no FA4 version. It affects both caches alike.
  - vLLM 0c90804, a dtype cast that is a no-op in this setup.

**Expected:** `bf16-eager` TPF about 22–25 and DNS about 9–10.5. The argmax check can only add steps. TPS should be about 2.3x higher in all three configurations. A rerun should take about 2.5–3.5 h of pod time, about US$ 9–12.

**Acceptance after the rerun:**
- both gates pass;
- `scripts/report_attention_diagnostic.py <attention-causality-root> --final-root <new-root>` puts the fixed FA4's DNS between the Triton diagnostic's and about 1.5 above it; DNS of 13 or more means an incomplete fix;
- default mode and eager agree within 5%;
- accuracy stays in its earlier range.

## Attention diagnostic: confirmed (2026-09-24)

`artifacts/h100-fp8-int4/diagnostics/attention-causality-20260924T081326Z/`, script commit `65c6dda`, pod `icl6dm2v9z3gv4`. The diagnostic ran about 16 min, and the pod was up 08:11–08:30 UTC. It reruns the final run's `bf16-eager` on `TRITON_ATTN`, which applies the flag. The table pairs it with the FA4 control on the same examples, with thinking on:

| | Examples | Accuracy | TPF | DNS | Steps per full canvas | Forwards |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K, FA4 (final run) | 330 | 96.1% | 10.32 | 23.65 | 25.7 | 114.6 |
| GSM8K, Triton | 330 | 97.3% | 24.52 | 9.19 | 10.9 | 41.4 |
| GSM8K, report (Think) | all | 96.3% | 23.2 | 9.1 | — | 43.4 |
| HumanEval, FA4 (final run) | 82 | 97.6% | 10.37 | 24.06 | 26.8 | 167.4 |
| HumanEval, Triton | 82 | 96.3% | 27.10 | 8.61 | 9.8 | 50.9 |
| HumanEval, report (Think) | all | 94.5% | 23.0 | 9.4 | — | 55.6 |

- **The flag closes the gap.** Paired, Triton closes 99% (GSM8K) and 105% (HumanEval) of the DNS gap to the report.
- **Accuracy does not change:** +1.2 pp (p = 0.29) and −1.2 pp (p = 1.0).
- **Thinking did not double the steps; the bidirectional commits did.** They put an off-distribution KV cache under every later canvas, and thinking's long outputs have many.
- **FP8 is no longer a suspect.**

## Why thinking-mode TPF is half the report's: investigation (2026-09-24)

The final run's TPF is ~10 in all three configurations; Table 4's Think column
has ~23. Forward time matches the vLLM blog's own H100 benchmark, 14.94 ms
implied against our 14.91 ms. The whole gap is therefore denoising steps.

**The gap.** With thinking, effective DNS is 23.4 on GSM8K against the
report's 9.1, and 24.6 on HumanEval against 9.4. Without thinking it is 11.5
against 7.5, and 9.6 against 8.0. Paired on the same questions, the first full
canvas, which conditions on the prompt alone, takes 12.1 steps without
thinking and 24.8 with it.

**Ruled out**, from sources and data:
- **Sampler parameters.** The report's Algorithm 1 has N 48, b 0.1, e_stop
  0.005, and τ 0.8→0.4, as ours does.
- **Prompt format.** Google's current template and RedHat's render the thinking
  prompt identically, as Appendix D.3 describes.
- **Checkpoint.** Google's weights are unchanged since the 2026-06-10 release.
- **Metric definitions.** Eqs. 7–10 are ours.
- **Softcap.** 30, in fp32, on both sides.
- **The sampler logic in vLLM.** Its one deviation is the missing stability
  window, fixed upstream in `b136cc2`, and it stops canvases earlier, not later.
- **The long-context sliding-window mismatch** (vllm#49202). It bounds at 4–9%
  of TPF.
- **The CUDA-graph causal-flag bug** (vllm#51994). Eager DNS equals graphs DNS.

**The cause, confirmed by the diagnostic above.** The pinned vLLM's FA4 path
ignores the per-request causal flag (vllm#46659, merged 2026-06-29, one day
after our pin). Prompt prefill and canvas commits run bidirectionally. The PR's
GSM8K check lost only 0.7 pp: 0.937 against 0.944. Nobody measured steps.
Both cache paths share it, so the INT4-vs-BF16 comparison stands.
- This section first placed the defect in the five full-attention layers only.
  The sliding layers have it too, in FA4's local mask (flash-attention#154).

**Corrected: the CUDA-graph argument above was wrong.** Eager DNS equalled
graphs DNS only because FA4 ignored the flag everywhere. Once FA4 honors it,
vllm#51994's frozen flag would matter, so patch `0006` includes that fix.

**Ruled out by the diagnostic:** the FP8 checkpoint's numerics.

## Final run, pre-fix: complete (2026-09-23)

Artifacts: `artifacts/h100-fp8-int4/final/final-run-20260923T131239Z/`. The
fetch verified `SHA256SUMS` locally.

- **Results.** `KV_BF16` default mode, `KV_BF16` eager, `INT4_CANVAS256`:
  - GSM8K: 95.7%, 95.4%, 95.7%.
  - HumanEval: 97.6%, 97.0%, 97.0%.
  - t_fwd: 14.9, 38.0, 55.7 ms.
  - TPS: 685, 272, 175.
- **INT4 against BF16 eager.** Accuracy +0.3 pp on GSM8K (p = 0.64) and 0.0 pp
  on HumanEval. A forward takes 1.46× longer, and memory is 3.94× smaller.
- **Still to write:** `docs/final-results.md`, the README, and the cleanup.

The protocol as prepared:

The research's final result. `scripts/run_final_benchmarks.py`, started on the
pod by `scripts/final_run_on_pod.sh`, runs on the unchanged image `19345fd1…`;
`scripts/report_final_run.py` renders it locally in the layout of the report's
Table 4.

- **Protocol.**
  - Thinking on: `enable_thinking=True` adds `<|think|>` in a system turn.
  - GSM8K (1,319) and HumanEval (164) run complete, up to 8,192 output
    tokens, `max_model_len` 9,216.
  - Three configurations: `KV_BF16` default mode, `KV_BF16` eager, and
    `INT4_CANVAS256` eager.
  - All three force vLLM's Triton MoE kernel, so each pair differs in one
    factor.
  - t_fwd is timed on the pinned PG-19 prompt (4,096 tokens, no thinking)
    with 2,048 forced output tokens.
  - The pinned YAML is untouched: the script applies its departures with
    `dataclasses.replace` and records them in `run.json`.
- **Gate.** `INT4_DEQUANT_BF16_VALIDATE` on PG-19 with 5,120 forced output
  tokens proves reader parity up to the full 9,216-token context. The formal
  gates stopped at 5,120. No INT4 number stands without the gate.
- **Answers.**
  - The answer is the token ids after the last `<channel|>` (101).
  - vLLM's decoded text drops both channel markers and fuses the thought
    with the answer.
  - A thought that never closes counts as no answer.
- **TPF correction.** Every EOS-terminated request runs exactly one discarded
  post-EOS denoise step, and `denoising_forwards` counts it.
  - The report's Σ N_k covers committed canvases only, so the final report
    takes N_k from each commit step's `step_in_canvas`.
  - On the 2026-09-23 study's subsets this moves TPF from 18.21 to 19.76
    (GSM8K) and from 21.97 to 25.84 (HumanEval).
  - Every earlier TPF in this repository includes the discarded step.
- **Run.** Pod `icl6dm2v9z3gv4`, 13:11–19:16 UTC, with one stop, by a parallel
  session's clock ceiling, and a `--resume`: about 6 h, roughly $21.
- **Pre-fix.** FA4 ignored the causal flag in this run. Its TPF, TPS, and DNS
  are not the model's, and it predates the stopping rule's argmax check;
  `report_final_run.py` renders it only with `--pre-fix`. The fixed rerun
  replaces it.

## Triton MoE kernel in `KV_BF16` default mode, 2026-09-23 (operational study)

`diagnostics/bf16-default-mode-20260923T000821Z`, script commit `850ef73`,
image `19345fd1…`, pod `icl6dm2v9z3gv4`, 00:07–00:17 UTC (about 10 min and
$0.60; the pod started on the first try). Local copies of both default-mode
diagnostics live in `artifacts/h100-fp8-int4/diagnostics/`, each with its
`report.md`. Not a formal result.

- **Change.** Only `moe_backend="triton"` on top of the default mode. The log
  confirms `TRITON` in place of vLLM's automatic `VLLM_CUTLASS`, which vLLM picks
  from a fixed priority order, not from a measurement. vLLM ships a Triton
  config tuned for this exact MoE (`E=128,N=704,…H100_80GB_HBM3,dtype=fp8_w8a8`).
- **Same-session control.** Automatic kernel, PG-19 only: 16.35 ms per
  forward, matching the previous session's 16.33 ms.
- **Result.** Triton is **1.060× faster** per forward. PG-19: 15.43 ms end to
  end, 14.89 ms GPU (control 15.70 ms), so 0.81 ms per step comes from the MoE.
  GSM8K subset 13.76 ms (was 14.54), HumanEval subset 13.59 ms (was 14.09).
- **Throughput by the report's method:** 1,302 TPS, against 1,245 with the
  automatic kernel and 513 eager. The remaining gap to the report is 1.14× in
  forward time (GPU 1.18× its 12.63 ms) and 1.20× in TPF.
- **Quality, paired with the formal run.** GSM8K 0.9606 against 0.9636
  (p = 1). HumanEval 0.9024 against 0.9512 (2 eager-only, p = 0.5), the same
  score the automatic kernel gave.

## `KV_BF16` in vLLM's default mode, 2026-09-22 (operational study)

`diagnostics/bf16-default-mode-20260922T231008Z`, script commit `48d4c51`,
image `19345fd1…`, pod `icl6dm2v9z3gv4`, 23:09–23:18 UTC (about 10 min and
$0.60 of pod time; the pod waited ~55 min for a free GPU first). Not a formal
result: `KV_BF16` alone, `enforce_eager=False`, every other engine argument
unchanged. `scripts/report_bf16_default_mode.py` renders `report.md` beside it.

- **Mode.** Inductor compile 31 s, one full CUDA graph (256 tokens) plus two
  piecewise graphs captured in 14 s; engine start 223 s.
- **PG-19 forward time.** 16.3 ms end to end (GPU window 15.8 ms), against
  39.9 ms in the formal eager run and 37.5 ms in this session's eager control:
  **2.30× faster** same-session (2.44× against the formal run). TPS observed
  438.8 against 182.1.
- **Throughput by the report's method** (mean per-request TPF of the two
  subsets / PG-19 t_fwd): **1,245 TPS** default against 513 eager; the report
  gives ~1,970 for these two benchmarks. The remaining gap is 1.20× in forward
  time (GPU step 15.8 ms against the report's 12.63 ms) and 1.19× in TPF.
- **Quality, every fourth example, paired with the formal run.** GSM8K (330)
  0.9485 against 0.9636, McNemar p = 0.23, 95% CI [−0.036, +0.003]; HumanEval
  (41) 0.9024 against 0.9512, 2 eager-only and 0 default-only, p = 0.5. Neither
  difference is significant; both point down, and the subsets cannot say more.
  TPF is unchanged (GSM8K 17.90 against 17.71, HumanEval 22.76 against 23.19).
- **Findings that corrected the plan.**
  - The host window did not collapse under full graphs: 14.7 ms against a
    15.8 ms GPU step, so something in the window still waits on the GPU. The
    request clock (16.3 ms) and CUDA Events agree; the window is shown only
    beside them.
  - One engine does not repeat its own text under seed 42: its PG-19 repeats
    all differ, in both modes. A fresh eager process's first generation
    reproduced the formal run's token hash `37e1bc…` exactly. Outputs therefore
    pair by prompt, not by random stream (1 of 330 GSM8K outputs identical).
  - The eager control ran 5.9% faster than the formal run (37.5 against
    39.9 ms) on GPU `GPU-278db85e…`; the formal run's GPU UUID was not recorded.

## Is the RedHat FP8 checkpoint the report's? (desk check, 2026-09-22)

No pod time; sources read on 2026-09-22.
- **Which FP8.** The report says only "H100, FP8 precision". The vLLM blog it
  cites for serving details (`vllm.ai/blog/2026-06-10-diffusion-gemma`, written
  with Google DeepMind) names the FP8 checkpoints as LLM Compressor
  compressed-tensors, RedHat's `FP8-dynamic` among them. Its H100 benchmark
  (gist `LucasWilkinson/89185e4d…`) served `gg-hf-st/test-checkpoint-26B-RC1-FP8-CT`,
  a private compressed-tensors FP8 checkpoint in Google's staging org, and
  measured 1,008 generation tok/s at batch 1 (random 1,024/1,024 tokens,
  EOS ignored, at most 16 denoising steps). Google publishes only BF16 weights
  (`google/diffusiongemma-26B-A4B-it`, 51.7 GB, not gated).
- **Quality.** Report Table 4, no-think: GSM8K 95.8, HumanEval 92.7. The formal
  run on RedHat's checkpoint: 95.5 and 94.5, both within one standard error.
- **Same inputs.** RedHat's `tokenizer.json` and `generation_config.json` equal
  Google's byte for byte. The chat templates differ (Google's is a 2026-07-09
  revision fixing tool calls and turn closures), but both render the GSM8K and
  HumanEval user turns identically.
- **Same sampler.** vLLM's `_compiled_sample_step` matches transformers'
  `generation_diffusion_gemma.py`: temperature 0.8→0.4 over N steps, stopping
  on mean entropy of the temperature-scaled logits below 0.005 plus a stable
  argmax. The transformers reference computes TPF as tokens over denoising
  passes only, without the report's K − 1 appends (Eq. 10).
- **MoE kernel.** vLLM picked `VLLM_CUTLASS` for RedHat's per-channel weights and
  per-token activations. On H100 the only other kernel for that scheme is
  `TRITON` (`moe_backend="triton"`). vLLM's online FP8 on Google's BF16 weights
  would land on the same two, so the base model opens no new MoE path.

## Formal run of 2026-09-22: all 30 processes pass

Root `h100-fp8-int4-20260922T154223818859Z`, image `19345fd1…`, pod
`icl6dm2v9z3gv4`, 15:42–17:04 UTC (80.6 min of run wall time; about 84 min
and $4.90 of pod time). `SHA256SUMS` verifies locally; `report.md` sits beside
the root. The pod waited about 2 hours for a free H100 on its host before it
started; the data lives on network volume `jyo5rzxwu0` (US-GA-2), so nothing
needed migrating.

- **Memory.** INT4 stores the cache in 3.938× less memory at every capacity
  (1,024–131,072 tokens); the shortfall from 4× is the scale factors.
- **Throughput.** `KV_BF16` median 182.1 TPS (178.6–185.7), `INT4_CANVAS256`
  119.5 (117.5–127.1): **INT4 is 1.52× slower** in this implementation. The
  cost is host launch overhead, not GPU work (see smoke run 8's profile).
- **Quality.** No detectable loss:
  - GSM8K (1,319): `KV_BF16` 0.9553, INT4 0.9583; difference +0.0030,
    95% CI [−0.0045, +0.0106], McNemar p = 0.54 (10 baseline-only, 14
    INT4-only).
  - HumanEval (164): `KV_BF16` 0.9451, INT4 0.9634; difference +0.0183,
    95% CI [−0.0122, +0.0488], McNemar p = 0.45 (2 baseline-only, 5
    INT4-only).
  - 0 INT4 contract violations on either benchmark.
- **Parity (stage 04).** 111 of 5.21e9 elements past tolerance (rate
  2.1e-8), worst 1.59× of 4.0, LSE 7.6e-6; RoPE bit-identical.
- **Forwards per generation.** `KV_BF16` 138; INT4 140, 148, 150.

## Smoke run 8 of 2026-09-22: all 30 processes pass

Root `h100-fp8-int4-smoke-20260922T112643590884Z`, image `19345fd1…`, pod
`icl6dm2v9z3gv4`, 11:26–11:58 UTC (31.5 min); kernel profile 11:58–12:03.
`SHA256SUMS` verifies locally, and `report.md` sits beside the root.
**Nothing here is a result.**

- **Quality.** 8/8 GSM8K and 4/4 HumanEval in both modes, with **0 INT4
  contract violations**. The first two INT4 GSM8K requests, which smoke run 7
  invalidated, are valid and exact.
- **Parity (stage 04).** 91 of 5.03e9 elements past tolerance (rate 1.8e-8),
  worst 1.57× of 4.0, LSE 7.6e-6. RoPE is bit-identical.
- **Throughput (smoke).** `KV_BF16` median 155.3 TPS (138.7–161.8),
  `INT4_CANVAS256` 114.0 (111.1–123.4): **1.36× slower**. It was 2.19× in
  smoke run 5 and 1.61× in smoke run 7.
  - `KV_BF16` itself ran 155 here against 188 in smoke run 7, on the same
    pod. Both modes are host-bound in eager mode, so the host varies the
    ratio. The formal run's medians of three are the numbers that count.
- **Kernel profile** (`diagnostics/kernel-profile-20260922T115823Z`, script
  `d287f8a`; GPU kernel time per denoise step):

  | | `KV_BF16` | INT4, smoke run 5 image | INT4 now |
  |---|---:|---:|---:|
  | Attention (`attention_core`) | 2.27 | 39.41 | **4.75** |
  | Kernel total | 16.35 | 53.24 | **18.73** |
  | Host syncs per step from the INT4 backend | 0 | 90 | **0** |

  - INT4 attention by kernel:
    - rebuild 0.56 ms per step over 40 launches;
    - prefix FA4 0.49 + 0.79 ms;
    - current-canvas FA4 0.32 ms;
    - writer 0.85 ms.
  - 0% of kernel time is unattributed.
- **Host overhead is now the INT4 cost.**
  - INT4 steps take 55–65 ms, against 18.7 ms of kernels; `KV_BF16` takes
    37–45 ms, against 16.4.
  - INT4 issues more launches per layer: rebuild and FA4 per chunk, merges,
    current FA4, RoPE, the writer, and counter updates. Per-process means
    vary: 54.5–74.6 ms for INT4 across smoke runs 7 and 8.
  - The profile harness's first request ran its first canvas at about 108 ms
    per step before dropping to 57 ms. The pipeline's own profile stages
    never showed that, so read the harness's "unprofiled step" for INT4 with
    care.
- **Formal-run projection.** Only the quality stages grow; the other 26
  processes run as in the smoke run. GSM8K takes 0.77 s per request for
  `KV_BF16` and 1.22 s for INT4; HumanEval 0.60 and 1.03 s. That adds about
  48 minutes to the smoke's 31.5: **about 80–95 minutes, roughly $5–5.50 at
  $3.49/h.**

## Smoke run 7 of 2026-09-22: every stage but INT4 quality passed

Root `h100-fp8-int4-smoke-20260922T102120230213Z`, image `bac44eaa…` (commit
`8aa8406`), pod `icl6dm2v9z3gv4`, 10:21–10:48 UTC. **27 processes passed.
`26-quality-gsm8k-int4_canvas256` and `28-quality-humaneval-int4_canvas256`
failed, so `29-aggregate` was skipped** and the kernel profile did not run.
**Nothing here is a result.**

- **Stage 03 passed all 15 mechanism cases.**
  - The fail-closed cases now reach the output: an invalid code at the canvas
    shape made every output of its KV group NaN, before and after the merge,
    on a 1-chunk sliding and a 2-chunk global layer.
  - Too few chunks clamped `key_count` to `[0, 2048]`.
  - 28 boundary comparisons: max output error 0.00195, LSE 4.1e-5, 0
    violations.
- **Stage 04 passed.**
  - The timed path against the materialized reference: worst 1.44× of
    tolerance, 103 violations in 5.69e9 elements, LSE 7.6e-6.
  - The legacy tiled reader: 1.30×, 39 violations, LSE 1.1e-5.
- **Throughput (smoke).**
  - `KV_BF16` 190.2, 182.3, 187.6 TPS; `INT4_CANVAS256` 81.6, 127.2, 116.3.
    Medians 187.6 and 116.3: **INT4 is 1.61× slower**, down from 2.19×.
  - The first INT4 timed process is an outlier: 75 ms per denoise step
    against 55–62 ms, and 158 forwards against 132–138. Its prefill shows no
    compile.
  - INT4 forward counts vary between processes, as in smoke run 5; `KV_BF16`
    is always 135.
- **Profile stage** (CUDA events, launch gaps included).
  - INT4 `packed_prefix_attention`: 8.42 ms per step (41.7 in smoke run 5).
  - INT4 attention total: 28.2 ms per step, against 7.2 for `KV_BF16`.
- **INT4 quality failed.**
  - Every request ended with `request_valid` false and all fault counters at
    zero; 3 per stage exceeded the limit of 2.
  - The answers themselves were right (GSM8K exact matches, HumanEval passes).
- **Diagnosis** (`diagnostics/quality-invalidation-20260922T105628Z`, script
  `0a2310f`, same image, 3.5 minutes of pod time). The engine core ran in
  process with the kernel entry points wrapped.
  - GSM8K row 0 has a 110-token prompt, and its first canvas stopped at EOS,
    so the causal append committed 324 tokens.
  - vLLM had already scheduled the next canvas's first denoise step, at
    positions 366–621 (110 + 256). The rebuild's placement check (first query
    position = commit count) invalidated the request there.
  - Every per-key metadata check passed, and the step's output is discarded.
  - The legacy reader had no placement check, which is why smoke run 5 passed.
  - PG-19 generations stop at the token limit on a canvas boundary and never
    truncate a canvas.
- **Fix.**
  - The rebuild recognizes exactly this signature: the last committed group
    starts at the first query position minus the query count, and the commit
    count lies strictly between the two. It attends the committed prefix as
    if the queries followed it.
  - Any other misplacement, including one position later or a different
    canvas length, still fails closed.
  - New stage-03 case `rebuilt_prefix_after_eos_step`, and an interpreter
    case built with the real writer.
- **Residual risk.** On that discarded step, a sliding layer's window is
  aligned as if the queries followed the prefix. In the validation mode, the
  tiled reader, which uses absolute positions, would disagree with the
  reference there. Stage 04's PG-19 generation has always stopped at the token
  limit, so it has never reached such a step.

## Smoke run 6 of 2026-09-22: stage 03 caught NaN keys vanishing in FA4

Root `h100-fp8-int4-smoke-20260922T020328062992Z`, image `f3aec573…` (commit
`86400d8`), pod `icl6dm2v9z3gv4`, 02:03–02:13 UTC. **10 processes passed,
`03-kernel-validation` failed, and the 19 processes after it were skipped**,
including every later INT4 stage. The kernel profile did not run.

**Error.** `GPUValidationError: invalid signed nibble left the prefix attention
finite` (`invalid_nibble_fault`). The rebuild did invalidate the request and
count the invalid code. Only the NaN output, the second line of defence, was
missing. No result could have been contaminated:
`_assert_int4_runtime_contract` fails any request whose `request_valid` is
false or whose `invalid_nibble_codes` is above zero.

**Diagnosis** (`diagnostics/prefix-fail-closed-20260922T095413Z`, script
`1cabbec`, same image, 2 minutes of pod time):

- **The rebuild wrote the poison.** Workspace row 16, KV head 0 (the corrupted
  token) held NaN in both K and V.
- **FA4 dropped it.**
  - With its default split count, NaN keys left the output finite at every
    shape tried: 1 and 256 queries, 17–2048 keys, both geometries.
  - At 17 keys the LSE became −inf. From 300 keys on, the output and the LSE
    both stayed finite: the split with the NaN key vanished with every key
    beside it.
  - With `num_splits=1` the same input produced NaN.
  - FA4's own source, copied beside the report, explains it: `softmax.py`
    finalizes a NaN or zero sum as LSE −inf, and `flash_fwd_combine.py` gives
    such a split no weight.
- **NaN values survive.** A NaN value behind a finite (or zero) key made the
  output NaN at every shape and split count, and after `merge_attn_states`
  with a current-canvas result.
- **Placement faults poisoned every row** in 20 of 20 trials per geometry. The
  cross-thread flag reload is racy in principle only.
- **Too few chunks** reported `key_count = [0, 3000]` for a 2048-row
  workspace, so FA4 would have read past it.
- **No FA4 recompiles.** FA4 compiled once per geometry (8.3 s sliding, 5.1 s
  global), then never again for other query lengths (1, 16, 256) or
  `max_seqlen_k`. Priming on the first forward is sufficient.

**Fix.**
- `_rebuild_prefix_chunk_kernel` writes a poisoned key as a zero K row and a
  NaN V row.
- It decides placement faults from the program's own values.
- It clamps `key_count` to the workspace.
- Stage 03 now reads the poisoned rows back, follows an invalid code to the
  merged output at the canvas shape on both geometries, and adds a
  too-few-chunks case.
- The Triton interpreter, the sm_90a audit (47/64 registers, no local memory)
  and `uv run pytest` pass.

**Pod notes.** `runpodctl pod start` was blocked by Claude Code's auto-mode
classifier until you approved it explicitly. The pod's host had no free GPU at
22:12–22:14 UTC on 2026-09-21, then started first try at 01:56 and 09:53 UTC.
On 2026-09-22 it had none from about 13:40 to 15:41 UTC (started on the 55th
two-minute retry); US-GA-2 showed no H100 SXM stock in that window.

## Where the experiment stands

**The formal run passed all 30 processes on the rebuilt prefix read** (see
the formal-run section at the top): no detectable quality loss, 3.938× less
cache memory, 1.52× lower throughput.
- Image `19345fd1…` (commit `a7e5689`); all gates pass, and `SHA256SUMS`
  verifies locally.
- INT4 attention kernels fell from 39.4 to 4.75 ms per step, and the INT4
  backend makes no host syncs. INT4 was 1.36× slower than `KV_BF16` at smoke
  scale, against 2.19× on the smoke run 5 image.
- Two defects surfaced on the way and are fixed. FA4 silently drops NaN keys
  (smoke run 6), and vLLM runs a discarded step after an EOS-truncated canvas
  (smoke run 7). The sections above give both.
- `KV_BF16` in vLLM's default compile-and-graph mode is 2.30× faster than
  eager (operational study above); INT4 cannot run with graphs as built.
- Forcing vLLM's Triton MoE kernel (`moe_backend="triton"`) makes it 1.06×
  faster still: 1,302 TPS by the report's method (study above).
- Next: the final run (top section), then the cleanup.

## Prefix read rebuilt once per step (2026-09-21, in tree, no image yet)

**Why.** The packed tiled reader dequantized and rotated every committed key
once per query tile: 64 times per global layer and step, 16 times per sliding
one. It took 36.8 ms of the 53.2 ms of INT4 kernel time per denoise step,
against 2.27 ms for all of `KV_BF16`'s attention. Separately, three
`state[slot]` reads per layer indexed GPU tensors with a 0-dim GPU tensor,
which calls `.item()`: 90 host synchronizations per step, with the host blocked
35.2 ms per step under the profiler. `KV_BF16` has none.

**Options evaluated.**
- *Rebuild once, attend with FA4* (chosen). It removes the 64×/16×
  redundancy, takes the spilling reader off the timed path, and runs INT4
  attention on the same FA4 kernels as `KV_BF16`. The stored bits, the writer
  and the patches are unchanged.
- *Store K after RoPE* (rejected). It breaks the scientific invariant
  "quantize normalized K before RoPE". It changes the quantization error
  itself, so every INT4 gate would have to be re-derived. It removes only the
  RoPE share of the reader's work, about 1.1–1.4× (estimated, never
  measured). After the rebuild, RoPE runs once per key per step and is worth
  under 1 ms per step.

**Go/no-go diagnostic on the unchanged image**
(`diagnostics/prefix-rebuild-20260921T212257Z`, script `1a7b62e`). It used
`materialize_prefix_dense` as the rebuild proxy, then FA4 and LSE merges. Times
are per layer, in ms:

| Geometry, prefix | Tiled reader | Rebuild (proxy) | FA4 + merges | Chunks |
|---|---:|---:|---:|---:|
| sliding, 4096 | 0.466 | 0.047 | 0.110 | 1 |
| sliding, 4864 | 0.470 | 0.035 | 0.085 | 1 |
| global, 4096 | 3.798 | 0.042 | 0.369 | 3 |
| global, 4864 | 4.513 | 0.051 | 0.388 | 3 |

- **Projection per step** (25 sliding + 5 global layers): 5.1–6.0 ms,
  against 30.6–34.3 ms for the tiled reader on the same fixtures. Go.
- **Edge cases.** On an empty key range, FA4 returns zeros and a −inf LSE.
  NaN rows past the key length reach the output, so the workspace tail must
  be rewritten. A `max_seqlen_k` above the real length gives bitwise-identical
  results.
- **First call.** FA4's first call per geometry in a fresh process compiles
  for 4.6–7.9 s, so the backend now primes it at the first real forward.
- **Invalid numbers.** That run's global-layer output differences are
  meaningless: the script compared them after its timing loop had reused the
  buffer. It is fixed; the LSE differences (1.9e-6) and all timings stand.

**Implemented and verified offline.**
- `rebuild_prefix_chunk` (Triton), `prefix_attention.py` (chunk loop, shared
  FA4 call), `DGKVInt4Impl._direct_prefix`, the sync fix, and FA4 priming.
- The validation mode now gates the timed path against its materialized
  reference, and keeps the tiled reader as a second, `legacy_` comparison.
- The stage-03 gate adds four cases: boundaries at 1/17/2047/2048/2049/4096/4864
  keys with the bound one canvas ahead, a NaN-poisoned workspace, an empty
  chunk, and a misplaced query.
- `uv run pytest` passes, and the Triton interpreter passes every rebuild case
  and all seven fault cases.
- The sm_90a audit gives the rebuild 47 registers (sliding) and 64 (global),
  with no local memory.
- AGENTS.md now defines the one allowed dense state: a fixed 8 MiB staging
  workspace, rebuilt every step.

## Smoke run 5 of 2026-09-21 (`h100-fp8-int4-smoke-20260921T164859280207Z`)

Pod `vy2rkv05hlzmre`, created in US-GA-2 on the same volume after the old pod's
host had no free GPU for 20 minutes. The old pod `e158m089whq194` is deleted.
The run took 31 minutes (16:48–17:20 UTC). **Nothing here is a result.**

| | Smoke run 4 | Smoke run 5 |
|---|---|---|
| `INT4_CANVAS256` median TPS | 30.9 | **71.9** (71.2–73.4) |
| `KV_BF16` median TPS | 167.4 | 157.8 (128.3–174.5) |
| INT4 / `KV_BF16` | 5.42× slower | **2.19× slower** |
| INT4 denoise step (profile) | 235 ms | 97.7 ms |
| INT4 `packed_prefix_attention` per step | 161 ms | 41.7 ms |
| `KV_BF16` denoise step: attention + rest | 7.5 + 35 ms | 8.0 + 38.6 ms |
| INT4 quality prefill per example | 6.4–9.4 s | 0.05–0.09 s |
| INT4 GSM8K stage, 8 examples | 77 s | 9 s |

- **The engine loaded the audited reader.** Every INT4 engine logged 255
  registers and 82/376 local-memory words, exactly the audit's numbers.
- **TPF is unchanged.** `KV_BF16` was 7.42 in all three timed runs; INT4 was
  6.83, 6.74 and 6.56.
- **Quality is 8/8 GSM8K in both modes** at smoke scale, which discriminates
  nothing.

## Kernel-level profile of 2026-09-21 (`diagnostics/kernel-profile-20260921T191900Z`)

A diagnostic, not a result. It ran `scripts/profile_kernels.py` at commit
`77da1e8` on the unchanged image `ca2b50ea…`, on pod `vtmo7ri0dawut2`. It
recorded ten denoise steps per mode (step indices 2–11, prefix 4,096, 256-token
canvas) and was analyzed with `python3 -m dgkv.int4_runtime.kernel_profile`.
0% of kernel time is unattributed. The rendered tables are in
`kernel_profile.md` beside the trace.

GPU kernel time per denoise step, compared with the report's 12.63 ms step:

| Report bar | Report | `KV_BF16` | `INT4_CANVAS256` |
|---|---:|---:|---:|
| MoE experts | 4.66 | 7.19 | 7.07 |
| Sampling (incl. lm_head 0.75) | 3.06 | 2.76 | 2.75 |
| Attention | 1.84 | 2.27 | 39.41 |
| Shared expert | 1.12 | 0.98 | 0.96 |
| Attention output projection | 1.06 | 0.62 | 0.59 |
| FFN norm + route | 0.64 | 0.90 | 0.88 |
| Other | 0.25 | 0.45 | 0.48 |
| Not in the report (QKV proj, q/k/v and layer norms) | — | 1.10 | 1.09 |
| **Kernel total** | 12.63 | **16.26** | **53.24** |
| Unprofiled step (CUDA events) | — | 40.51 | 93.88 |
| GPU idle between launches | — | 24.26 (60%) | 40.64 (43%) |

- **`KV_BF16` kernel time is only 1.3× the report's.** Most of the gap to the
  report is idle time between eager-mode launches, not slow kernels. The one
  kernel-level excess is the FP8 MoE grouped GEMM: 5.6 ms of its 7.19 ms.
- **INT4 attention is the packed reader.** `_direct_prefix_attention_kernel`
  takes 36.8 ms per step over 30 calls. The schema-2 profile measured
  `packed_prefix_attention` at 41.7 ms, which includes its launch gaps. The
  cache write, `_quantize_store_kernel`, takes 0.83 ms.
- **The schema-2 CUDA events overstate kernel time.** Dense attention measured
  8.04 ms there against 2.27 ms of kernels here: the events bracket launches
  and gaps, not only kernels.
- **The profiler slows the host.** The profiled steps took 87.9 ms (BF16) and
  146.2 ms (INT4). Only the unprofiled times are used for the idle figures.

## Packed-reader register spills and per-prompt recompiles (2026-09-21)

### Where INT4 time went

Smoke run 4's raw `component_profile` splits `packed_prefix_attention` by
layer. The CSVs do not.

| Layers | Count | Packed-prefix read per layer and step | `KV_BF16` attention per layer |
|---|---|---|---|
| global, head_dim 512 | 5 | 25.9 ms at a 4,096-token prefix, 30.8 ms at 4,864 | 0.33 ms |
| sliding, head_dim 256, window 1,024 | 25 | 1.25 ms, flat | 0.22 ms |

The global layers were about 80% of the 161 ms that each INT4 denoise step
spent in the reader. That reader time was 69% of the 235 ms step.

### Cause: the compiled reader spilled

`scripts/audit_triton_kernel_resources.py` compiles the real reader offline
for sm_90a. It uses Triton 3.6.0, the version torch 2.11.0 pins in the image,
and specializes the launch exactly as Triton does on the pod, 16-byte pointer
alignment included.

| | Registers | Stack per thread | Spill instructions per key | Instructions per key |
|---|---|---|---|---|
| global, before | **32** | 4,936 B | 100.75 | 270.9 |
| global, after | 255 | 1,504 B | 18.25 | 177.7 |
| sliding, before | 128 | 2,840 B | 17.98 | 99.3 |
| sliding, after | 255 | 328 B | 7.88 | 104.2 |

Left alone, ptxas held the global reader to 32 registers. Each 256-thread
program then kept about ten `[block_n × head_dim]` tiles live per iteration,
plus a `[32 × 512]` fp32 accumulator, mostly in local memory.

The first estimate of 187 and 88 spill instructions per key came from compiles
without Triton's alignment specialization, and it overstated the sliding layers
most. The production-specialized numbers above replace it.

Changes in `triton_kernels.py`:

- **K is held as its two RoPE halves.** One load of each half rotates every
  NeoX pair; `QKᵀ` is two chained `tl.dot` calls. The permuted second gather of
  the whole K row, its scale gather and the duplicate cos/sin half are gone.
  Per-element K is unchanged; only the fp32 accumulation order of `QKᵀ` moved.
- **The reader's invariant checks run once, after the key-tile loop.** They
  accumulate per key slot and reduce after it; `key_active` still masks every
  invalid key.
  - `COUNTER_INVALID_NIBBLE_CODES` now counts programs, not tiles.
  - Runs still gate on zero and the fault case on a positive count.
- **Launch parameters come from `direct_reader_launch`:** `block_n=16`,
  8 warps, `maxnreg=255`. The grid still places one program per SM, so the full
  register file costs no occupancy.

The backend logs the loaded reader's `n_regs` and `n_spills` once per head
size. `n_spills` is local memory in 4-byte words and must equal the audit's
`local_words`: 82 (sliding) and 376 (global).

### Per-prompt recompiles

Five per-request launch arguments were `tl.constexpr`:
- `num_tokens` in the writer and the current-token RoPE kernel;
- `stride_lse_h` in the reader, which equals the query count;
- `num_groups` in record and commit;
- `prefix_len` in materialize.

`num_blocks` was one too, and it varies with a process's cache allocation.
Every new prompt length compiled new variants:
- INT4 GSM8K and HumanEval prefill took 6.4–9.4 s per example, against 0.04 s
  for the dense arm.
- Stage 05's first 4,096-token prefill took 7.9 s; stage 15, on a warm Triton
  disk cache, took 0.15 s.
- Offline, the reader alone takes about 6.5 s to compile per new length.

These values are now runtime arguments under `do_not_specialize`. Most of the
3.6 h GSM8K INT4 projection below was compilation.

### Verified offline, unmeasured on GPU

- The audit passes the new reader and fails the old one; CI and the image
  publish run it.
- `scripts/check_triton_kernels_cpu.py` passes. It gained two things:
  - a 256-query global-geometry case;
  - five fault cases (invalid K-low, K-high and V codes, an uncommitted group, a
    block out of range). Each fault case catches the matching deliberately
    broken reader.
- `tests/test_int4_backend_source.py` rejects a per-request `tl.constexpr` and
  pins the wrapper to the audited launch.
- **Not yet measured in-model:** reader parity and per-layer profile times.

### Benchmark on the H100 (`diagnostics/packed-reader-20260921T163013Z`)

`bench_packed_reader.py` on image `6b971514…`, 256 queries, median of 50 runs.
The pod's `n_regs`/`n_spills` equal the audit's numbers for every launch.

| Reader, prefix 4,096 | Smoke run 4, in-model | `block_n=32` | `block_n=16` |
|---|---|---|---|
| global | 25.9 ms | 6.25 ms | 4.61–4.72 ms |
| sliding | 1.25 ms | 0.566 ms | 0.509–0.511 ms |

At a 4,864-token prefix the global reader takes 7.34 ms at `block_n=32` and
5.27–5.35 ms at 16. The two ranges at 16 are with and without `maxnreg=255`.

- `block_n=16` beat 32 by 26% on global layers and by 10% on sliding layers,
  so the launch moved to 16 before the smoke run (commit after `1f15140`).
- Every alternative matched the pinned output within 0.0156, one bfloat16 unit.
- Without `maxnreg=255`, `block_n=32` fell back to 32 registers and 19.7 ms.

## Pod diagnostics of 2026-09-19 (`diagnostics/20260919T200216Z`)

Five single-variable generations of the pinned PG-19 prompt on image
`sha256:289eb17b…` (commit `ef8dd68`), 28 minutes of pod time, about USD 1.64.

| Case | What changed | Tokens | Distinct ratio | Generation | Outcome |
|---|---|---|---|---|---|
| D1 | `KV_F16` baseline, as configured | 1,024 | 0.445 | 9.1 s | coherent essay |
| D2 | baseline in `bfloat16` | 1,024 | 0.462 | 8.9 s | coherent essay |
| D3 | `INT4_CANVAS256`, as configured | 1,024 | **0.003** | 395.9 s | `---------- the--- the---…` |
| D4 | D3 with `custom_ops=["all","-rotary_embedding"]` | 1,024 | 0.447 | 300.4 s | coherent essay |
| D5 | validation mode, native RoPE, `async_scheduling=False` | 1,024 | 0.459 | 22.4 s | coherent essay |

### Defect 1: K was rotated twice in both INT4 modes

Patch 0002's INT4 branch called `self.rotary_emb(positions, q, k)` and kept the
rotated Q — the upstream idiom for KV-shared layers, where K is discarded. On
CUDA `ops.rotary_embedding` is in-place, and `enforce_eager=True` keeps
`custom_ops` at `all`, so `forward_cuda` runs: the backend received post-RoPE K
and rotated it again, in the current-token FA4 call and on every packed read.

D3 versus D4 isolates it: the only difference is the RoPE dispatch, and
switching to the non-in-place native implementation turns degenerate output
into a coherent essay. **Every INT4 mechanism counter stayed clean in D3** —
`request_valid` true, 600 causal group writes, zero fallbacks, zero rewrites,
zero invalid nibbles — which is why two proving runs and the whole kernel gate
never saw it.

Fixed by rotating Q alone (`key=None`). The validation mode now also compares
its current-token RoPE against vLLM's own rotation of a K clone, and
`tests/test_gemma4_int4_rope_contract.py` executes the patched forward against
an in-place rotary stand-in (it fails against the pre-fix patches).

### Defect 2: the validation reader sized its prefix from an optimistic bound

`INT4_DEQUANT_F16_VALIDATE` materialized `seq_lens_cpu_upper_bound - query_len`
tokens. vLLM documents that bound as *"optimistic for async-spec decode rows
(assumes every draft was accepted)"*, and DiffusionGemma schedules each
256-token canvas as drafts under async scheduling. From the second denoising
step of every canvas it therefore read 256 uncommitted positions: those have no
committed metadata, so `request_valid` dropped, and their K/V came from
uninitialized memory, so attention consumed garbage.

That matches the failure signature exactly — `causal_group_layer_writes` 480,
which is prefill only (16 groups × 30 layers) — and D5 confirms it: with exact
per-step lengths the validation mode reports `request_valid=True`, 600 group
writes, and coherent text. The reader now takes its prefix from the GPU
`dgkv_committed_tokens`, so the fix holds under async scheduling.

### Finding 3: the packed reader was 33× slower than FlashAttention

D4 finalized the same 1,024 tokens as the baseline in 300 s against 8.9 s: about
2 s per denoising forward against 61 ms. The old reader ran one program per
(query token, query head) and re-dequantized and re-rotated the whole prefix in
each of them. Left alone it would have dominated the throughput comparison and
turned the INT4 quality stages into hours.

The reader was rewritten as a tiled kernel: one program owns a block of query
tokens plus every query head sharing its KV head, each K/V tile is dequantized
and rotated once for all of those rows, both products run on tensor cores
through `tl.dot`, and sliding layers skip the tiles below the window. Semantics
are unchanged — same online softmax, same masks, same metadata and nibble
checks — and `scripts/check_triton_kernels_cpu.py` matches it against the NumPy
oracle on CPU. Its real speed is unmeasured until the next pod run.

### Not the cause, for the record

- **float16.** D1 shows the model generates a coherent essay in float16, and
  the garbage of both proving runs is fully explained by defects 1 and 2. The
  move to bfloat16 was a deliberate decision about the model's native
  precision, documented in `AGENTS.md`, not a fix.
- **Sliding-window block freeing.** vLLM frees blocks outside the window in the
  scheduler, but the worker's block table only ever appends, so the readers keep
  seeing the data.
- **Global-layer geometry.** `layout.py` uses 2 KV heads for the five global
  layers, which the checkpoint confirms (`k_proj` is `[1024, 2816]` with no
  `v_proj`; vLLM forces `attention_k_eq_v=True`).

## Earlier proving runs of 2026-09-19

Both reached stage 03 and failed on `request_valid=False` with
`causal_group_layer_writes` 480 and garbage text; both are explained above.
The first (`h100-fp8-int4-20260919T040153868978Z`, image `91a49511…`) also hung
after raising, with 72 GB still allocated, which the worker teardown fix
closed. The second (`h100-fp8-int4-20260919T053147905624Z`, image
`289eb17b…`) exited cleanly and left a failure report and the generated tokens,
which is how the garbage text was found.

Stages 00 through 02 have passed on hardware several times. Stage 02 allocated
766,613 INT4 tokens against 191,670 for the dense cache in D2, roughly 4×.

## Current release

| | |
|---|---|
| Branch | `experiment/h100-fp8-int4` |
| Source commit | `b52bc3e4aee648b22e3b7e926c7ed751a673ca5d` (int32 prefix flag; the causal gate runs the prefix read first) |
| Image digest | `sha256:cd33681c37b3d629d70fe48ad6f5069754079322c8ed0d3a25cc64094c98f755` (build tag `build-h100-fp8-int4-b52bc3e`, published 2026-09-24). Ran the fixed final run. |
| Previous images | `sha256:afd1562a…` (commit `d03da5d`): passed the causal gate, failed `int4-validate` on the bool prefix flag. `sha256:19345fd1…` (commit `a7e5689`): formal run, the pre-fix final run, and the attention diagnostic; FA4 ignores the causal flag. `sha256:bac44eaa…` (commit `8aa8406`): smoke run 7 failed INT4 quality. `sha256:f3aec573…` (commit `86400d8`): smoke run 6 failed stage 03. `sha256:ca2b50ea…` (commit `40e2c7a`): smoke run 5. |
| Pod | `icl6dm2v9z3gv4` (US-GA-2, volume `jyo5rzxwu0`), **stopped**, on image `cd33681c…`. `x25x1q0q7hcopv` (US-GA-2, same volume, created 2026-09-24), **stopped**, same image: RunPod stopped it within seconds of each start. `vtmo7ri0dawut2` and `vy2rkv05hlzmre` deleted 2026-09-21. |
| Volume | `jyo5rzxwu0` (US-GA-2, 100 GB) |

The pod's own host had no free GPU for about eight minutes on 2026-09-19;
`runpodctl pod start` returns a 500 with `not enough free GPUs` until it does.
Retry rather than creating a second pod.

## Smoke attempts

| # | Image | Stage reached | Outcome |
|---|---|---|---|
| 1 | `dbc0fcca…` | `00-data-stage` | `config_contract_sha256` mismatch — the bfloat16 config invalidated the staged manifest. Fixed by the reseal below. |
| 2 | `94180f84…` | `00-data-stage` | `model.fingerprint.files[0].path is missing: .gitattributes`. Fixed in `input_stage.py`; see below. |

The second failure is a defect in the stat-only fingerprint that replaced
per-stage re-hashing. The orchestrator's result-reference walker reads a bare
`path` key as a file that must exist on the volume, and the fingerprint's
entries are names **inside the model snapshot**. Stage 00 therefore failed
against its own result, with a correct fingerprint. The key is now
`file_relative_path`, which the walker's existing `_relative_path` convention
skips.

`tests/test_experiment_dry_run.py` could not catch it — it substitutes the
worker and fabricates payloads. The new
`test_the_real_data_stage_payload_passes_the_real_reference_walker` drives the
**real** stage-00 payload through the **real** walker over a staged volume
built by the `staged_volume` fixture, and reproduces the pod's exact message
against the pre-fix code.

Both smoke attempts cost about 5 minutes of pod time each.

## Smoke run 4 of 2026-09-20: every stage type has now executed

Image `b909d6e6…` (commit `0a6d6b3`), pod `e158m089whq194`, 45 min, USD 2.61.
All 30 processes ran. Two defects were found and fixed; a third stage was
proven by diagnostic. **Nothing here is a result** — it is a smoke root.

### Measured

| Capacity | `KV_BF16` bytes | `INT4_CANVAS256` bytes | Ratio |
|---|---|---|---|
| 1,024 | 230,686,720 | 58,581,069 | 3.938x |
| 16,384 | 3,690,987,520 | 937,296,729 | 3.938x |
| 65,536 | 14,763,950,080 | 3,749,186,841 | 3.938x |
| 131,072 | 29,527,900,160 | 7,498,373,657 | 3.938x |

Throughput, six interleaved timed generations of 1,024 tokens:
`KV_BF16` median 167.4 TPS (147.3-181.2, 20% spread), `INT4_CANVAS256` median
30.9 TPS (29.4-31.0, 5% spread). **INT4 is 5.42x slower**, down from the 33x
of the pre-rewrite reader.

Tokens per forward: `KV_BF16` was 7.4203 in all three runs (138 denoising
forwards, bit-identical); `INT4_CANVAS256` gave 6.74, 6.92 and 7.11 (152, 148
and 144 forwards). INT4 needs 4-10% more denoising steps *and* varies run to
run where the dense path does not. Unexplained; see open questions.

Reader parity over 5,688,524,800 compared elements: 45 violations, rate
7.9e-09, worst element 1.43x tolerance, `rope_max_relative_error` exactly 0.0,
`lse_max_abs_error` 9.54e-06, all 30 layers compared.

Quality at smoke scale was 8/8 GSM8K and 4/4 HumanEval in both modes, which
discriminates nothing; it proves the chat template, the `####` extraction, the
code extraction and the sandbox all work.

### Defect 3: stage handoff raced the driver

`07-memory-1024-int4_canvas256` failed with "the H100 already has compute
processes" while the stages either side passed. A finished worker still holds
the GPU while the driver tears its CUDA context down, and the next stage opens
by asserting the card is idle. Fixed by having the parent wait, bounded, for
the driver to report no compute processes. Resume re-ran the stage and it
passed, which confirms the diagnosis.

### Defect 4: the aggregate could never pass its own profile check

Stage 29 executed for the first time anywhere and failed with "profile report
CSV differs from raw schema-2 telemetry". `csv.DictWriter` writes CRLF;
`Path.read_text` translates CRLF to LF on the way in; aggregation compared the
two. The check could never pass, so **every formal run would have died at the
last stage after hours of GPU time**. Fixed by decoding the bytes.

With only that comparison neutralised, `_aggregate` ran to completion against
the real artifacts on the pod, so it was the single remaining defect in the
stage.

### Projected formal run

From measured per-example cost: **5.12 h, USD 17.87** at USD 3.49/hr. GSM8K
INT4 dominates at 3.6 h (9.76 s/example against 1.55 s for the dense arm).
The run is resumable across pod sessions, so it need not fit one budget.

## Smoke run 3 of 2026-09-20: both stage-03 defects are fixed

Image `7d87c9fd…`, commit `cf3c617`. Stages 00 through 03 passed; stage 04
generated 1,024 coherent tokens and then failed its own new parity gate.

**The bfloat16 baseline works.** Stage 02 produced a coherent academic essay:
1,024 tokens, distinct ratio 0.462 — the same figure diagnostic D2 measured for
the bfloat16 baseline, against 0.003 for the degenerate output. 5.55 s wall,
184 TPS observed.

**Defect 1 is provably fixed.** `rope_max_relative_error` is **exactly 0.0**
across all 4,380 parity records: the backend's current-token RoPE matches
vLLM's own rotation bit for bit.

**Defect 2 is fixed.** `layers_compared` is all 30, so every layer sized its
prefix from the GPU committed-token buffer and compared it.

### Why the gate failed, and why the readers are nonetheless equivalent

36 elements out of roughly 17 million exceeded `atol 0.02 + rtol 0.02·|ref|`,
the worst at 1.38× the tolerance. All eight affected layers were sliding
layers, which raised the obvious suspicion: an off-by-one in the new
window tile-skipping.

`lse_max_abs_error` rules that out. It was **9.54e-06** against a 0.05
tolerance. Dropping or adding a single key at a window edge moves the softmax
normalizer by roughly that key's own weight; to explain a 0.0625 output
difference the implied weight is 3e-3 to 8e-2, which is 350× to 8,900× larger
than the LSE difference actually measured. The two readers therefore attend the
**same key set with the same weights**, and the residual is fp32
accumulation-order noise plus bfloat16 output rounding — FlashAttention's
tiling against the Triton kernel's.

The gate now bounds the worst element (4×) and the violating rate (1e-4,
against 5.7e-07 measured) instead of requiring zero outliers, and each record
carries `output_elements` so the rate is measurable and reportable.
`tests/test_int4_reader_parity_gate.py` fixes the passing shape and the six
defect classes that must still fail, including the double-rotated key.

### Stages exercised for the first time

`--keep-going` carried the baseline branch past the INT4 gate failure, through
the memory and warmup stages into `25-quality-gsm8k-kv_bf16`. Throughput,
profiling and aggregation stayed blocked, since they need both arms.

## Resealing the inputs manifest

`inputs_manifest.json` binds the staged bytes to the configuration that
consumes them, so the move to bfloat16 invalidated it although not one staged
byte changed. The first smoke attempt failed in stage 00 for exactly that
reason. Staging is refused in the image and on any GPU runtime, and the volume
is mounted only there, so the fix is a reseal, run once on the pod after an
image that changes the config:

```bash
DGKV_INPUT_RESEAL_AUTHORIZED=1 python3 -m dgkv.int4_runtime.input_stage \
  --reseal --persistent-root /workspace/dgkv-data
```

It re-verifies the model snapshot and both dataset locks offline and rewrites
the manifest only when `config_contract_sha256` is the single differing field.

## Next actions

1. ~~Build the image~~: `19345fd1…` from `a7e5689`, recorded in
   `configs/h100-fp8-int4-pod.example.json`. (`bac44eaa…` failed smoke run 7
   at INT4 quality, `f3aec573…` smoke run 6 at stage 03; see above.)
2. ~~Run `--all --smoke` and the kernel profile~~: smoke run 8 passed all 30
   processes; INT4 `attention_core` is 4.75 ms per step and the INT4 backend
   makes no host syncs (see above).
3. ~~Run the formal `--all`~~: passed all 30 processes in 80.6 min
   (root `h100-fp8-int4-20260922T154223818859Z`).
4. Run the final benchmarks (top section) once the balance is topped up and
   the user says to start the pod; then write `docs/final-results.md`, the
   README, and the cleanup.
5. Optional, for throughput: cut INT4's host overhead, which is now its main
   cost. For example, attend the prefix and the current canvas in one FA4
   call, as `KV_BF16` does, rather than two calls and a merge.

## Measured timings

From the failed runs' `state.json` and the diagnostics. These are the only real
numbers that exist.

| Stage | Wall clock | Composition |
|---|---|---|
| `00-data-stage` | 93.2 s | SHA-256 of 27.24 GB over MooseFS at ~292 MB/s |
| `01-preflight` | 190.4 s | integrity ~71 s + model load 24.4 s + FlashInfer JIT autotune 21.7 s |
| `02-kernel-validation` | 130.8 s | Triton compile ~100–105 s |
| engine start (diagnostics) | 89–175 s | model load, autotune, warmup; the first load of a session is slowest |
| PG-19 generation, dense | 8.9–9.1 s | 135–143 denoising forwards |
| PG-19 generation, validation | 22.4 s | materialize plus FA4 per forward, before the parity comparison was added |
| PG-19 generation, packed reader | 300 s | the pre-rewrite kernel; the tiled reader is unmeasured |

Integrity re-hashing has been replaced by a size and mtime fingerprint between
stage 00 and the aggregate seal, which removes 30–80 minutes of pod time per
run. The full-run estimate stays a projection until the smoke run lands.

## Verified offline

- `uv run pytest`: 417 pass and 11 skip without `DGKV_PATCHED_VLLM_ROOT`. The
  skipped tests are the patched-vLLM modules.
- `tests/test_experiment_dry_run.py` drives the real orchestrator over the real
  30-process plan, including `--keep-going` and a sealed smoke root.
- `scripts/check_triton_kernels_cpu.py` runs the real kernels under Triton's
  interpreter against the NumPy oracle, plus five fault cases the reader must
  fail closed on.
- `scripts/audit_triton_kernel_resources.py` compiles the reader for sm_90a
  with the image's Triton and holds it to a register-spill budget.

## Open questions

1. **`min_tokens=512` is unproven.** Every diagnostic reached the 1,024-token
   cap, so the minimum-output contract has still never had to stop an EOS.
2. **Denoise step counts varied 34–36 across identical baseline runs**, and the
   diagnostics show the same spread (135, 143, 148). Unexplained; it puts
   run-to-run noise under any throughput difference.
3. **The spill-free reader's speed is unmeasured.** The offline audit proves
   the register change, not the time; the next smoke run's profile measures
   it.
4. **The tiled reader was 5.42x slower than `KV_BF16` end to end.** Most of
   that traces to register spilling in the global layers, now cut about five
   times. Whatever gap remains is still a property of this implementation, not
   of INT4 caching in principle, and must be reported that way.
5. **INT4 needs more denoising forwards than the dense path, and varies.**
   `KV_BF16` used 138 forwards in all three timed runs; `INT4_CANVAS256` used
   152, 148 and 144. Quantization appears to perturb the diffusion trajectory,
   and unlike the dense path it is not run-to-run deterministic. This is a
   quality-adjacent finding that the formal quality stages must speak to.

## Deliberately not fixed

Judged low risk; revisit only with evidence.

- The profile report hardcodes 30 layers. Correct while the model is pinned.
- Throughput stages are chained, so one failure blocks the rest of the chain.
- Profile PNG bytes are checksummed, so matplotlib drift across environments
  would break a later resume.
- `_write_profile_report` raises `IndexError` rather than a clean error on an
  empty table.

## Claims from the first audit that did not survive verification

Recorded so nobody re-chases them.

- **Division by zero in `derive_metrics`** — false. Every divisor is guarded.
- **O(n²) telemetry I/O in GSM8K** — negligible.
- **The profile report's `rel_tol=2e-4` is dangerously tight** — backwards;
  both sides derive from the same values summed in the same order.
- **The `{4096, 4352}` prefix-bucket trap** — closed by `min_tokens=512`.

## Environment gotchas

- `gh` through the mise shim hangs, including `gh --version`. Use the binary at
  `~/.local/share/mise/installs/gh/latest/gh_*/bin/gh`.
- `runpodctl pod update`, `start` and `stop` trip Claude Code's Bash permission
  classifier as "Modify Shared Resources"; `pod create` is blocked outright as a
  real-world transaction.
- A worker that exits still leaves its vLLM `EngineCore` alive holding the GPU.
  Ad-hoc scripts must kill the process group, as `_run_logged_command` does.
- `pkill -f <pattern>` over SSH matches the remote shell's own command line and
  kills the session. Kill by PID.
- A stopped pod stays bound to its host. `pod start` fails with "not enough
  free GPUs on the host machine" until that host frees one, even while the
  data center shows H100 stock. On 2026-09-24 neither pod host had a GPU from
  01:07 to 05:10 (UTC−3).
  - A new pod on the same volume can land on another host. Two attempts that
    night were stopped by RunPod within seconds of starting
    (`stopped_by_runpod`), each billing about a minute.
  - A watcher counts a pod as acquired only after it stays up 90 s, and caps
    what acquiring may spend.
- Claude Code's auto-mode classifier also blocks writing or editing a script
  that starts or creates pods; leaving auto mode lets the user approve it.
- Regenerate a vLLM patch with `git diff --abbrev=9 ...`: git's default
  7-character index abbreviations differ from the committed files.
