# Throughput metrics and results, against the DiffusionGemma technical report

Every throughput number this project has produced, the method behind it, and
how it relates to the technical report. Written 2026-09-23. Operational state
lives in [`h100-fp8-int4-run-status.md`](h100-fp8-int4-run-status.md); this
file only explains what each number means.

> **Every number here predates the attention fix of 2026-09-24.** The pinned
> FA4 path ignored DiffusionGemma's per-request causal flag, so every prompt
> prefill and canvas commit attended bidirectionally. That inflated denoising
> steps, which lowered TPF and TPS and raised DNS, in both caches alike.
> INT4-versus-BF16 comparisons inside one run stay consistent; absolute TPF,
> TPS, and DNS are not the model's. See the run status for the fix and its
> rerun.

## Which number to cite

| Question | Number | How it was measured | Details |
|---|---|---|---|
| Does INT4 lose quality? | No detectable loss. GSM8K 0.9553 (BF16) against 0.9583 (INT4), McNemar p = 0.54. HumanEval 0.9451 against 0.9634, p = 0.45. | All 1,319 GSM8K and 164 HumanEval test examples, generated once per cache mode by the formal run of 2026-09-22 | §3.A |
| How much KV-cache memory does INT4 save? | 3.938× less at every capacity from 1,024 to 131,072 tokens | Exact byte count of the cache tensors each mode allocates (the formal run's memory stages) | §3.A |
| How much decode speed does INT4 cost? | 1.46× slower: 521 → 358 TPS by the report's method (TPF / t_fwd). Measured directly on the PG-19 prompt, prefill included, it is 1.52× (182.1 → 119.5 tokens per second). | Formal run. Both modes run in eager mode, vLLM's mode with CUDA graphs and torch.compile disabled, so the cache is the only difference. TPF from all GSM8K and HumanEval examples; t_fwd from the 4,096-token PG-19 prompt. | §2, §3.A |
| How fast is BF16 when vLLM runs it as deployed? | 1,302 TPS by the report's method | BF16 only, with CUDA graphs and torch.compile on (vLLM's default) and vLLM's Triton kernel for the mixture-of-experts layers. TPF from every fourth GSM8K and HumanEval example; t_fwd from the same PG-19 prompt. | §3.C, §3.D |
| What does the technical report claim? | 1,456 TPS averaged over seven benchmarks; ~1,974 TPS for GSM8K and HumanEval alone | Report, Section 6 (formula and t_fwd = 13.56 ms) and Table 4 (per-benchmark TPF and TPS, no thinking) | §1 |

Only the formal run compares BF16 with INT4. INT4 cannot run with CUDA graphs
as built, so the 1,302 TPS row is BF16 alone. It measures how much of the
distance to the report comes from the execution mode, and it is never used as
INT4's baseline (AGENTS.md).

## 1. The report's metrics

The report defines, per request (Section 3.4):

- **Total Tokens** (Eq. 7): valid tokens generated, up to and including the first EOS.
- **Total Denoising Steps** (Eq. 8): denoising forwards over all K canvases.
- **Effective Denoising Steps, DNS** (Eq. 9): steps per canvas, weighted by that canvas's valid tokens.
- **TPF** (Eq. 10): Total Tokens / (Total Denoising Steps + K − 1). The K − 1 term counts the
  forward that appends each finished canvas to the KV cache; the last canvas needs none.
- **TPS** (Eq. 12): TPF / t_fwd, where t_fwd is the time of one denoising step.

How the report composes its headline (Section 6):

- **t_fwd = 13.56 ms end to end** (12.63 ms of GPU kernels), timed once: one request, 4,096 input
  and 1,024 output tokens, H100, FP8, vLLM with CUDA graphs and asynchronous scheduling.
- **TPF = 19.74**, the mean of seven benchmarks' TPF (Table 3). In Table 4 each benchmark's TPF is
  the mean over its samples, not tokens pooled over forwards.
- **TPS = 19.74 / 13.56 ms = 1,456.** It combines a TPF measured on benchmarks with a t_fwd measured
  on a long prompt. No single request runs at exactly that rate.
- Table 4 (no thinking) gives GSM8K TPF 24.1 and TPS 1,966, HumanEval 24.3 and 1,981 (implied
  t_fwd ≈ 12.3 ms), accuracy 95.8 and 92.7.

## 2. How we compute them

**Canonical formulas for the research, identical to the report's:**

| Metric | Our implementation |
|---|---|
| TPF | `finalized_tokens / (denoising_forwards + causal_encoder_forwards − 1)` per request (Eq. 10); mean over a benchmark's requests; mean over benchmarks |
| t_fwd | Denoising-step time on the pinned 4,096-token PG-19 prompt with up to 1,024 output tokens |
| TPS | TPF / t_fwd, "the report's method" |

The TPF comes from every request of the GSM8K (1,319) and HumanEval (164) quality stages. Their
telemetry records tokens and forwards per request. The report averages seven benchmarks; we
have two, so our TPF is not directly comparable to its 19.74.

**Two ways to time t_fwd:**

| Name | Definition | Valid when |
|---|---|---|
| Host window (`t_fwd_denoise_seconds`) | Host wall time from launching a step's forward to the end of its sampling, averaged over denoising steps | Eager only, where the host is the bottleneck |
| **End to end (E2E)** | (request clock − prefill) / all forwards after prefill | Always; this is the report's "end to end" |

In the formal eager run the two agree within 4% (BF16 38.3 against 39.9 ms). Under CUDA graphs
nothing guarantees the host window covers a step. **Use E2E**; the formal `report.md` still uses
the host window.

**Numbers that exist but are not the report's metric:**

| Name | What it is | Why not |
|---|---|---|
| TPS observed | Tokens / request wall time on the PG-19 prompt, prefill included | Different metric: a single long-form request (TPF 7.4) with prefill; the report's TPS excludes prefill |
| `tps_report_style` in `results/throughput.csv` | PG-19 TPF / host-window t_fwd (BF16 193.7) | Right formula, wrong TPF: the report's TPF comes from benchmarks, not the long-form prompt |
| Pooled TPF | All tokens / all forwards of a benchmark (BF16: 16.77 over both) | Table 4 averages per sample |

**Known deviation in our TPF.** vLLM runs one discarded denoising step after an EOS-truncated
canvas, and our telemetry counts it. That lowers TPF against the report's definition. Without
the step, BF16 GSM8K TPF would be 19.31 instead of 17.87, and HumanEval 25.83 instead of 22.10.
We report the counted value.

## 3. Measurements

### A. Formal run, `KV_BF16` against `INT4_CANVAS256` (the research result)

- **Setup.** Root `h100-fp8-int4-20260922T154223818859Z`; image `19345fd1…`; RedHat FP8-dynamic
  checkpoint.
- **Execution.** Both modes run **eager** (no CUDA graphs, no torch.compile), so only the cache
  differs.
- **Samples.** Throughput: three PG-19 processes per mode. Quality: full GSM8K and HumanEval.

| | `KV_BF16` | `INT4_CANVAS256` | INT4 / BF16 |
|---|---:|---:|---:|
| TPF GSM8K (per request) | 17.87 | 18.07 | |
| TPF HumanEval (per request) | 22.10 | 21.32 | |
| Mean TPF | 19.99 | 19.69 | |
| t_fwd, host window (as in `report.md`) | 38.3 ms | 55.0 ms | 1.44× |
| t_fwd, E2E (median of 3) | 39.9 ms | 57.0 ms | 1.43× |
| **TPS, report's method, host window** | **521** | **358** | 0.69× |
| TPS, report's method, E2E | 501 | 345 | 0.69× |
| TPS observed on PG-19 (median) | 182.1 | 119.5 | 0.66× (1.52× slower) |
| GSM8K accuracy | 0.9553 | 0.9583 | McNemar p = 0.54 |
| HumanEval pass@1 | 0.9451 | 0.9634 | p = 0.45 |

- **The ratio is the result, not the absolute TPS.** Both modes pay the same eager overhead, so
  the INT4/BF16 ratio isolates the cache. Absolute TPS is ~3× below the report because eager
  execution leaves the GPU idle (B).
- **Quality matches the report** in the BF16 control: 95.5 against 95.8 on GSM8K, 94.5 against
  92.7 on HumanEval.

### B. Kernel profile, eager (where a step's time goes)

- **Source.** `diagnostics/kernel-profile-20260922T115823Z`: a torch-profiler trace of 10 denoising
  steps on the PG-19 prompt.
- **Metric.** GPU kernel time per step, the report's Figure 11 metric.

| Component (report's bars) | Report | `KV_BF16` | `INT4_CANVAS256` |
|---|---:|---:|---:|
| MoE experts | 4.66 ms | 7.18 | 7.16 |
| Sampling | 3.06 | 2.85 | 2.77 |
| Attention | 1.84 | 2.27 | 4.75 |
| Shared expert | 1.12 | 0.98 | 0.97 |
| Attention output projection | 1.06 | 0.61 | 0.60 |
| FFN norm + route | 0.64 | 0.90 | 0.89 |
| Other | 0.25 | 0.45 | 0.49 |
| **Kernel total** | **12.63** | **16.35** | **18.73** |

- **Where eager loses time.** The GPU works 16.35 ms of a ~41 ms BF16 step and idles the rest
  between ~1,650 kernel launches. That idle time, not kernel time, is most of the gap to the
  report and most of INT4's cost (more launches per layer).
- **Where the report is faster.** The MoE, 7.18 against 4.66 ms: vLLM's CUTLASS grouped GEMM
  (5.57 ms) plus routing, permutation and activation-quantization kernels.

### C. `KV_BF16` in vLLM's default mode (operational study)

- **Source.** `diagnostics/bf16-default-mode-20260922T231008Z`.
- **Change.** Only `enforce_eager=False`, which gives Inductor plus `FULL_AND_PIECEWISE` CUDA
  graphs: every 256-token step replays one full graph.
- **Samples.** PG-19 (3 timed runs) plus every fourth GSM8K (330) and HumanEval (41) example.
- **Pairing.** Quality and TPF are paired with the same examples of the formal run.

| | Eager (formal, same subsets) | Default mode |
|---|---:|---:|
| t_fwd E2E, PG-19 | 39.9 ms | **16.3 ms** |
| t_fwd GPU (CUDA Events) | — | 15.8 ms |
| TPF GSM8K / HumanEval (subsets) | 17.71 / 23.19 | 17.90 / 22.76 |
| **TPS, report's method** | 513 | **1,245** |
| GSM8K / HumanEval accuracy (subsets) | 0.9636 / 0.9512 | 0.9485 / 0.9024 (p = 0.23 / 0.5) |

- **Speedup.** 2.30× against an eager control in the same session.
- **TPF.** The execution mode does not change it.

### D. Triton MoE kernel in default mode (operational study, current best)

- **Source.** `diagnostics/bf16-default-mode-20260923T000821Z`.
- **Change.** As C, plus `moe_backend="triton"`.
- **Control.** vLLM's automatic kernel (`VLLM_CUTLASS`), timed in the same session.

| | Automatic (CUTLASS) | Triton |
|---|---:|---:|
| t_fwd E2E, PG-19 | 16.35 ms | **15.43 ms** |
| t_fwd GPU | 15.70 ms | 14.89 ms |
| TPF GSM8K / HumanEval (subsets) | 17.90 / 22.76 (C) | 18.21 / 21.97 |
| **TPS, report's method** | 1,245 (C) | **1,302** |
| GSM8K / HumanEval accuracy (subsets) | 0.9485 / 0.9024 (C) | 0.9606 / 0.9024 |

vLLM picks CUTLASS by a fixed priority order, not by measuring it; Triton is 1.06× faster per
forward.

### E. Is our FP8 checkpoint the report's? (desk check, no pod time)

- **The report's FP8.** The report says only "H100, FP8". The vLLM blog it cites names
  compressed-tensors FP8 checkpoints (RedHat's among them). Its H100 benchmark served a
  compressed-tensors FP8 checkpoint from Google's staging org and measured 1,008 generation tok/s.
- **Identical inputs.** Tokenizer and generation config are identical to Google's. The chat
  templates render our prompts identically.
- **Identical sampler.** vLLM's sampler matches the transformers reference.
- **Conclusion.** Nothing indicates the checkpoint explains the gap.

## 4. From our numbers to the report's

TPS by the report's method on GSM8K and HumanEval (subsets from C onwards):

| Step | TPS | Factor | What changed |
|---|---:|---:|---|
| Formal run, eager | 513 | | Research configuration |
| + vLLM default mode (graphs, compile) | 1,245 | 2.43× | Host launch overhead removed |
| + Triton MoE kernel | 1,302 | 1.05× | Faster MoE |
| Report, Table 4 (same two benchmarks) | ~1,974 | 1.52× | Still open |

The remaining 1.52× is t_fwd times TPF, 1.26 × 1.20:

- **t_fwd (1.26×).** 15.43 ms against the ~12.3 ms that Table 4 implies (24.2 / 1,974). Against the
  headline's 13.56 ms it is 1.14×. The GPU step is 14.89 against 12.63 ms; the report's MoE runs at
  the memory-bandwidth floor (~4.5 ms), ours above it.
- **TPF (1.20×).** Mostly GSM8K: 18.2 against 24.1. HumanEval already matches once the discarded
  post-EOS step is removed. Open hypotheses: GSM8K prompt wording, FP8 noise delaying the entropy
  stop. The BF16 base-model test that would separate them was declined.

## 5. Guidance for the research

- **Formulas.** Report TPF, t_fwd and TPS exactly as in Section 2: Eq. 10 per request, averaged
  per benchmark and then across benchmarks; t_fwd on the 4,096-token PG-19 prompt; TPS = TPF /
  t_fwd. Name the benchmarks, since the report's 19.74 averages seven and ours two.
- **Timing.** Time t_fwd end to end (request clock less prefill), as the report does. The formal
  `report.md` uses the host window (521/358); E2E gives 501/345, the same ratio.
- **The comparison.** BF16 against INT4 is the formal eager run. Present absolute TPS with its
  execution mode stated. Present the default-mode BF16 (1,302) as deployment context, never as
  the INT4 baseline: INT4 cannot run under CUDA graphs as built.
- **Never cite as the report's TPS:** TPS observed, `tps_report_style` from `throughput.csv`,
  pooled TPF, or the host window under graphs.
