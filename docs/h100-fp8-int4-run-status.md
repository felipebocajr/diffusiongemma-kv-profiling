# H100 FP8 INT4 — run status

Operational state of the experiment. `AGENTS.md` holds the invariants and
`CLAUDE.md` the commands and architecture; this file holds what is true *right
now* and what to do next. Update it when the state changes.

Last updated: 2026-09-19, after the first stage-03 proving run.

## Where the experiment stands

**No process from stage 03 onward has ever passed on the GPU.** The run of 2026-09-18
(`artifacts/h100-fp8-int4-20260918T210542222407Z`) aborted at the start of
stage 03 with `dgkv telemetry prefix reconstruction mismatch`. The 2026-09-19
proving run below cleared that, generated the project's first tokens (INT4
validation only), and failed on `request_valid`. Every measurement and quality
benchmark is still unproven on real hardware.

Stage 02 passing is meaningful: the Triton kernels compile and validate on the
H100, and the INT4 cache allocated 766,613 tokens, 4× the F16 baseline.

### Proving run of 2026-09-19 (`h100-fp8-int4-20260919T040153868978Z`)

Stages 00–02 passed again. Stage 03 got past the old telemetry error and
**produced the first generated tokens of the project**, then failed. Pod time
04:00:10–04:25:02 UTC, about USD 1.45.

- Stage 03 runs only `INT4_DEQUANT_F16_VALIDATE`. The F16 engine seen at 04:04
  was stage 01 preflight, which builds an engine and generates nothing. **No
  `KV_F16` generation has ever run**; the first one is process 13.
- INT4 validation: 1,024 finalized tokens, 4 canvases, 192 denoising forwards
  (48/canvas, the step cap), 4 causal appends. It ran to the length limit, never
  EOS. `request_wall_seconds` 28.24. Counters: 0 fallbacks, 0 rewrites,
  0 denoiser writes, 0 invalid nibbles.
- Then `ExperimentWorkerError: INT4 metadata or packed payload was invalidated`
  (`request_valid` read back `False`).
- **The worker hung after raising** (72 GB, 0% GPU); the pod was stopped by hand.
  `state.json` still says `03 running` and no failure report exists. Do not
  resume this root. Evidence: `processes/03-numerical-validation/` on the volume.

#### Analysis after the run

- **Where `request_valid` dropped.** `causal_group_layer_writes = 480` is exactly
  the prefill (16 groups × 30 layers); none of the 4 canvas appends reserved a
  group. The flag therefore fell between prefill layer 0 and the first canvas
  append's reservation, not at the end of the request. The telemetry cannot
  narrow it further.
- **The kernels are not at fault in isolation.** Running the real Triton kernels
  under `TRITON_INTERPRET=1` with the real geometry (sliding 8×256, full 8×512,
  30 layers, `max_model_len` 5120) through prefill → denoise → append keeps the
  flag valid. Injecting one non-finite K value in the prefill reproduces the
  production signature exactly.
- **Leading, unproven hypothesis: FP16 overflow.** The checkpoint is bfloat16;
  vLLM casts it to float16 (`dtype` is pinned to float16 for `KV_F16`). vLLM
  refuses float16 for `gemma2`/`gemma3`/`gemma3_text` ("Numerical
  instability"); `diffusion_gemma` is not on that list, so the cast passed
  silently. A NaN/Inf in normalized K/V trips the writer's non-finite check,
  and would also explain a request that never emitted EOS. If confirmed, AGENTS
  requires documenting the evidence and renaming the control, not a silent BF16
  swap.
- **Separate defect fixed: validation-prefix window.** `INT4_DEQUANT_F16_VALIDATE`
  admitted 256 out-of-window keys per query on every sliding layer (FA aligns
  windows bottom-right). It would have broken stage 04 parity. Fixed via
  `layout.validation_prefix_window`.
- **Teardown hang fixed** (worker `os._exit`, orchestrator kills the process
  group), and the worker now writes `generation_attempt_NN.json` before any
  contract check, so the next failure shows the tokens themselves.

#### Next run

The fixes need a new image. Decoding `generation_attempt_01.json` from the next
stage-03 attempt tells whether the output is coherent text, which separates the
FP16 hypothesis from a metadata fault. A first-invalidation-site code in the
kernels would pin it directly, but needs a patch-0003 counter change.

### Second proving run of 2026-09-19 (`h100-fp8-int4-20260919T053147905624Z`)

Image `sha256:289eb17b…` (commit `ef8dd68`). Pod 05:30:44–05:44:38 UTC, about
USD 0.80. Stages 00–02 passed; stage 03 failed again on `request_valid=False`,
with the same signature (`causal_group_layer_writes` 480). The teardown fix
worked: the worker exited, the failure report was written
(`failures/attempt_01.json`), and the GPU was empty afterwards.

`generation_attempt_01.json`: 1,024 tokens, `finish_reason=length`, and the text
is **garbage from the first token** (multilingual word salad dominated by
" much" and " own"). The model is not producing language in this mode. This is
consistent with the FP16-overflow hypothesis but does not prove it: a corrupted
committed cache would also yield garbage. The discriminating experiment is a
`KV_F16` generation (no INT4 path) in float16, or the same prompt in bfloat16.

## Current release

| | |
|---|---|
| Branch | `experiment/h100-fp8-int4` |
| Source commit | `ef8dd68b705a56f17c8952b80d671cec8bbbbf7d` |
| Image digest | `sha256:289eb17b21d9e675ccd081897a94fe4d482a3922ab08f2653572de323ee48b89` |
| Pod | `d9okfzw1czn6cz`, **stopped**, already repointed to the digest above |
| Volume | `jyo5rzxwu0` (US-GA-2, 100 GB, ~72.7 GB free) |

The image build and CI both passed, including the full test suite and the
non-GPU release audit run twice — against the candidate and again against the
published digest.

## Next action: a short proving run

Stages 00–02 cost about 7 minutes of measured wall clock, so reaching the first
real generation is cheap. Run only:

```bash
/opt/dgkv/scripts/run_h100_fp8_int4_experiment.sh \
  --stage data --stage preflight --stage kernels --stage numerical
```

`numerical` selects both `03-numerical-validation` and `04-direct-parity`, so
this covers processes 00–04 in a fresh artifact root. It answers, for the first
time and for roughly USD 1.50–2.00:

- whether the synthetic-request fix actually clears stage 03 on hardware;
- whether `min_tokens=512` holds, and how each mode terminates;
- whether INT4 direct parity matches the validation reader.

Stop the pod as soon as it finishes. Do not reuse the pre-fix artifact root.

## Measured timings

From the failed run's `state.json`. These are the only real numbers that exist.

| Stage | Wall clock | Composition |
|---|---|---|
| `00-data-stage` | 93.2 s | SHA-256 of 27.24 GB over MooseFS at ~292 MB/s |
| `01-preflight` | 190.4 s | integrity ~71 s (warm page cache) + model load 24.4 s + FlashInfer JIT autotune 21.7 s |
| `02-kernel-validation` | 130.8 s | Triton compile ~100–105 s |

Triton output is cached in `/root/.triton/cache` and persists across stage
subprocesses, so only the first stage pays the compile. The 25 GiB free-space
floor is not a risk: the artifact root is ~3.5 MB.

**Full-run estimate: 4.5–5.5 h, about USD 16–19 at USD 3.49/h.** Startup
overhead is roughly 2.5–3 min per stage; the quality stages (24–27) dominate.
That split is a projection — no stage past 02 has ever been timed.

## Verified offline

Two CPU harnesses exist because patch-text assertions and `compileall` cannot
catch a lifecycle defect — that is exactly how the stage 03 bug reached the GPU.

- `tests/test_dgkv_v1_lifecycle.py` replays vLLM's real request lifecycle against
  the patched telemetry. Needs `DGKV_PATCHED_VLLM_ROOT`; see `CLAUDE.md`. Against
  the pre-fix tree it reproduces the production error.
- `tests/test_experiment_dry_run.py` drives the real `run_experiment` over the
  real 29-process plan, including mid-plan failure and resume.

## Open questions

1. **`min_tokens=512` is unproven.** The instruct prompt and the minimum-output
   contract both postdate the last generation that ran (`fec3641`, which emitted
   3 tokens from a raw prompt). The mechanism was reviewed line by line but has
   never executed.
2. **Denoise step counts varied 34–36 across identical baseline runs** — same
   prompt, seed 42, eager. The non-determinism is unexplained. It breaks nothing,
   but it puts run-to-run noise under any F16-vs-INT4 throughput difference.
3. **Schema-2 CUDA Event profiling has never produced data anywhere.** Stages
   21–23 are entirely unexercised, including the per-step layer-count checks and
   the 2% attention-total bounds.

## Deliberately not fixed

Judged low risk; revisit only with evidence.

- The profile report hardcodes 30 layers. Correct while the model is pinned.
- Throughput stages 15–20 are chained, so one failure blocks independent
  measurements. Resume makes this cheap now.
- Profile PNG bytes are checksummed, so matplotlib drift across environments
  would break a later resume.
- `_write_profile_report` raises `IndexError` rather than a clean error on an
  empty table.
- The HumanEval sandbox is a bare `subprocess.run` inheriting the environment.

## Claims from the first audit that did not survive verification

Recorded so nobody re-chases them.

- **Division by zero in `derive_metrics`** — false. Every divisor is guarded by
  an explicit `<= 0` check or by `_positive()`.
- **O(n²) telemetry I/O in GSM8K** — negligible. The file reaches ~415 KB; the
  re-reads total about 1 GB from page cache.
- **The profile report's `rel_tol=2e-4` is dangerously tight** — backwards. Both
  sides of that comparison derive from the same per-step values summed in the
  same order, so exact equality is expected and the tolerance is slack.
- **The `{4096, 4352}` prefix-bucket trap** — already closed by `min_tokens=512`,
  which guarantees at least two canvases.

## Environment gotchas

- `gh` through the mise shim hangs, including `gh --version`. Use the binary at
  `~/.local/share/mise/installs/gh/latest/gh_*/bin/gh`.
- `runpodctl pod update`, `start` and `stop` trip Claude Code's Bash permission
  classifier as "Modify Shared Resources". The RunPod skills under
  `~/.agents/skills/` carry `allowed-tools: Bash(runpodctl:*)`, which grants this
  in a session that loads them.
