# H100 FP8 INT4 — run status

Operational state of the experiment. `AGENTS.md` holds the invariants and
`CLAUDE.md` the commands and architecture; this file holds what is true *right
now* and what to do next. Update it when the state changes.

Last updated: 2026-09-19, after the `0b9986aa` image build.

## Where the experiment stands

**26 of the 29 processes have never run on the GPU.** The run of 2026-09-18
(`artifacts/h100-fp8-int4-20260918T210542222407Z` on the volume) completed
`00-data-stage`, `01-preflight` and `02-kernel-validation`, then aborted at the
start of `03-numerical-validation` with
`RuntimeError: dgkv telemetry prefix reconstruction mismatch`. Everything from
stage 03 onward — every measurement, every quality benchmark — is unproven on
real hardware. **No execution has ever produced a generated token.**

Stage 02 passing is meaningful: the Triton kernels compile and validate on the
H100, and the INT4 cache allocated 766,613 tokens, 4× the F16 baseline.

## Current release

| | |
|---|---|
| Branch | `experiment/h100-fp8-int4` |
| Source commit | `0b9986aaddbfff138e332845b12b403e66064f82` |
| Image digest | `sha256:91a495113d5255f38f71bd109c65959f87fa90f388c5fc3c7b5c420ad12f7925` |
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
