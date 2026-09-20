# H100 FP8 INT4 — run status

Operational state of the experiment. `AGENTS.md` holds the invariants and
`CLAUDE.md` the commands and architecture; this file holds what is true *right
now* and what to do next. Update it when the state changes.

Last updated: 2026-09-20, after adding the offline inputs-manifest reseal that
the first smoke attempt required.

## Where the experiment stands

**No process from stage 03 onward has ever passed on the GPU**, and no formal
result exists. Two proving runs of 2026-09-19 failed in the INT4 validation
stage; the pod diagnostics below identified two independent defects, both now
fixed, and a third finding that reshapes the throughput comparison.

The plan is now 30 processes (the `KV_BF16` baseline generation is new), the
control is `KV_BF16` rather than `KV_F16`, and a `--smoke` run exercises every
stage type before the formal run.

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
| Source commit | `0a6d6b354be6a5719bda60f014d04d4f54f0664e` |
| Image digest | `sha256:b909d6e6a3d748bd58030ba51ec712197fe936f5f0aa7d18f6a78817c3a69dbe` |
| Previous image | `sha256:289eb17b21d9e675ccd081897a94fe4d482a3922ab08f2653572de323ee48b89` (commit `ef8dd68`), the last one that ever ran |
| Pod | `d9okfzw1czn6cz`, **stopped** |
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

1. Build the image from the current tree and update the digest here and in
   `configs/h100-fp8-int4-pod.example.json`.
2. Reseal the inputs manifest on the pod, once, for the bfloat16 contract.
3. `--all --smoke` (about 45–60 min): the first execution of stages 21 through
   29 anywhere, plus the first run of the rewritten reader, the reader-parity
   gate, the chat-template quality prompts, and the aggregate statistics.
   Inspect the baseline and INT4 texts, `results/reader_parity.csv`, and
   `summary.json` before going further.
4. `--all` for the formal run, then retrieve the artifacts, verify
   `SHA256SUMS` locally, and stop the pod.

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

- `uv run pytest`: 424 tests, including the patched-vLLM modules when
  `DGKV_PATCHED_VLLM_ROOT` is set.
- `tests/test_experiment_dry_run.py` drives the real orchestrator over the real
  30-process plan, including `--keep-going` and a sealed smoke root.
- `scripts/check_triton_kernels_cpu.py` runs the real kernels under Triton's
  interpreter against the NumPy oracle.

## Open questions

1. **`min_tokens=512` is unproven.** Every diagnostic reached the 1,024-token
   cap, so the minimum-output contract has still never had to stop an EOS.
2. **Denoise step counts varied 34–36 across identical baseline runs**, and the
   diagnostics show the same spread (135, 143, 148). Unexplained; it puts
   run-to-run noise under any throughput difference.
3. **Schema-2 CUDA Event profiling has never produced data anywhere.** Stages
   22 through 24 are unexercised until the smoke run.
4. **The rewritten reader is 5.42x slower than FlashAttention.** Measured, not
   unknown. The throughput result is therefore about this implementation, not
   about INT4 caching in principle, and must be reported that way.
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
