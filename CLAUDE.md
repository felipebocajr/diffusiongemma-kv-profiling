# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Read AGENTS.md first

[`AGENTS.md`](AGENTS.md) is the authoritative source for this project's scientific invariants,
runtime invariants, measurement protocol, and infrastructure-safety rules. It is short and it is
binding — read it before changing anything. This file covers only commands and the architectural
picture that takes several files to assemble.

Its own rule: when a durable change lands (a structural change, an invariant, a canonical command,
an artifact contract, a repeated correction), update `AGENTS.md` in the same change.

The research's results are in [`docs/final-results.md`](docs/final-results.md); the README
summarizes them. Then read [`docs/h100-fp8-int4-run-status.md`](docs/h100-fp8-int4-run-status.md) for where the
experiment actually stands: which stages have ever run, the current image digest and pod, the
measured stage timings, what is still unproven, and which earlier audit claims turned out to be
wrong. Update it when the state changes.

## Commands

```bash
uv sync --locked --extra dev --extra h100
uv run ruff check .
uv run pytest
uv run pytest tests/test_int4_runtime_reference.py::test_paged_read_handles_noncontiguous_physical_blocks
```

The suite is CPU-only and has no GPU-gated tests — GPU behaviour is covered by source/AST
assertions, fake `torch`/`vllm`/`triton` module injection, and NumPy re-implementations of the
Triton kernel arithmetic. `--strict-markers` is on, so register any new marker in
[`tests/conftest.py`](tests/conftest.py).

Three modules need a patched vLLM checkout and skip without one —
`tests/test_dgkv_v1_lifecycle.py` for the telemetry lifecycle,
`tests/test_gemma4_int4_rope_contract.py` for the pre-RoPE K contract, and
`tests/test_fa4_causal_contract.py` for the causal-flag rule of patch `0006`:

```bash
# Build the tree the image builds, then point the audit at it.
git clone --filter=blob:none https://github.com/vllm-project/vllm.git /tmp/vllm
git -C /tmp/vllm fetch --depth=1 origin ee0da84ab9e04ac7610e28580af62c365e898389
git -C /tmp/vllm checkout --detach ee0da84ab9e04ac7610e28580af62c365e898389
# Absolute paths: `git -C` would resolve a relative one inside /tmp/vllm.
for p in "$PWD"/patches/vllm/000*.patch; do git -C /tmp/vllm apply "$p"; done

DGKV_PATCHED_VLLM_ROOT=/tmp/vllm uv run pytest -m patched_vllm
```

The Triton kernels also run on CPU through Triton's interpreter, against the
NumPy oracle, before any pod time is spent. It needs torch and triton, which
the dev environment does not install:

```bash
uv venv .venv-kernels
VIRTUAL_ENV=.venv-kernels uv pip install torch --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV=.venv-kernels uv pip install triton numpy
./.venv-kernels/bin/python scripts/check_triton_kernels_cpu.py
```

Two interpreter quirks are load-bearing and documented in that script: `tl.dot`
returns garbage for bfloat16, so the tiled reader is checked in float16, and
float32-to-bfloat16 conversion truncates instead of rounding to nearest even.

The interpreter proves numerics, not speed. Register allocation is decided by
the compiler, so the kernels are also compiled for sm_90a on CPU. This uses
Triton pinned to the image's 3.6.0, whose bundled `ptxas` is the one the pod
uses. The audit fails when the tiled reader's key loop spills beyond budget or
when the timed path's prefix rebuild uses any local memory; `--sweep` compares
alternative reader launch configurations:

```bash
uv venv .venv-triton36
VIRTUAL_ENV=.venv-triton36 uv pip install triton==3.6.0 numpy
./.venv-triton36/bin/python scripts/audit_triton_kernel_resources.py
```

On a pod, `python3 /opt/dgkv/scripts/bench_packed_reader.py` times both prefix
reads without loading the model: the timed rebuilt path against the
materialized reference, and the tiled reader's launch grid. It is a tuning
diagnostic, not a result. `scripts/bench_prefix_rebuild.py` is the go/no-go
diagnostic that projected the rebuilt path on the older image, and
`scripts/probe_prefix_fail_closed.py` measured why a poisoned row must carry
its NaN in V: FA4 drops a split whose softmax sum is NaN.

The timed prefix read lives in three places: `rebuild_prefix_chunk` in
`triton_kernels.py`, the chunk loop in `prefix_attention.py`, and
`DGKVInt4Impl._direct_prefix` in `vllm_backend.py`. `layout.py` holds the
chunk planning and its pure-Python oracle, which `tests/test_prefix_attention.py`
checks against dense attention with FlashAttention's window alignment emulated.

Where a denoise step's GPU time goes, per component, comes from a torch-profiler
trace. The capture script is committed and copied to the pod, not baked into the
image; the analyzer runs locally on the fetched directory:

```bash
# On the pod, detached, with the container environment loaded by the driver.
# The MoE kernel defaults to the final run's (Triton); --moe-backend default keeps vLLM's:
SCRIPT_COMMIT=<sha> DGKV_RUN=kernel-profile setsid nohup \
  bash /workspace/dgkv-data/diagnostics/final_run_on_pod.sh [--output DIR] >/dev/null 2>&1 </dev/null &
# Locally, after scripts/fetch_h100_artifacts.sh:
uv run python -m dgkv.int4_runtime.kernel_profile <kernel-profile-dir> --markdown out.md
```

`KV_BF16` in vLLM's default compile-and-graph mode is an operational study beside
the formal eager comparison, never part of it. The capture script is copied to the
pod like the profiler; the report pairs it with the formal run locally:

```bash
python3 /workspace/dgkv-data/diagnostics/measure_bf16_default_mode.py --script-commit <sha>
uv run python scripts/report_bf16_default_mode.py <bf16-default-mode-dir> --formal-root <formal-root>
```

The research's final result comes from a separate committed script copied to the pod, not from
the 30-process plan. It runs thinking-mode GSM8K and HumanEval in full, in three configurations,
behind two gates: the FA4 causal gate (`src/dgkv/int4_runtime/causal_gate.py`), which needs no
engine, and the INT4 reader-parity gate. It is resumable: a rerun with `--resume <root>` skips
finished executions and recorded examples. The report renders Table 4 locally, refuses a run
without the causal gate, and renders the one pre-fix final run only with `--pre-fix`:

```bash
# On the pod, detached. Progress goes to /workspace/dgkv-data/diagnostics/final-run.status:
SCRIPT_COMMIT=<sha> setsid nohup bash /workspace/dgkv-data/diagnostics/final_run_on_pod.sh \
  [--resume <root>] >/dev/null 2>&1 </dev/null &
# Locally, after scripts/fetch_h100_artifacts.sh:
uv run python scripts/report_final_run.py <final-run-root> --formal-root <formal-root> \
  --markdown report.md --csv-dir results/
```

The pinned vLLM's FA4 path ignored the per-request causal flag, so prefill and canvas commits ran
bidirectionally; patch `0006` and the FA4 overlay fix it (see `AGENTS.md`). The attention
diagnostic that found it reruns a final run's `bf16-eager` on Triton attention, which applies the
flag, over every fourth GSM8K example and every second HumanEval task. It is copied to the pod
beside `run_final_benchmarks.py`, whose code it reuses, and started by the same driver. Its
2026-09-24 run is the reference a fixed final run's FA4 `bf16-eager` must reproduce; the report
pairs the two:

```bash
# On the pod. Progress goes to /workspace/dgkv-data/diagnostics/attention-causality.status:
SCRIPT_COMMIT=<sha> DGKV_RUN=attention-causality setsid nohup \
  bash /workspace/dgkv-data/diagnostics/final_run_on_pod.sh [--resume <root>] >/dev/null 2>&1 </dev/null &
# Locally:
uv run python scripts/report_attention_diagnostic.py <attention-causality-root> \
  --final-root <final-run-root> [--study-root <bf16-default-mode-root>] --markdown out.md
```

CPU diagnostics that need neither GPU nor model:

```bash
python3 -m dgkv.int4_runtime.release_audit --config configs/h100_fp8_int4.yaml
python3 -m dgkv.int4_runtime.failure_inspection --artifact-root <artifact-root>
```

## Architecture

### The vLLM runtime lives in patches, not in the tree

The INT4 cache path is implemented partly in `src/dgkv/int4_runtime/` and partly as six ordered
overlays in `patches/vllm/`, applied at image build to vLLM `0.24.0` pinned at commit
`ee0da84ab9e04ac7610e28580af62c365e898389`. `0001` telemetry, `0002` cache contract, `0003` EOS and
scheduler metadata, `0004` minimum-output contract, `0005` profile breakdown, `0006` upstream fixes
for the per-request causal flag (vllm#46659, vllm#51994) and the stopping rule's argmax check
(vLLM b136cc2). Patch `0006` changes both cache paths, so it also rewrites
`vllm/v1/attention/backends/flash_attn.py`, which the image verifies and installs like the others.

**To change patched code, do not hand-edit the `.patch` files.** Apply the series to a pinned
checkout as git commits, edit the relevant layer, `cherry-pick` the later layers so their context
rebases, then regenerate each file with
`git diff --abbrev=9 --src-prefix=i/ --dst-prefix=w/ <prev> <cur>` (`--abbrev=9` reproduces the
committed files byte for byte). Patch `0002` carries a hand-written header
comment block above its first `diff --git` line that `git diff` will not reproduce — re-prepend it.
A past commit had to repair malformed hunk headers from hand-editing.

FlashAttention-4 is not in vLLM's tree: vLLM builds its CuTe DSL Python sources from
vllm-project/flash-attention at the `GIT_TAG` in `cmake/external_projects/vllm_flash_attn.cmake`
(`803020a8…` for the pin) and installs them as `vllm/vllm_flash_attn/cute/`, rewriting every
`flash_attn.cute` to `vllm.vllm_flash_attn.cute`. `patches/flash-attention/0001` is upstream
flash-attention#154 against that commit. The image proves the installed `mask.py` equals the
rewritten pinned source, applies the patch to a clone, and installs the rewritten result; CI checks
that it applies. No CUDA is recompiled: FA4 compiles its kernels in-process.

The patches inject strict `raise RuntimeError` invariants into vLLM's hot request lifecycle. vLLM
drives those same hooks with synthetic batches — `warmup_kernels` issues `_warmup_`-prefixed
requests, and the memory profiler's `_dummy_run` invents `req_<n>_<uuid>` ids that never reach
`add_request`. Any new assertion must be checked against both shapes; see the synthetic-request
invariants in `AGENTS.md`.

### Three layers of execution

1. `scripts/run_h100_fp8_int4_experiment.sh` — pure gating, no orchestration. Enforces the
   persistent-mount, image-digest, and offline environment, then execs the orchestrator.
2. `src/dgkv/int4_runtime/experiment.py` — the CPU parent. Builds the canonical 30-process plan,
   owns `run_manifest.json`, `state.json`, the flock, and `SHA256SUMS`.
3. `src/dgkv/int4_runtime/experiment_worker.py` — one fresh OS subprocess, CUDA context, and vLLM
   engine **per stage**, never reused.

The plan is a DAG of 30 processes, not a chain: `KV_BF16`-only work depends on
the stage-02 baseline generation, INT4-only work on the `03`–`05` INT4 gates,
and only throughput, profiling, and aggregation need both. `--keep-going`
finishes every unblocked branch after a failure; `--smoke` runs all 30
processes over 8 GSM8K and 4 HumanEval examples in an `h100-fp8-int4-smoke-*`
root whose results can never be read as formal.

Stages depend on each other through `result.json` envelopes that are hash-bound to the image digest,
source commit, config hash, and process-plan hash. `_ensure_predecessors_complete` re-validates
predecessors recursively, so a late stage re-verifies every earlier artifact. The run stops on first
failure, never retries, and each failed attempt keeps an immutable redacted report under
`processes/<id>/failures/`.

### Testing orchestration without a GPU

`_run_logged_command` in `experiment.py` is the single seam where a worker subprocess is created.
[`tests/test_experiment_dry_run.py`](tests/test_experiment_dry_run.py) substitutes it and drives the
real `run_experiment` over the real 30-process plan on CPU — full run, mid-plan failure, resume,
finalization. Use it before spending GPU time on any inter-stage contract change. It proves
orchestration, not numerics.

[`tests/test_dgkv_v1_lifecycle.py`](tests/test_dgkv_v1_lifecycle.py) is the equivalent for the
patched telemetry: it extracts the telemetry class and the model-state hooks from a patched checkout
and replays vLLM's real lifecycle sequences against list-backed stand-ins for the GPU tensors.
Patch-text assertions and `compileall` cannot catch a lifecycle defect; this can.

### CPU importability is a maintained property

`dgkv.int4_runtime.vllm_backend` must stay importable with no GPU, driver, or Triton, so the release
audit can call the real `DGKVInt4Impl.forward` on a CPU runner. FlashAttention's varlen entrypoint
and the project's Triton kernels are therefore imported lazily inside `DGKVInt4Impl.__init__`, after
the CUDA and `sm_90` checks. `triton_kernels.py` evaluates `tl.constexpr` at module scope and cannot
be imported when vLLM exposes `tl` as `None`.

### The configuration cannot be shrunk

[`src/dgkv/int4_runtime/config.py`](src/dgkv/int4_runtime/config.py) validates the pinned YAML by
exact equality: GSM8K must be 1,319 examples, HumanEval 164, `max_num_seqs` 1, the four memory
capacities and the six-element throughput order fixed, `enable_prefix_caching` and
`enable_chunked_prefill` both `False`, `enforce_eager` `True`, `model_dtype` `bfloat16`. Lowering
any value raises `INT4ConfigError` before the plan is built. Several runtime assertions are only
valid under those settings.

The one reduced-scale path is `--smoke`, and it is orchestration-level, not
configuration-level: the same pinned config runs, only the head of each quality
set is generated, and the run kind is bound into every process spec, the plan
hash, the artifact-root name, and `summary.json`.

### Numerical ground truth is CPU NumPy

`src/dgkv/int4_runtime/reference.py` and `src/dgkv/quantization.py` are the executable oracle the
Triton kernels are diffed against on the H100. They run fine locally and are the right place to
reason about the INT4 contract.

## Operating rules that bite

- **Never create, start, stop, or terminate a RunPod Pod** from tests, image entrypoints, or
  scripts. Any billable action needs a fresh live price/availability check and explicit user
  authorization. GPU fixes belong in this repository and require a new image — never leave a manual
  patch on a Pod.
- The H100 image is **offline-only**: `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, and it refuses
  staging downloads. Inputs are prepared beforehand from a separately authorized CPU staging
  checkout with `DGKV_INPUT_STAGING_AUTHORIZED=1 scripts/stage_h100_fp8_int4_inputs.sh`.
  A config edit invalidates `inputs_manifest.json` even when it cannot touch an input;
  rebind it in place with `DGKV_INPUT_RESEAL_AUTHORIZED=1 python3 -m dgkv.int4_runtime.input_stage
  --reseal --persistent-root /workspace/dgkv-data`, which downloads nothing and refuses any
  difference beyond the configuration contract.
- Changing any patch invalidates the published image digest in
  `configs/h100-fp8-int4-pod.example.json`; a new build is required before the next run.
- Everything persistent lives under `/workspace/dgkv-data`, never container storage.
- Artifacts live only on the volume until `scripts/fetch_h100_artifacts.sh --pod-id <id>`
  copies them here. Retrieve before stopping a Pod for the last time.
- `summary.json` is 33 keys of nested JSON and `state.json` is orchestration
  bookkeeping; render a run as prose and tables with
  `python3 scripts/report_h100_run.py <artifact-root> [--markdown out.md]`.

## Other agent configs

A `.codex/` directory exists in this repository, and user-level OpenAI Codex and Gemini CLI configs
exist on this machine. To bring over MCP servers, slash commands, subagents, skills, or instructions,
reply `/import` to scan and list what is importable, then `/import --yes=<digest>` with the digest
that scan prints. If `/import` is unavailable on this surface, run `claude import` from a terminal.
