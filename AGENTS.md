# Repository rules

## Experiment strategy

- The main experiment evaluates persistent KV-cache quantization in DiffusionGemma on one NVIDIA H100: `KV_F16` versus `INT4_CANVAS256`.
- Use `google/diffusiongemma-26B-A4B-it` as the official model source and a real FP8 model artifact or reproducible FP8 conversion recipe. Pin the model revision, FP8 artifact/recipe, vLLM revision, PyTorch, CUDA, and FlashAttention versions before any measured run.
- Do not use the Q8_0 GGUF or llama.cpp as the main baseline. Preserve the existing A100/Q8_0/llama.cpp results and implementation as a preliminary experiment only.
- The target runtime is vLLM on `sm_90`. A patched vLLM fork or custom CUDA extension is expected for the INT4 cache path; keep all runtime changes versioned in this repository.
- Phase 2 lives in `src/dgkv/int4_runtime`, `configs/h100_fp8_int4.yaml`, and `docs/h100-fp8-int4-architecture.md`. Apply vLLM patches `0001` through `0005` in order. The custom backend stores signed packed nibbles and F16 scales, materializes the complete committed cache only in `INT4_DEQUANT_F16_VALIDATE`, and reads packed payloads directly in `INT4_CANVAS256`. Throughput remains ineligible until the H100 kernel, numerical, and mechanism-counter gates pass.
- Develop the H100 migration on `experiment/h100-fp8-int4` and preserve Git history. The earlier non-report-aligned H100 path was intentionally removed from the active tree; preserve the separate A100/Q8_0 preliminary artifacts unless the user explicitly retires them. Merge into `main` only after the new path is validated.
- Every new error during pod execution should be documented to improve further errors resolutions (learning).

## Durable project context

- When a durable project change affects future sessions—such as a structural change, research-direction decision, invariant, canonical command, artifact contract, or repeated correction—update the repository-root `AGENTS.md` in the same change.
- Before finishing any session, check whether such a change occurred. If it did:
  1. Update the relevant section;
  2. Remove obsolete guidance;
  3. Keep the rule concise and specific;
  4. Mention the update in the final summary.
- Keep transient run status, logs, blockers, and chat history in the relevant project documentation or artifact README. Do not put transient session logs in this file. Operational state — which stages have run, the current image digest and pod, measured timings, open questions — lives in `docs/h100-fp8-int4-run-status.md`; read it at the start of a session and update it when the state changes.
- When running shell commands, use `rtk` (e.g. `rtk git status`, `rtk pytest`, `rtk uv run ...`) to optimize CLI token usage.

## Terminology precision

- Describe every implementation by its observable mechanism and measurement scope. State the stored cache format, dequantization scope, attention backend, whether an F16 mirror exists, and whether the implementation is eligible for numerical validation, memory measurement, or throughput claims. Do not distinguish implementations only with relative adjectives.
- Preserve formal names such as `INT4_CANVAS256`, `KV_F16`, FA4, and configuration identifiers exactly as defined by their contracts.

## V1-test benchmark gate (Validated Baseline)

- The H100/FP8/vLLM **v1-test benchmark** is validated and closed (commit `fec3641`, image `ghcr.io/felipebocajr/diffusiongemma-kv-profiling@sha256:9598dbb85af58af3bd574ec880f19e78684124884ba35f440445b1ef27f3875f`).
- Verified artifacts: `artifacts/h100-fp8-v1-test-preflight`, `artifacts/h100-fp8-v1-test-smoke`, and `artifacts/h100-fp8-v1-test-benchmark`.
- Verified baseline performance on NVIDIA H100 80GB HBM3 (`sm_90`):
  - Attention backend: FlashAttention-4 (`vllm.v1.attention.backends.flash_attn.FlashAttentionBackend`, version 4).
  - Cache dtype: `float16` (`KV_F16`).
  - Prefill latency (4,096 tokens PG-19 test): 12.4 ms.
  - Denoising latency: 1.294 ms / forward step.
  - Median observed TPS: 5.912 tokens/s (early EOS hit at token 3).
  - Median derived report-style TPS: 66.453 tokens/s (TPF 0.0857).
  - Peak GPU memory: 74.59 GB (87.7%).
- Established runtime invariants:
  - FA4 dtype alignment: When `kv_cache_dtype` is `float16` or `fp16`, the engine `dtype` must be explicitly configured as `float16` so that Q, K, and V share the same dtype.
  - CPU release-audit importability: without an active GPU driver, vLLM omits `flash_attn_varlen_func` and exposes `vllm.triton_utils.tl` as `None`. Keep the DGKV backend module importable in that state; resolve the FA varlen entrypoint and import project Triton kernels only after the CUDA/FA4 availability checks during real backend construction.
  - Request ID matching: Telemetry loader must accept vLLM V2 UUID suffix format (`<request_id>-*`).
  - GPU telemetry: Telemetry must detect EOS tokens (`[1, 106, 50]`) on GPU to maintain exact token alignment without CPU readbacks or synchronization in the inference loop.
  - vLLM INT4 KV-cache page sizing: Both `FullAttentionSpec` and `SlidingWindowSpec` must calculate `real_page_size_bytes` using packed INT4 dimensions `self.block_size * self.num_kv_heads * ((self.head_size // 2) + (self.head_size_v // 2)) * get_dtype_size(self.dtype)` (32,768 bytes/block) rather than falling through to unpacked 16-bit sizing (65,536 bytes/block).
  - Triton sm_90 INT4 kernel invariants: Triton constants must use `tl.constexpr` at module level; launch grids must be 3D with `kind` and `kv_head` flattened on dim 0; reductions must use `tl.max(..., axis=1) > 0` rather than `tl.any`; tie-rounding during quantization division requires upcasting to `tl.float64`; dequantized values in `materialize_prefix` must be explicitly cast to `tl.float16` before RoPE rotation; and all Triton entrypoints (`apply_current_rope`, `quantize_store_groups`, `direct_prefix_attention`, `materialize_prefix_f16`) must early return on zero or negative token/query counts to prevent `cudaErrorInvalidValue`.
  - vLLM profile-forward handling: The pinned vLLM memory profiler calls attention with `attn_metadata=None` under `skip_attn=True`; the DGKV backend must zero-fill the supplied output and return before cache writes, mechanism counters, or attention kernels. This synthetic profiler guard is not an attention fallback; real scheduled forwards still require `DGKVInt4Metadata`.
  - Release and failure inspection: Every H100 image candidate and published digest must pass `python3 -m dgkv.int4_runtime.release_audit`; the explicit runner must repeat it before input/model loading, and stage `01-preflight` must bind it into the run before engine construction. Worker output must be mirrored live and persisted; each failed attempt must retain a hash-bound, credential-redacted report under its process directory so resume never erases the original cause.
  - Synthetic-request telemetry exclusion: vLLM drives the DGKV telemetry hooks for batches that are not measurable work, in two distinct shapes. `warmup_kernels` issues `_warmup_`-prefixed requests through `add_request`/`remove_request` without registering `prompt_len`; the memory profiler's `_dummy_run` invents `req_<n>_<uuid>` ids that reach the per-step hooks but never `add_request` at all. `DiffusionGemmaModelState.add_request` admits a request into the telemetry only when it also registers `prompt_len`, from one shared `is_synthetic` decision so the two can never drift apart; `remove_request` and both step hooks gate on `_DgkvV1Telemetry.tracks()`, which tests membership rather than a name prefix and therefore covers dummy runs too. Admitting either shape raises `dgkv telemetry prefix reconstruction mismatch` or leaks an undrained events list.
  - Prefix reconstruction validity: the `prefix_tokens != prompt_tokens + finalized_tokens` check reduces to `sum(query_tokens over prefill events) == prompt_len`, which holds only while `enable_prefix_caching` and `enable_chunked_prefill` are both `False`. Both are pinned by exact-equality assertions in `config.py`; enabling either one invalidates the assertion and must be resolved before the config changes.
  - Patched-lifecycle audit: text assertions over `patches/vllm/*.patch` and `compileall` cannot catch a lifecycle defect — patch 0005 introduced the reconstruction assertion against unguarded hooks and every text assertion still passed. `tests/test_dgkv_v1_lifecycle.py` extracts the telemetry class and the model-state hooks from a patched checkout and drives them on CPU; point `DGKV_PATCHED_VLLM_ROOT` at that checkout. Every new `raise` added to a vLLM patch requires a scenario there covering both the path that must trip it and the synthetic paths that must not.
  - Orchestration dry run: `tests/test_experiment_dry_run.py` substitutes `_run_logged_command` — the single seam where a worker subprocess is created — and drives the real `run_experiment` over the real 29-process plan on CPU, covering dependency validation, mid-plan failure, resume, and finalization. Use it before spending GPU time on any change to the inter-stage contract; it proves orchestration, not numerics.
  - Telemetry is strict JSONL: the loader parses one record per line and must not substitute escape sequences across the file. `json.dumps` writes an embedded newline as a two-character escape, so a global backslash-n substitution splits such a record and makes it unparseable. A test that wrote `json.dumps(...) + "\\n"` once made that substitution look necessary; the writer has always emitted a real newline.
  - Worker silence budget: `_run_logged_command` drains worker output on a reader thread and aborts a stage that has emitted nothing for `DGKV_WORKER_SILENCE_TIMEOUT_SECONDS` (default 1800; `0` disables). The budget measures inactivity, not total runtime, because a full GSM8K stage legitimately runs for hours. Without it a deadlocked engine hangs the whole run and keeps billing the pod.
  - Failed-attempt result quarantine: a worker that writes `result.json` and then dies, or whose result fails envelope validation, leaves the file on disk while the process is recorded `failed`. Resume refuses to bind such a file and never deletes it, so the root used to become permanently unresumable. `_record_attempt_failure` moves it to `failures/attempt_NN.result.json` and records the relative path under `latest_failure.quarantined_result`; evidence is retained and the stage can run again.
  - Worker teardown: an uncaught worker exception pins the live `LLM` in its traceback, and interpreter finalization then hung the stage-03 worker with 72 GB allocated. `experiment_worker.main` reports the traceback and leaves with `os._exit(1)`; `_run_logged_command` starts each worker in its own session and kills the whole process group after exit or timeout, so an orphaned EngineCore cannot keep the GPU or the stdout pipe.
  - Generation evidence first: `_run_generation_stage` writes `generation_attempt_NN.json` (token ids, finish reason, termination kind, telemetry) before any runtime-contract check can raise.
  - Validation-prefix window: FlashAttention aligns sliding windows bottom-right (`i + seqlen_k - seqlen_q`). `INT4_DEQUANT_F16_VALIDATE` passes only the committed prefix as K, so its window comes from `layout.validation_prefix_window`, which shifts the left edge by the query length. The raw `sliding_window - 1` admitted `query_len` out-of-window keys on every sliding layer. The direct reader and the NumPy reference use absolute positions and are unaffected.
  - Persistent volume path: the H100 network-volume root is `/workspace/dgkv-data`. `DGKV_PERSISTENT_ROOT` and `HF_HOME` must both resolve below that mounted non-overlay filesystem; artifact roots, staged models, datasets, and archives are never written to container storage.
- The gate requirement is satisfied. Proceed with Phase 2: INT4 implementation and validation.


## Scientific invariants

- The only cache modes in the main comparison are `KV_F16` and `INT4_CANVAS256`. Never substitute BF16 silently: if F16 is unsupported, document the evidence and rename the control consistently before collecting results.
- INT4 uses symmetric signed values in `[-7, 7]`, packs two values per byte, stores separate F16 per-channel K/V scales, and has no zero point.
- `group_size=256` is fixed. Do not add a `--group-size` option or an ablation, and reject any configuration that differs from 256.
- The requested format is project-specific. Do not replace it with vLLM's built-in `int4_per_token_head` or another scaling/layout scheme.
- Quantize normalized K before RoPE. Dequantize committed K and apply RoPE with its original positions on read. V does not receive RoPE.
- Prompt groups are contiguous chunks of at most 256 valid tokens. Each finalized 256-token canvas is its own group. Never infer group identity only from `position // 256`.
- A committed group is immutable. Never recompute its scales or rewrite its packed payload.
- Only causal PREFILL append may write the persistent cache. Active-canvas denoiser K/V is transient and must never be persisted or exported as committed cache.
- The main PG-19 generation contract is seed 42, a 512-token minimum, up to four 256-token canvases, at most 48 Entropy-Bound steps, and EOS honored from token 512 through the 1,024-token maximum. GSM8K and HumanEval keep natural EOS from token one (`min_tokens=0`).
- An INT4 numerical-validation implementation may dequantize the complete committed cache to F16 before attention, but results from that implementation are ineligible for throughput claims. Final throughput requires an attention/read implementation that consumes the packed INT4 payload and F16 scales without whole-cache F16 materialization, an F16 mirror, or attention fallback.
- The 1K/16K/64K/128K memory experiment reserves cache capacity only. It does not construct a long prompt and excludes activations, CUDA workspaces, allocator overhead, and fragmentation.
- Memory `total_bytes` is the exact logical tensor sum. Record `torch.cuda.memory_allocated()` and its non-negative allocator overhead separately; never require allocator-accounted bytes to equal the logical contract exactly.
- `dgkv_committed_tokens` is persistent reader metadata and belongs in the INT4 logical-capacity contract.
- The formal comparison runs eager in both `KV_F16` and `INT4_CANVAS256`; CUDA Graph measurements, if added, are a separate operational study.
- `INT4_CANVAS256` must keep committed-prefix state on GPU throughout the timed loop. CPU mirrors/readbacks of commit state, whole-cache F16 materialization, F16 shadows, attention fallback, and denoiser persistent writes make throughput ineligible.

## Final measurement protocol

- Complete the work in this order: validated H100/FP8 v1-test benchmark; INT4 numerical validation with complete committed-cache dequantization to F16 before attention; INT4 attention/read implementation that consumes packed INT4 payloads and F16 scales without whole-cache F16 materialization; then the final memory, throughput, numerical-error, and quality comparison.
- Throughput uses excluded F16 and INT4 warmups, followed by `F16, INT4, INT4, F16, F16, INT4` in independent sequential processes on the same Pod. The input prompt is a pinned 4,096-token instruction-framed PG-19 excerpt (`prompts/pg19_instruct_4096_redhat_fp8.json`) requesting a multi-section academic essay to exercise multi-canvas generation. EOS is honored; record finalized token counts and require the same termination contract for both modes rather than silently forcing 1,024 tokens. The *contract* is the sampling configuration — `min_tokens`, `max_tokens`, `ignore_eos`, `stop_token_ids` — and `_validate_main_generation_result` enforces it per result, fatally. Where each mode actually stops is a *result*: quantization changes the logits, so once EOS becomes eligible at `min_output_tokens` the two modes may legitimately terminate differently. `_termination_classes` records the observed kinds per mode and a `*_termination_diverged` flag in `summary.json` instead of aborting; it stays fatal only when a required mode has no termination evidence at all. Aborting on divergence used to discard a complete run at stage 28 over a result the experiment exists to measure.
- Report observed request throughput separately from derived throughput. Use `TPS_observed = finalized_output_tokens / generation_wall_time`; label `TPF / t_fwd_denoise` as derived TPS, not observed TPS. For report-style TPF, use `finalized_output_tokens / (denoising_forwards + canvases - 1)`.
- Detailed profiling must be separate from the six timed throughput processes. Add CUDA Events or NVTX only when needed to attribute kernel overhead; keep synchronization outside timed regions.
- Run exactly one schema-2 CUDA Event profile per mode after formal throughput, followed by the CPU-only `profile-report` stage so its CSVs and plots exist before quality runs. Canonical component times are `kv_attention_total`, `current_rope`, `current_fa4`, `packed_prefix_attention`, `attention_merge`, phase-classified INT4 writer time, and residual `step_other`; NVTX is auxiliary. Schema-1 telemetry remains readable only for archived results.
- Quality uses the official complete GSM8K test split with identical generation settings for both modes and per-example outputs. Accuracy/exact match and changed examples are required; McNemar or bootstrap analysis is optional unless the final claim requires statistical significance.
- Before the H100 run, prepare the pinned FP8 model and GSM8K lock from a separately authorized CPU staging checkout with `DGKV_INPUT_STAGING_AUTHORIZED=1 scripts/stage_h100_fp8_int4_inputs.sh --config <config> --persistent-root /workspace/dgkv-data`. The H100 experiment image deliberately rejects staging downloads; its runner is offline-only and fails before generation if its `inputs_manifest.json` is missing or invalid.
- The canonical explicit command is `/opt/dgkv/scripts/run_h100_fp8_int4_experiment.sh --all`; resume only a schema-v2 root created by the same image digest, source commit, config hash, and process plan. It runs preflight, kernel/numerical gates, eight capacity-only memory processes, two excluded warmups, six timed throughput processes, two separate profiling processes, one CPU-only profile report, two full GSM8K processes, two full HumanEval processes, and final aggregation. It never manages Pod lifecycle.
- A final artifact root contains exact per-process provenance and result hashes, `results/throughput.csv`, `results/memory.csv`, `results/profile.csv`, `results/profile_steps.csv`, `results/profile_components.csv`, `results/profile_summary.csv`, profile plots, `results/numerical_error.csv`, `results/quality_changed.jsonl`, `results/quality_humaneval_changed.jsonl`, `results/summary.json`, quality mechanism evidence, `run_manifest.json`, `state.json`, and `SHA256SUMS`. Checksums are generated only after state and logs are immutable, and must verify locally after retrieval.

## Validation and artifacts

Run from the repository root:

```bash
uv sync --locked --extra dev --extra notebook --extra h100
uv run ruff check .
uv run pytest
```

- CI must test the Python reference quantizer and metadata contracts, apply the maintained vLLM patches to the pinned revision, and build any custom extension required by the new runtime.
- The GPU image must compile CUDA code for `sm_90`, use a commit-addressed private GHCR tag, and record its immutable digest. The legacy `sm_80` llama.cpp build is not the validation target for the main experiment.
- Every measured run must record the repository commit, model and runtime revisions, FP8 recipe, resolved cache dtype, attention backend/version, GPU identity, configuration, raw logs/results, and checksums.
- No unexpected attention fallback, hidden F16 KV mirror, whole-cache F16 dequantization, CPU sampling, or transient denoiser-cache write is allowed in final performance results.

## Infrastructure safety

- Never create, start, stop, or terminate a RunPod Pod automatically from tests, notebooks, image entrypoints, or repository scripts.
- Never start inference at container boot. Execution requires an explicit CLI command or an explicit notebook opt-in.
- Before any billable RunPod action, re-check live H100 price and availability, volume, image digest, registry access, and the exact experiment command, then require explicit user authorization.
- If off-pod debugging, local patch development, or an image build/publish cycle is required, proactively warn the user about running GPU costs and request authorization to stop the Pod rather than letting it idle during development.
- GPU fixes belong in this repository and require a new image. Do not leave manual patches only on a Pod.
- Before terminating a Pod, retrieve every artifact, verify checksums locally, and confirm that the only copy is not on ephemeral storage.
