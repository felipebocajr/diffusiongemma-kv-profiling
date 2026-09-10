# Repository rules

## Experiment strategy

- The main experiment evaluates persistent KV-cache quantization in DiffusionGemma on one NVIDIA H100: `KV_F16` versus `INT4_CANVAS256`.
- Use `google/diffusiongemma-26B-A4B-it` as the official model source and a real FP8 model artifact or reproducible FP8 conversion recipe. Pin the model revision, FP8 artifact/recipe, vLLM revision, PyTorch, CUDA, and FlashAttention versions before any measured run.
- Do not use the Q8_0 GGUF or llama.cpp as the main baseline. Preserve the existing A100/Q8_0/llama.cpp results and implementation as a preliminary experiment only.
- The target runtime is vLLM on `sm_90`. A patched vLLM fork or custom CUDA extension is expected for the INT4 cache path; keep all runtime changes versioned in this repository.
- Develop the H100 migration on `experiment/h100-fp8-int4` and preserve history. Do not rewrite or discard preliminary artifacts; merge into `main` only after the new path is validated.

## Phase 0 baseline gate

- Before implementing or benchmarking INT4, run an unmodified H100/FP8/vLLM baseline with FlashAttention-4 and GPU sampling.
- Use one fixed 4,096-token input and request exactly 1,024 output tokens. Store the input token IDs or a content hash so the check is reproducible; a specific PG-19 sample is not required.
- In one baseline process, run one excluded warmup followed by three measured requests. Record output tokens, generation time, observed TPS, GPU utilization, and the complete environment manifest.
- Verify the resolved attention backend and version. Selecting a generic `FLASH_ATTN` backend is not sufficient evidence that FlashAttention-4 ran, and unexpected fallback invalidates the baseline.
- Verify that sampling stays on the GPU and that the hot loop has no logits readback or avoidable device synchronization such as `tensor.cpu()`, `tensor.numpy()`, or `logits.cpu()`.
- This phase is a technical gate, not a research result. Do not run GSM8K, paired significance tests, NVTX profiling, or the full memory experiment here. If performance remains far below the expected order of magnitude, diagnose the baseline before developing the INT4 kernel; do not require reproducing the report's derived 1,456 TPS exactly.

## Scientific invariants

- The only cache modes in the main comparison are `KV_F16` and `INT4_CANVAS256`. Never substitute BF16 silently: if F16 is unsupported, document the evidence and rename the control consistently before collecting results.
- INT4 uses symmetric signed values in `[-7, 7]`, packs two values per byte, stores separate F16 per-channel K/V scales, and has no zero point.
- `group_size=256` is fixed. Do not add a `--group-size` option or an ablation, and reject any configuration that differs from 256.
- The requested format is project-specific. Do not replace it with vLLM's built-in `int4_per_token_head` or another scaling/layout scheme.
- Quantize normalized K before RoPE. Dequantize committed K and apply RoPE with its original positions on read. V does not receive RoPE.
- Prompt groups are contiguous chunks of at most 256 valid tokens. Each finalized 256-token canvas is its own group. Never infer group identity only from `position // 256`.
- A committed group is immutable. Never recompute its scales or rewrite its packed payload.
- Only causal PREFILL append may write the persistent cache. Active-canvas denoiser K/V is transient and must never be persisted or exported as committed cache.
- The generation contract is seed 42, four 256-token canvases, and at most 48 Entropy-Bound steps.
- A correctness-only INT4 path may use a slow reference dequantization path, but it must be labeled non-performance. Final throughput requires a custom attention/read path without whole-cache F16 materialization, an F16 mirror, or attention fallback.
- The 1K/16K/64K/128K memory experiment reserves cache capacity only. It does not construct a long prompt and excludes activations, CUDA workspaces, allocator overhead, and fragmentation.

## Final measurement protocol

- Complete the work in this order: validated upstream FP8 baseline, slow INT4 correctness reference, optimized INT4 path, then final memory/throughput/numerical-error/quality comparison.
- Throughput uses excluded F16 and INT4 warmups, followed by `F16, INT4, INT4, F16, F16, INT4` in independent sequential processes on the same Pod. Fewer than 1,024 generated tokens invalidates a measured run.
- Report observed request throughput separately from derived throughput. Use `TPS_observed = output_tokens / generation_time`; label `TPF / t_fwd` as derived TPS, not observed TPS.
- Detailed profiling must be separate from the six timed throughput processes. Add CUDA Events or NVTX only when needed to attribute kernel overhead; keep synchronization outside timed regions.
- Quality uses the official complete GSM8K test split with identical generation settings for both modes and per-example outputs. Accuracy/exact match and changed examples are required; McNemar or bootstrap analysis is optional unless the final claim requires statistical significance.

## Validation and artifacts

Run from the repository root:

```bash
uv sync --extra dev --extra notebook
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
- GPU fixes belong in this repository and require a new image. Do not leave manual patches only on a Pod.
- Before terminating a Pod, retrieve every artifact, verify checksums locally, and confirm that the only copy is not on ephemeral storage.
