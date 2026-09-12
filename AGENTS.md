# Repository rules

## Experiment strategy

- The main experiment evaluates persistent KV-cache quantization in DiffusionGemma on one NVIDIA H100: `KV_F16` versus `INT4_CANVAS256`.
- Use `google/diffusiongemma-26B-A4B-it` as the official model source and a real FP8 model artifact or reproducible FP8 conversion recipe. Pin the model revision, FP8 artifact/recipe, vLLM revision, PyTorch, CUDA, and FlashAttention versions before any measured run.
- Do not use the Q8_0 GGUF or llama.cpp as the main baseline. Preserve the existing A100/Q8_0/llama.cpp results and implementation as a preliminary experiment only.
- The target runtime is vLLM on `sm_90`. A patched vLLM fork or custom CUDA extension is expected for the INT4 cache path; keep all runtime changes versioned in this repository.
- Develop the H100 migration on `experiment/h100-fp8-int4` and preserve Git history. The earlier non-report-aligned H100 path was intentionally removed from the active tree; preserve the separate A100/Q8_0 preliminary artifacts unless the user explicitly retires them. Merge into `main` only after the new path is validated.

## V1-test benchmark gate

- Before implementing or benchmarking INT4, run the H100/FP8/vLLM **v1-test benchmark** with FlashAttention-4, GPU sampling, the pinned PG-19 `test` prompt, and the versioned telemetry patch.
- Use the pinned 4,096-token PG-19 input and generate at most 1,024 output tokens with EOS honored. Store the token IDs, source revision/index/offset, tokenizer hash, and content hash; do not synthesize or repeat prompt text.
- In one v1-test process, run one excluded warmup followed by three measured requests. Record finalized output tokens, generation wall time, observed TPS, denoising forwards, causal encoder forwards, TPF, derived TPS, GPU utilization, and the complete environment manifest.
- Before creating the H100, require a clean committed source tree, a successful locked local/CI validation, immutable GHCR digest, and an explicitly approved current price. The H100 must be one `sm_90` device with at least 80 GB and no fallback or interruptible substitute.
- Stage the complete pinned FP8 model on the persistent volume from a separately authorized CPU Pod. The H100 runner must require a checksum manifest, at least 25 GiB free on that volume, `HF_HOME` and artifacts under the mount, and `HF_HUB_OFFLINE=1` plus `TRANSFORMERS_OFFLINE=1`.
- Standard Hugging Face snapshots may link `snapshots/<revision>` files into that model cache's `blobs/` directory. Offline validation must allow only direct snapshot files or those same-model blob links; reject absolute paths, traversal, missing files, and every external target.
- Run `--preflight` in its own artifact first, then `--smoke` in another. Preflight initializes but does not generate; smoke is one non-timed generation that proves the telemetry, EOS, sampler, F16 cache and resolved FA4 path. Any failure blocks the timed process.
- Verify the resolved attention backend and version. Selecting a generic `FLASH_ATTN` backend is not sufficient evidence that FlashAttention-4 ran, and unexpected fallback invalidates the baseline.
- Verify that sampling stays on the GPU and that the hot loop has no logits readback or avoidable device synchronization such as `tensor.cpu()`, `tensor.numpy()`, or `logits.cpu()`.
- This is a methodological validation, not the complete/final F16-versus-INT4 benchmark and not a direct reproduction of the report's derived 1,456 TPS. Do not run GSM8K, paired significance tests, or the full memory experiment here. A CUDA-event profile may be run separately and must not contaminate the three timed requests.

## Scientific invariants

- The only cache modes in the main comparison are `KV_F16` and `INT4_CANVAS256`. Never substitute BF16 silently: if F16 is unsupported, document the evidence and rename the control consistently before collecting results.
- INT4 uses symmetric signed values in `[-7, 7]`, packs two values per byte, stores separate F16 per-channel K/V scales, and has no zero point.
- `group_size=256` is fixed. Do not add a `--group-size` option or an ablation, and reject any configuration that differs from 256.
- The requested format is project-specific. Do not replace it with vLLM's built-in `int4_per_token_head` or another scaling/layout scheme.
- Quantize normalized K before RoPE. Dequantize committed K and apply RoPE with its original positions on read. V does not receive RoPE.
- Prompt groups are contiguous chunks of at most 256 valid tokens. Each finalized 256-token canvas is its own group. Never infer group identity only from `position // 256`.
- A committed group is immutable. Never recompute its scales or rewrite its packed payload.
- Only causal PREFILL append may write the persistent cache. Active-canvas denoiser K/V is transient and must never be persisted or exported as committed cache.
- The generation contract is seed 42, up to four 256-token canvases, at most 48 Entropy-Bound steps, and EOS honored before the 1,024-token maximum.
- A correctness-only INT4 path may use a slow reference dequantization path, but it must be labeled non-performance. Final throughput requires a custom attention/read path without whole-cache F16 materialization, an F16 mirror, or attention fallback.
- The 1K/16K/64K/128K memory experiment reserves cache capacity only. It does not construct a long prompt and excludes activations, CUDA workspaces, allocator overhead, and fragmentation.

## Final measurement protocol

- Complete the work in this order: validated H100/FP8 v1-test benchmark, slow INT4 correctness reference, optimized INT4 path, then final memory/throughput/numerical-error/quality comparison.
- Throughput uses excluded F16 and INT4 warmups, followed by `F16, INT4, INT4, F16, F16, INT4` in independent sequential processes on the same Pod. EOS is honored; record finalized token counts and require the same termination contract for both modes rather than silently forcing 1,024 tokens.
- Report observed request throughput separately from derived throughput. Use `TPS_observed = finalized_output_tokens / generation_wall_time`; label `TPF / t_fwd_denoise` as derived TPS, not observed TPS. For report-style TPF, use `finalized_output_tokens / (denoising_forwards + canvases - 1)`.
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
