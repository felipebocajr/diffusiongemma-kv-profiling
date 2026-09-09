# Repository rules

## Scientific invariants

- The model is `diffusiongemma-26B-A4B-it-Q8_0.gguf` at the pinned Hugging Face revision in `configs/profile.yaml`.
- The only cache modes are `STANDARD_F16` and `INT4_CANVAS256`.
- INT4 uses symmetric signed values in `[-7, 7]`, packs two values per byte, stores separate F16 per-channel K/V scales, and has no zero point.
- `group_size=256` is fixed. Do not add a `--group-size` option or an ablation. Reject any configuration that differs from 256.
- Quantize normalized K before RoPE. Dequantize committed K and apply RoPE with its original positions on read. V does not receive RoPE.
- Prompt groups are contiguous chunks of at most 256 valid tokens. Each finalized 256-token canvas is its own group. Never infer group identity only from `position // 256`.
- A committed group is immutable. Never recompute its scales or rewrite its packed payload.
- Only causal PREFILL append may write the persistent cache. Active-canvas denoiser K/V is transient and must never be persisted or exported as committed cache.
- The generation contract is seed 42, four 256-token canvases, and at most 48 Entropy-Bound steps.
- Throughput uses excluded F16 and INT4 warmups, then `F16, INT4, INT4, F16, F16, INT4` in independent sequential processes. Fewer than 1,024 generated tokens invalidates a measured run.
- The 1K/16K/64K/128K memory experiment reserves cache capacity only. It does not construct a long prompt and excludes activations, CUDA workspaces, allocator overhead, and fragmentation.

## Validation

Run from the repository root:

```bash
uv sync --locked --extra dev --extra notebook
uv run ruff check .
uv run pytest
```

CI must also apply every patch to llama.cpp revision `ec5fbb4172905febe87edf2e5119eee4e2e80f85` and compile `llama-dgkv-profiler` plus `llama-dgkv-memory` with `GGML_CUDA=OFF`.

The manual image workflow must compile CUDA for `sm_80`, publish a commit-addressed private GHCR tag, and record its immutable digest.

## Infrastructure safety

- Never create, start, stop, or terminate a RunPod Pod automatically from tests, notebooks, image entrypoints, or repository scripts.
- Never start inference at container boot. Native execution requires an explicit CLI command or `DGKV_RUN_NATIVE=1` in a notebook.
- Before any billable RunPod action, re-check live price, availability, volume, image digest, and registry access, then require explicit user authorization.
- GPU fixes belong in this repository and require a new image. Do not leave manual patches only on a Pod.
