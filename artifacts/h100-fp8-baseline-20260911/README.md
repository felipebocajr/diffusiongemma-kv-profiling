# H100 SXM FP8 baseline — 2026-09-11

Lean Phase 0 baseline for the native vLLM DiffusionGemma path. This run validates
the intended execution stack before introducing INT4 KV-cache changes.

## Runtime

- GPU: NVIDIA H100 80GB HBM3 (`sm_90`), RunPod Secure Cloud
- Model: `RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic`
- Model revision: `3b3dae4697494da5a290e9c0461954449e76c4f5`
- vLLM: `0.24.0`, V2 Model Runner
- PyTorch: `2.11.0+cu130`
- Attention: FlashAttention 4
- FP8 linear kernel: Cutlass FP8 through compressed-tensors
- Image: `ghcr.io/felipebocajr/diffusiongemma-kv-profiling@sha256:cda191d505f5e6cebdf4320b8941d25a345b4795212fcc2c4be30378f079d588`
- Source commit: `831bbf0a7e7860ec140f2ca9081235b2b547290c`

## Protocol

- Batch size: 1
- Input: 4096 tokens
- Output: exactly 1024 tokens (`ignore_eos=true`)
- Canvas length: 256
- Maximum denoising steps: 48
- Temperature: 0
- Seed: 42
- Warm-up: 1 excluded run
- Measurements: 3 runs

## Results

| Run | Generation time (s) | Throughput (tokens/s) |
| ---: | ---: | ---: |
| 1 | 2.5757 | 397.57 |
| 2 | 2.5232 | 405.83 |
| 3 | 2.2289 | 459.41 |

- Median throughput: **405.83 tokens/s**
- Range: **397.57–459.41 tokens/s**
- Median generation time: **2.5232 s**
- Mean sampled GPU utilization: **96.05%**
- Maximum sampled GPU utilization: **100%**
- Maximum sampled GPU memory: **69.53 GiB**

The three output files contain 1024 generated token IDs each and ended by the
configured length limit. `SHA256SUMS` verifies the manifest and measurement JSON
files. These numbers establish the local Phase 0 baseline; they should not be
treated as a direct reproduction of every protocol behind the technical report's
headline throughput.
