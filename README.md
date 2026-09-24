# Persistent INT4 KV cache for DiffusionGemma on one H100

This repository asks whether a discrete diffusion language model's persistent
(committed) KV cache can be stored in 4 bits, grouped by the model's own
256-token generation canvas. It measures what that saves in memory and costs in
quality and speed.

The model is DiffusionGemma 26B-A4B, running on vLLM 0.24.0 with FlashAttention-4
on one NVIDIA H100. The weights are FP8 and the activations native bfloat16. Two
caches are compared:
- **`KV_BF16`:** vLLM's native bfloat16 cache;
- **`INT4_CANVAS256`:** this project's canvas-aligned, pre-RoPE, symmetric INT4
  cache.

**Results: [`docs/final-results.md`](docs/final-results.md).**

## Results

Thinking-mode GSM8K (1,319) and HumanEval (164), complete, pass@1; run of
2026-09-24.

| Configuration | GSM8K | HumanEval | TPF (GSM8K) | DNS (GSM8K) | t_fwd | KV memory at 128K tokens |
|---|---:|---:|---:|---:|---:|---:|
| `KV_BF16`, vLLM default mode (CUDA graphs) | 96.8% | 97.6% | 23.14 | 9.72 | 14.97 ms | 29.53 GB |
| `KV_BF16`, eager | 97.0% | 98.2% | 23.16 | 9.70 | 37.74 ms | 29.53 GB |
| `INT4_CANVAS256`, eager | 96.4% | 95.7% | 22.53 | 10.00 | 55.40 ms | 7.50 GB |
| Technical report, Think | 96.3% | 94.5% | 23.2 | 9.1 | 13.56 ms | — |

- **Memory:** INT4 uses 3.94× less KV-cache memory.
- **Quality:** the paired accuracy change is not significant (GSM8K −0.7 pp,
  p = 0.11; HumanEval −2.4 pp, p = 0.29).
- **Speed:** an eager INT4 forward takes 1.47× as long as an eager BF16 one. Most of
  the gap is host launch overhead: GPU kernel time differs by only 1.16×.
- **INT4 under CUDA graphs** is not measured yet.

**The causal-flag defect.** Reproducing the report's tokens per forward (TPF) and
denoising steps (DNS) required fixing the pinned vLLM. Its FlashAttention-4 path
ignored DiffusionGemma's per-request causal flag, so every prefill and canvas
commit attended bidirectionally. Patch `0006` and a FlashAttention-4 overlay fix
it, backed by a kernel-level gate. [`docs/final-results.md`](docs/final-results.md)
tells the story.

## Documents

| Document | What it holds |
|---|---|
| [`docs/final-results.md`](docs/final-results.md) | The final results, their protocol, validity checks, and limitations |
| [`docs/h100-fp8-int4-architecture.md`](docs/h100-fp8-int4-architecture.md) | The INT4 cache format, tensor placement, and the write and read paths |
| [`docs/h100-fp8-int4-run-status.md`](docs/h100-fp8-int4-run-status.md) | Every run and diagnostic, in order, with the defects found and fixed |
| [`AGENTS.md`](AGENTS.md) | Scientific, runtime, and infrastructure invariants |
| [`CLAUDE.md`](CLAUDE.md) | Commands and the architecture that spans several files |

## How it works

- **Where the runtime lives.** The INT4 cache is a vLLM attention backend: see
  `src/dgkv/int4_runtime/`, in particular `vllm_backend.py`, `triton_kernels.py`,
  and `prefix_attention.py`. The rest lives in six ordered patches to vLLM `ee0da84`
  (`patches/vllm/`) and one FlashAttention-4 overlay (`patches/flash-attention/`),
  all applied when the image is built.
- **Writes.** Only causal passes (the prompt prefill and each canvas commit) write
  the persistent cache. Their normalized K is quantized before RoPE, in groups of at
  most 256 tokens, with F16 per-channel scales.
- **Reads.** Every denoising step rebuilds the committed prefix once, from packed
  INT4 into a fixed 8 MiB BF16 workspace. FlashAttention-4 attends it, and the
  result is merged with the current canvas by log-sum-exp.
- **Numerical oracle.** `reference.py` and `quantization.py` are CPU NumPy
  references, which the Triton kernels are checked against on CPU and on the H100.

## Reproduce

Local checks need no GPU:

```bash
uv sync --locked --extra dev --extra h100
uv run ruff check .
uv run pytest
```

The GPU runs use the image built by `.github/workflows/publish-h100-int4-image.yml`
from a `build-h100-fp8-int4-<sha>` tag. They run on a RunPod H100 whose network
volume holds inputs staged offline beforehand. Nothing in this repository creates,
starts, stops, or terminates a pod.

The image is offline-only. The model snapshot and datasets are staged onto the
volume beforehand, from a separately authorized CPU checkout:

```bash
DGKV_INPUT_STAGING_AUTHORIZED=1 ./scripts/stage_h100_fp8_int4_inputs.sh \
  --config ./configs/h100_fp8_int4.yaml --persistent-root /workspace/dgkv-data
```

- **The final run.** `scripts/run_final_benchmarks.py`, started detached on the
  pod by `scripts/final_run_on_pod.sh` and rendered locally by
  `scripts/report_final_run.py`.
- **The formal run.** The 30-process schema-v2 plan behind the memory and
  numerical-parity results: `scripts/run_h100_fp8_int4_experiment.sh --all`. Its
  gated comparison forces `enforce_eager=True`, and it is rendered by
  `scripts/report_h100_run.py`.
- **The kernel profile.** `scripts/profile_kernels.py`, analysed by
  `python -m dgkv.int4_runtime.kernel_profile`.

[`CLAUDE.md`](CLAUDE.md) lists the exact commands.

## Repository layout

```text
src/dgkv/int4_runtime/  INT4 backend, Triton kernels, gates, orchestration, reports
src/dgkv/               CPU oracle (quantization), artifact I/O and integrity, input staging
patches/vllm/           six ordered overlays on vLLM ee0da84
patches/flash-attention/ flash-attention#154 on FA 803020a8
scripts/                final run, diagnostics, reports, staging, retrieval
configs/                the pinned experiment configuration and pod templates
docker/                 the H100 image and its idle entrypoint
prompts/                the token-locked 4,096-token PG-19 prompt
tests/                  CPU suite: oracles, contracts, orchestration dry runs, patch audits
```

## History

- **A preliminary experiment** ran on an A100 with the Q8_0 GGUF on a llama.cpp
  fork. It was retired from the tree on 2026-09-24 and remains in git history
  before that date.
- **The first H100 runs,** the smoke runs, and the pre-fix final run are recorded in
  [`docs/h100-fp8-int4-run-status.md`](docs/h100-fp8-int4-run-status.md).

## License

Apache-2.0. The model, vLLM, FlashAttention, and the RunPod image retain their own
licenses and terms.
