# DiffusionGemma H100/FP8 persistent KV-cache experiment

The main experiment is migrating to one H100, a pinned FP8 DiffusionGemma checkpoint, vLLM, FlashAttention-4, and GPU sampling. It will compare `KV_F16` against the project-specific `INT4_CANVAS256` format for the persistent causal encoder cache. The A100/Q8_0/llama.cpp implementation remains in place as a preliminary result while the new H100 path is validated.

## H100 INT4 implementation

Phase 2 now includes the CPU numerical oracle, Triton group writer, complete
committed-cache F16 validation reader, packed INT4 attention reader, FA4
current-token branch, stable log-sum-exp merge, vLLM plugin registration, GPU
metadata lifecycle, EOS-bounded causal writes, and post-request mechanism
counters. The pinned configuration is
[`configs/h100_fp8_int4.yaml`](configs/h100_fp8_int4.yaml), and the tensor
placement plus the write/read/RunPod flowcharts are in
[`docs/h100-fp8-int4-architecture.md`](docs/h100-fp8-int4-architecture.md).

The complete runner uses independent processes for all memory, warmup,
throughput, profiling, and quality executions. It does not authorize throughput
claims until the H100 kernel, numerical, direct-parity, mechanism, provenance,
and artifact-integrity gates have produced passing artifacts. Before any H100
allocation, prepare the pinned FP8 snapshot and GSM8K lock on the mounted volume
using a separately authorized CPU staging checkout. The H100 experiment image
cannot run this download command:

```bash
DGKV_INPUT_STAGING_AUTHORIZED=1 \
  ./scripts/stage_h100_fp8_int4_inputs.sh \
    --config ./configs/h100_fp8_int4.yaml \
    --persistent-root /workspace/dgkv-data
```

The H100 run is offline-only. The formal comparison forces
`enforce_eager=True` in `KV_F16`, `INT4_DEQUANT_F16_VALIDATE`, and
`INT4_CANVAS256`; CUDA Graph replay belongs to a separate operational study.
After publishing the commit-addressed image and explicitly starting the
authorized Pod, create a fresh artifact root with:

```bash
export DGKV_PERSISTENT_ROOT=/workspace/dgkv-data
export HF_HOME=/workspace/dgkv-data/hf
export DGKV_IMAGE_REFERENCE='ghcr.io/felipebocajr/diffusiongemma-kv-profiling@sha256:...'
export DGKV_SOURCE_COMMIT='<full 40-character commit>'
/opt/dgkv/scripts/run_h100_fp8_int4_experiment.sh --all
```

If a process fails, resume only a schema-v2 artifact root created by the same
image digest, source commit, config hash, and process plan:
`/opt/dgkv/scripts/run_h100_fp8_int4_experiment.sh --resume <artifact-root>`.
The historical pre-fix root must not be reused for the final comparison. Neither
command creates, starts, stops, or terminates a Pod.

One timestamped `/workspace/dgkv-data/artifacts/h100-fp8-int4-*` directory
contains the run manifest and resumable state, every independent process
log/result, `inputs_manifest.json`, the final `throughput.csv`, `memory.csv`,
`profile.csv`, `numerical_error.csv`, `quality_changed.jsonl`,
`quality_mechanism_summary.json`, `summary.json`, and `SHA256SUMS`. The
numerical table
reports K/V reconstruction error, complete-cache F16 materialization error,
packed-attention output error, and log-sum-exp error for every required layer
and token length.

After the final integrity state exists, package the exact H100 artifact on the
mounted volume and retrieve it with local archive-and-content verification:

```bash
/opt/dgkv/scripts/package_h100_fp8_int4_artifact.sh <artifact-root>
./scripts/fetch_h100_fp8_int4_artifact.sh HOST PORT SSH_KEY \
  /workspace/dgkv-data/artifacts/archives/h100-fp8-int4-<run>.tar.zst
```

These commands only package and transfer an already completed artifact; they do
not manage the Pod lifecycle. The packager falls back to .tar.gz if zstd is
unavailable; pass the filename it prints to the retrieval command.

## V1-test benchmark

The **v1-test benchmark** is an intermediate H100/FP8 validation, not the complete/final F16-versus-INT4 benchmark. It uses a token-ID-locked PG-19 `test` prompt with 4,096 input tokens, generates at most 1,024 tokens with EOS honored, and runs one excluded warmup plus three measurements.

- model: `RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic` at the pinned revision in [`configs/h100_fp8_v1_test.yaml`](configs/h100_fp8_v1_test.yaml);
- runtime: pinned vLLM `0.24.0`, V2 model runner, H100 (`sm_90`), verified FA4, GPU sampling, and a versioned vLLM telemetry overlay;
- metrics: `TPS_observed`, `TPF`, `t_fwd_denoise`, derived `TPS_report_style`, and decode-effective throughput; the artifact records actual causal encoder forwards separately;
- reproducibility: the PG-19 source revision, document index/offset, text/tokenizer hashes, 4,096 token IDs, model/runtime revisions, raw telemetry, and checksums.

`TPS_report_style = TPF / t_fwd_denoise` follows the report's derived-metric convention, while `TPS_observed` remains end-to-end request throughput. The v1-test result must not be presented as a direct reproduction of the report's 1,456 TPS headline, which combines a seven-benchmark TPF aggregate with a PG-19 forward-time microbenchmark. [DiffusionGemma technical report](https://arxiv.org/html/2608.00146v1)

The image build is manual through **Publish H100 FP8 INT4 experiment image**.
It validates the locked source and a local candidate image before publishing a
digest. It starts SSH plus an idle foreground process and never launches inference.
After a fresh live H100/price/image check and explicit authorization, run it inside
the authorized environment:

```bash
export DGKV_IMAGE_REFERENCE='ghcr.io/felipebocajr/diffusiongemma-kv-profiling@sha256:...'
export DGKV_SOURCE_COMMIT='<full 40-character commit>'
./scripts/run_h100_fp8_v1_test.sh
```

Each run writes `artifacts/h100-fp8-v1-test-<UTC timestamp>/`. A separate `--profile-cuda` invocation may collect CUDA-event attribution; it is not the timed benchmark artifact.

### H100 v1-test pre-flight

This is the only operational path for the H100 v1-test. Before publishing an image, run
`bash scripts/check_h100_fp8_v1_release.sh` from a clean committed tree; it runs the locked
Python environment, Ruff and pytest. The manual image workflow then builds the exact commit,
validates the vLLM patch and imports inside the published digest.

The FP8 weights are never downloaded by the H100 benchmark. On a separately authorized,
short-lived CPU Pod attached to the persistent volume, stage the exact model revision and its
file hashes with:

```bash
DGKV_INPUT_STAGING_AUTHORIZED=1 PYTHONPATH=/opt/dgkv/src python3 -m dgkv.v1_test_model_stage \
  --config /opt/dgkv/configs/h100_fp8_v1_test.yaml \
  --persistent-root /workspace
```

The stage command does not create a Pod; it needs explicit authorization for that CPU Pod and
requires at least 25 GiB free after the download. The H100 Pod must attach this same regional
volume, have one H100 with at least 80 GB, use the immutable image digest, and have its current
price approved before creation. It must not fall back to another GPU or an interruptible offer.

On the authorized H100, use separate artifact directories for the two gates and for the timed
benchmark. The runner forces the Hugging Face and Transformers clients offline and rejects an
output outside `/workspace/artifacts`:

```bash
export DGKV_IMAGE_REFERENCE='ghcr.io/felipebocajr/diffusiongemma-kv-profiling@sha256:...'
export DGKV_SOURCE_COMMIT='<full 40-character commit>'
export DGKV_PERSISTENT_ROOT=/workspace

DGKV_OUTPUT_ROOT=/workspace/artifacts/h100-fp8-v1-test-preflight \
  ./scripts/run_h100_fp8_v1_test.sh --preflight
DGKV_OUTPUT_ROOT=/workspace/artifacts/h100-fp8-v1-test-smoke \
  ./scripts/run_h100_fp8_v1_test.sh --smoke
DGKV_OUTPUT_ROOT=/workspace/artifacts/h100-fp8-v1-test-<UTC timestamp> \
  ./scripts/run_h100_fp8_v1_test.sh
```

`--preflight` initializes the model but does not generate text. `--smoke` runs one explicitly
non-timed generation and validates telemetry, EOS, the sampler, F16 KV cache and the resolved
FA4 backend. Only after both gates pass may the final command run its excluded warm-up plus three
measurements. Retrieve the artifact and verify `SHA256SUMS` locally before stopping or
terminating the H100.

## Preliminary A100/Q8_0 implementation

The original profiler compares `STANDARD_F16` against `INT4_CANVAS256` for the **persistent causal encoder KV cache** of [`unsloth/diffusiongemma-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/diffusiongemma-26B-A4B-it-GGUF), using its pinned `Q8_0` GGUF weights. It is retained for provenance, not as the control for the H100 experiment.

Repository preparation and image publication happen before any GPU allocation. Nothing here creates or starts a Pod, downloads the model automatically, changes cloud storage, or sends results elsewhere. Native execution requires an explicit command; notebooks additionally require `DGKV_RUN_NATIVE=1`.

## INT4 cache contract

`INT4_CANVAS256` stores normalized K before RoPE and V directly. Values use symmetric signed INT4 in `[-7, 7]`, packed two per byte, with separate F16 per-channel K and V scales. Prompt groups are contiguous chunks of at most 256 tokens; each finalized canvas is one separate 256-token group. Explicit metadata stores group ID, start offset, valid length, K scale index, V scale index, the token-to-group mapping, and original token positions.

Committed groups are immutable. The active denoiser canvas remains graph-local and is never written into the persistent cache. The preliminary ggml implementation reads the authoritative device-resident packed bytes and scales, gathers scales through the explicit token-to-group map, and applies RoPE to K using the persisted original token positions before attention; it is retained as an A100/Q8_0 result and is not the H100 throughput implementation. Timed runs retain no F32 cache mirror. The native boundary rejects group sizes other than 256, and no `--group-size` option exists.

## What is measured

The native instrumented runner captures only the K and V tensors that are committed to DiffusionGemma's causal encoder cache:

- immediately after causal prefill of the fixed prompt;
- immediately after causal append of each completely finalized 256-token canvas.

It never exports the transient denoiser K/V used during Entropy-Bound refinement. A capture is rejected unless it is marked as a causal-prefill append, batch 0, KV head 0, and F16 cache storage.

The five non-cumulative cache slices are `prompt`, `canvas_1`, `canvas_2`, `canvas_3`, and `remaining_canvases` (canvas 4). The fixed prompt, seed 42, four 256-token canvases, Flash Attention, the official 48 maximum refinement steps, and model SHA-256 are pinned in [`configs/profile.yaml`](configs/profile.yaml).

The two inspected layers are:

| Layer | Zero-based index | Attention | KV head 0 channels |
| --- | ---: | --- | ---: |
| DiffusionGemma - Layer 15 | 14 | Sliding | 256 |
| DiffusionGemma - Layer 30 | 29 | Full | 512 |

For each slice, the analysis produces one horizontal four-panel 3D surface figure. It uses `matplotlib.plot_surface`, absolute K/V values, all channels, `coolwarm`, original token positions, and at most 256 uniformly sampled positions. `rstride=1` and `cstride=1` explicitly disable Matplotlib's automatic surface downsampling; no values are normalized, smoothed, clipped, or range-limited.

Per-slice CSVs report median, p99, p99.9, maximum absolute value, rank, and top-5%-outlier membership for every channel, layer, and K/V tensor. An adjacent-slice transition report makes changes in the top-5% channel sets directly inspectable.

The new memory experiment reserves actual `INT4_CANVAS256` cache capacity at 1K, 16K, 64K, and 128K tokens. It does not use a 128K prompt or benchmark. `ggml_nbytes` measures packed payload, K scales, V scales, explicit read-path metadata, and their exact KV total; the report also records weights and total model state. The comparison reuses the archived F16 result in [`references/memory_runtime_f16_20260827.json`](references/memory_runtime_f16_20260827.json), pinned by SHA-256 `bf55c0a5002ef5205aa586079b798c567b483977267ccc04ad17bd6185859e6b`. Activations, F16 quantization staging, CUDA workspaces, fragmentation, and allocator overhead remain outside the accounting boundary.

## Repository layout

```text
configs/       pinned model, experiment, and future-pod configuration
patches/       pinned vLLM overlays for H100 plus the legacy DiffusionGemma llama.cpp fork
native/         two versioned C++ runners injected into the fork during the image build
src/dgkv/      validation, analysis, plotting, checksums, and CLI
notebooks/     original profiling/memory notebooks plus the INT4 comparison notebook
references/    checksum-pinned F16 memory baseline from the previous experiment
scripts/       explicit pod setup, build, download, run, package, retrieval
docker/        optional private-GHCR image entrypoint
outputs/       generated figures, CSVs, raw captures, hashes (git-ignored)
```

## Notebooks

The final execution is exposed through three notebooks for visual progress while all scientific logic stays in the versioned CLI package:

- [`notebooks/01_kv_cache_profiling.ipynb`](notebooks/01_kv_cache_profiling.ipynb) runs or renders the persistent-KV experiment.
- [`notebooks/02_memory_composition.ipynb`](notebooks/02_memory_composition.ipynb) runs or renders the memory experiment.
- [`notebooks/03_int4_canvas256_experiment.ipynb`](notebooks/03_int4_canvas256_experiment.ipynb) runs the fixed F16/INT4 protocol and renders its reports.

By default the notebooks only render existing artifacts. Set `DGKV_RUN_NATIVE=1` manually after the native binaries and model are present to launch an experiment. The image does not set this variable for you.

## Legacy A100/Q8_0 RunPod notes

This section is retained only for the preliminary A100/Q8_0 implementation. It is not a valid
deployment recipe, template or GPU choice for the H100/FP8 v1-test above.

Use a single A100 80GB PCIe pod and preserve `/workspace` long enough to retrieve the artifacts. The Q8_0 model is large, so it remains on the persistent volume rather than being copied into every image.

### Prepared private template

The existing private RunPod template [`DiffusionGemma KV Profiling — prepared`](https://console.runpod.io/hub/template/yrwug9gm2p) (ID `yrwug9gm2p`) is the configuration reference. It uses 50 GiB of container disk, mounts a persistent 100 GiB `/workspace`, and exposes Jupyter on `8888/http` plus SSH on `22/tcp`. Phase 1 does not modify this template or create a Pod; Phase 2 must update it to the verified immutable image digest only after a fresh live-state check and explicit authorization.

At pod creation, choose exactly one A100 80GB PCIe GPU and provide a fresh `JUPYTER_TOKEN`. The token is deliberately absent from the saved template. The optimized image contains the Python environment, Jupyter kernelspec, and CUDA-native profiler/memory binaries compiled for `sm_80`; only the GGUF weights need to be present on the persistent volume.

1. Publish the private image described by [`Dockerfile`](Dockerfile) with the manual **Publish private RunPod image** workflow. CUDA is fixed to `sm_80`; `native_build_jobs` defaults to `2` to avoid exhausting the hosted builder. The workflow tags the full commit, verifies both binaries and their `sm_80` cubin, uploads `image-digest.json`, and prints the immutable digest. The image starts JupyterLab and SSH but never starts inference. Supply a fresh `JUPYTER_TOKEN` at Pod creation; [`configs/pod.env.example`](configs/pod.env.example) contains only non-secret defaults.
2. On an image built for the selected GPU, SSH is only needed to retrieve the final archive. If the model is not already on the persistent volume, download it once with:

   ```bash
   ./scripts/download_model.sh
   printf '%s  %s\n' \
     dd43baf2fb49a842ea7c106a7f3ce8d2e862e7d28d798d1d86bf94b48e50a607 \
     /workspace/diffusiongemma-kv-profiling/models/diffusiongemma-26B-A4B-it-Q8_0.gguf | sha256sum --check
   # Then open the notebook and run all cells.
   ```

3. Set `DGKV_IMAGE_REFERENCE` to the verified `ghcr.io/...@sha256:...` used by the Pod and run `scripts/run_quant_experiment.sh` explicitly. The script rejects any GPU, model checksum, image reference, or source commit outside the pinned contract, records `results/environment_manifest.json`, and then calls `scripts/package_results.sh`, which verifies `SHA256SUMS` before creating an archive. From the local workstation:

   ```bash
   ./scripts/fetch_from_pod.sh HOST PORT SSH_KEY \
     /workspace/diffusiongemma-kv-profiling/artifacts/diffusiongemma-kv-profiling-RUN_ID.tar.gz
   ```

   Substitute the exact archive name printed by `package_results.sh`; it uses `.tar.zst` when `zstd` is available and otherwise `.tar.gz`.

For an interactive run, start Jupyter with the image entrypoint and open port 8888. The notebook calls below are equivalent to the shell workflow:

```bash
dgkv quantize --native-bin /opt/dgkv/native/build-dgkv/bin/llama-dgkv-profiler \
  --model models/diffusiongemma-26B-A4B-it-Q8_0.gguf \
  --output-root outputs/quantization
dgkv quant-report --input-root outputs/quantization \
  --output-root outputs/quantization
dgkv memory --cache-mode int4_canvas256 \
  --native-bin /opt/dgkv/native/build-dgkv/bin/llama-dgkv-memory \
  --model models/diffusiongemma-26B-A4B-it-Q8_0.gguf \
  --output-root outputs/quantization \
  --f16-baseline references/memory_runtime_f16_20260827.json
dgkv verify --output-root outputs/quantization
```

`build_native.sh` remains available as a fallback for a different GPU. Set `DGKV_CUDA_ARCHITECTURES` explicitly when `nvidia-smi` is unavailable, and use `DGKV_BUILD_JOBS` to limit compiler parallelism. The prepared A100 image has already run this defensive clone/patch/build sequence during image creation, so the next Pod does not repeat it.

After this repository is pushed as private, the manual **Publish private RunPod image** GitHub Actions workflow publishes `ghcr.io/<owner>/diffusiongemma-kv-profiling`. Keep the resulting GHCR package private and grant the RunPod pull credential access before entering its immutable image digest in [`configs/runpod-pod.example.json`](configs/runpod-pod.example.json). The workflow is intentionally manual: no image is built or published on every source commit.

## Outputs and retrieval boundary

```text
outputs/
  raw/<segment>/metadata.json and four float32 head-0 NPY arrays
  figures/kv_surface_<segment>.png
  figures/model_state_memory_composition.png
  results/kv_channel_stats_<segment>.csv
  results/kv_outlier_transitions.csv
  results/memory_runtime.json
  results/memory_composition.csv
  results/artifact_manifest.json
  SHA256SUMS

outputs/quantization/
  runs/<ordered-run>/run_summary.json
  runs/00_warmup_standard_f16/attention/*.npy
  runs/01_warmup_int4_canvas256/{attention/*.npy,quant_error.csv,scale_stats.csv}
  results/environment_manifest.json
  results/{quality_comparison.json,throughput_runs.csv,throughput_summary.csv,timings.csv}
  results/{quantization_error.csv,scale_statistics.csv,attention_impact.csv}
  results/comparison_arrays.npz
  results/{memory_runtime_int4.json,memory_int4_vs_f16.csv}
  figures/memory_int4_vs_f16.png
  SHA256SUMS
```

All output is local to the pod. Do not stop or terminate the pod until the archive has been retrieved and checksum verification has passed; stopping preserves data only when the selected pod storage is persistent, while terminating can remove ephemeral pod storage.

## Reproducibility checks

The Python suite validates the raw-capture contract, surface sampling, no-downsampling plotting arguments, channel statistics, memory accounting, hashes, CLI validation, and notebook structure. Run it locally with a Python 3.11 environment:

```bash
uv sync --locked --extra dev --extra notebook --extra h100
uv run ruff check .
uv run pytest
```

The native patch is additionally verified by `git apply --check` against the pinned revision during the future pod build. A real DiffusionGemma smoke run remains intentionally deferred to that pod.

## License

Apache-2.0. The model, llama.cpp fork, and RunPod image retain their own licenses and terms.
