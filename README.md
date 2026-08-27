# DiffusionGemma persistent KV-cache profiling

This repository is a reproducible, GPU-only experiment for profiling the **persistent causal encoder KV cache** of [`unsloth/diffusiongemma-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/diffusiongemma-26B-A4B-it-GGUF), using its `Q8_0` GGUF weights.

It is intentionally prepared for a later manual RunPod deployment. It does **not** create a pod, download the model, create cloud storage, or send results anywhere on its own. Results remain on the pod until they are packed and retrieved over SSH.

## What is measured

The native instrumented runner captures only the K and V tensors that are committed to DiffusionGemma's causal encoder cache:

- immediately after causal prefill of the fixed prompt;
- immediately after causal append of each completely finalized 256-token canvas.

It never exports the transient denoiser K/V used during Entropy-Bound refinement. A capture is rejected unless it is marked as a causal-prefill append, batch 0, KV head 0, and F16 cache storage.

The five non-cumulative cache slices are `prompt`, `canvas_1`, `canvas_2`, `canvas_3`, and `remaining_canvases` (canvas 4). The fixed prompt, seed 42, four 256-token canvases, Flash Attention, and the official 48 maximum refinement steps are pinned in [`configs/profile.yaml`](configs/profile.yaml).

The two inspected layers are:

| Layer | Zero-based index | Attention | KV head 0 channels |
| --- | ---: | --- | ---: |
| DiffusionGemma - Layer 15 | 14 | Sliding | 256 |
| DiffusionGemma - Layer 30 | 29 | Full | 512 |

For each slice, the analysis produces one horizontal four-panel 3D surface figure. It uses `matplotlib.plot_surface`, absolute K/V values, all channels, `coolwarm`, original token positions, and at most 256 uniformly sampled positions. `rstride=1` and `cstride=1` explicitly disable Matplotlib's automatic surface downsampling; no values are normalized, smoothed, clipped, or range-limited.

Per-slice CSVs report median, p99, p99.9, maximum absolute value, rank, and top-5%-outlier membership for every channel, layer, and K/V tensor. An adjacent-slice transition report makes changes in the top-5% channel sets directly inspectable.

The independent memory experiment measures two components only: loaded quantized tensor payload (`llama_model_size`) and full unquantized F16 persistent-KV tensor storage (`ggml_nbytes`) at 1K, 16K, 64K, and 128K context capacities. It excludes activations, CUDA workspaces, allocator overhead, and fragmentation.

## Repository layout

```text
configs/       pinned model, experiment, and future-pod configuration
patches/       patches applied to the pinned DiffusionGemma llama.cpp fork
native/         two versioned C++ runners injected into the fork only during the future build
src/dgkv/      validation, analysis, plotting, checksums, and CLI
notebooks/     one notebook for KV profiling and one for memory composition
scripts/       explicit pod setup, build, download, run, package, retrieval
docker/        optional private-GHCR image entrypoint
outputs/       generated figures, CSVs, raw captures, hashes (git-ignored)
```

## Why two notebooks

Yes. The final execution is deliberately exposed through two notebooks for visual progress and results while keeping all real logic in the versioned command-line package:

- [`notebooks/01_kv_cache_profiling.ipynb`](notebooks/01_kv_cache_profiling.ipynb) runs or renders the persistent-KV experiment.
- [`notebooks/02_memory_composition.ipynb`](notebooks/02_memory_composition.ipynb) runs or renders the memory experiment.

By default the notebooks only render existing artifacts. Set `DGKV_RUN_NATIVE=1` after the native binaries and model are present to launch an experiment. This makes notebook execution observable without creating a second, untested implementation of the science.

## Future RunPod execution

Use a single A100 80GB PCIe pod and preserve `/workspace` long enough to retrieve the artifacts. The Q8_0 model is large, so it remains on the persistent volume rather than being copied into every image.

### Prepared private template

The private RunPod template [`DiffusionGemma KV Profiling — prepared`](https://console.runpod.io/hub/template/yrwug9gm2p) (ID `yrwug9gm2p`) is ready for this workload. It uses 50 GiB of container disk, mounts a persistent 100 GiB `/workspace`, exposes Jupyter on `8888/http` and SSH on `22/tcp`, and includes the project, Python packages, CMake, Git, archive tooling, JupyterLab, and `sshd`. Its image tag is updated after each manual image publication.

At pod creation, choose exactly one A100 80GB PCIe GPU and provide a fresh `JUPYTER_TOKEN`. The token is deliberately absent from the saved template. The optimized image contains the Python environment, Jupyter kernelspec, and CUDA-native profiler/memory binaries compiled for `sm_80`; only the GGUF weights need to be present on the persistent volume.

1. Publish the private image described by [`Dockerfile`](Dockerfile) with the manual **Publish private RunPod image** workflow. Its `cuda_architectures` input defaults to `80` for A100 and its `native_build_jobs` input defaults to `2` to avoid exhausting the hosted build runner. The image starts both JupyterLab and SSH, copies the versioned project into `/workspace/diffusiongemma-kv-profiling`, and already contains the Python dependencies, custom kernelspec, CMake, Git, archive tooling, and the two CUDA-native binaries. Supply only a fresh `JUPYTER_TOKEN` at pod creation; [`configs/pod.env.example`](configs/pod.env.example) contains the non-secret layout defaults.
2. On an image built for the selected GPU, SSH is only needed to retrieve the final archive. If the model is not already on the persistent volume, download it once with:

   ```bash
   ./scripts/download_model.sh
   # Then open the notebook and run all cells.
   ```

3. Retrieve the verified archive manually from the pod. `run_experiments.sh` calls `scripts/package_results.sh`, which verifies `outputs/SHA256SUMS` before creating an archive. From the local workstation:

   ```bash
   ./scripts/fetch_from_pod.sh HOST PORT SSH_KEY \
     /workspace/diffusiongemma-kv-profiling/artifacts/diffusiongemma-kv-profiling-RUN_ID.tar.gz
   ```

   Substitute the exact archive name printed by `package_results.sh`; it uses `.tar.zst` when `zstd` is available and otherwise `.tar.gz`.

For an interactive run, start Jupyter with the image entrypoint and open port 8888. The notebook calls below are equivalent to the shell workflow:

```bash
dgkv profile --native-bin /opt/dgkv/native/build-dgkv/bin/llama-dgkv-profiler \
  --model models/diffusiongemma-26B-A4B-it-Q8_0.gguf --output-root outputs
dgkv render --output-root outputs
dgkv memory --native-bin /opt/dgkv/native/build-dgkv/bin/llama-dgkv-memory \
  --model models/diffusiongemma-26B-A4B-it-Q8_0.gguf --output-root outputs
dgkv verify --output-root outputs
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
```

All output is local to the pod. Do not stop or terminate the pod until the archive has been retrieved and checksum verification has passed; stopping preserves data only when the selected pod storage is persistent, while terminating can remove ephemeral pod storage.

## Reproducibility checks

The Python suite validates the raw-capture contract, surface sampling, no-downsampling plotting arguments, channel statistics, memory accounting, hashes, CLI validation, and notebook structure. Run it locally with a Python 3.11 environment:

```bash
uv sync --extra dev --extra notebook
uv run ruff check .
uv run pytest
```

The native patch is additionally verified by `git apply --check` against the pinned revision during the future pod build. A real DiffusionGemma smoke run remains intentionally deferred to that pod.

## License

Apache-2.0. The model, llama.cpp fork, and RunPod image retain their own licenses and terms.
