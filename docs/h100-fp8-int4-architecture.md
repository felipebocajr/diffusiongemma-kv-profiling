# H100/FP8 persistent KV-cache architecture

This document defines the data path that will be measured for
`KV_BF16` and `INT4_CANVAS256`, plus the separate
`INT4_DEQUANT_BF16_VALIDATE` numerical-validation run. The FP8 model artifact is
independent from the persistent KV-cache format: model weights and linear-layer
activations use the pinned compressed-tensors artifact, while K/V storage is
selected by the cache mode.

## Layer data flow

```mermaid
flowchart TD
    H[Layer input F16] --> P[FP8-backed QKV projection]
    P --> QN[Normalize Q]
    P --> KN[Normalize K before RoPE]
    P --> VN[Normalize V]
    QN --> QR[Apply layer RoPE to current Q]
    KN --> PH{Forward phase}
    VN --> PH

    PH -->|Denoising current canvas| DN[Keep current K and V as dense F16 tensors]
    PH -->|Causal prompt or finalized canvas| CA[Keep current K and V dense until attention completes]

    PC[Committed paged INT4 payload] --> PR[Triton rebuilds each committed key once per step: dequantize, round, RoPE, round]
    SM[Request token_to_group and original_position] --> PR
    SB[Per-layer DGKVLayerScaleBank] --> PR
    RC[Layer RoPE cos_sin_cache] --> PR
    PR --> WS[Fixed 8 MiB BF16 workspace: one chunk of at most 2048 keys, or a sliding window]
    WS --> PF[FA4 over the chunk; chunks merge by log-sum-exp]
    PF --> PO[Persistent-prefix output and LSE]

    DN --> KR[Apply layer RoPE to current K]
    CA --> KR
    QR --> FA[FA4 over current dense K and V only]
    KR --> FA
    VN --> FA
    FA --> CO[Current-token output and LSE]
    PO --> MG[Stable log-sum-exp merge]
    CO --> MG
    MG --> AO[Layer attention output]

    AO --> CW{Causal write?}
    CW -->|No: denoising| NW[No persistent-cache write]
    CW -->|Yes: after attention| QW[FP32 amax; store F16 scale; divide by rounded scale; round ties away from zero]
    KN --> QW
    VN --> QW
    QW --> PK[Pack even channel in low nibble and odd channel in high nibble]
    PK --> PC
    QW --> SB
```

The current prompt or canvas is processed by FA4 as a dense tensor. The
persistent prefix is read by rebuilding it: a Triton kernel dequantizes each
committed key and value of one layer, rounds it to bfloat16, rotates K with its
original position, and writes one chunk into a staging workspace, which FA4
then attends. FA4 never reads the persistent INT4 pages. The rebuild reads
only groups whose state is `COMMITTED`, and takes every length from the
GPU-resident commit count; only the number of chunks comes from the
scheduler's host-side bound.

- **Bounded.** The workspace holds 2048 keys × 2 heads × 512 channels, which
  equals one 1024-key sliding window × 8 heads × 256 channels: 8 MiB of K and
  V at any context length, allocated once per device and shared by all 30
  layers. A global layer's prefix is split evenly into chunks of at most 2048
  keys; a sliding layer needs only its window, in one chunk.
- **Rebuilt every step.** Each rebuild rewrites every row it may be read
  from, including zeros past the chunk, so nothing dense persists across
  chunks, layers, or steps. FA4 reads whole key tiles past the length it is
  given, so a stale or NaN row there would reach the output.
- **Fails closed in V.** A key that fails validation, and every key of an
  invalidated request, is rebuilt as a zero K row and a NaN V row. FA4 gives
  a split whose softmax sum is NaN an LSE of −inf and drops it when combining
  splits, so a NaN key vanishes with its neighbours; a NaN value reaches the
  output at any split count (`diagnostics/prefix-fail-closed-20260922T095413Z`).
- **Placed at the commit count.** Chunks end at the committed prefix, where
  the queries begin; otherwise the request fails closed. The one exception is
  the step vLLM schedules after a canvas that stopped at EOS: its queries
  start one canvas after that canvas began, its output is discarded, and it
  attends the committed prefix as if it followed it
  (`diagnostics/quality-invalidation-20260922T105628Z`).
- **Once per key.** The packed tiled reader this replaced dequantized and
  rotated each key once per query tile: 64 times per global layer and step,
  36.8 of the 53.2 ms of INT4 kernel time per denoise step
  (`diagnostics/kernel-profile-20260921T191900Z`).

A causal prompt or finalized canvas becomes persistent only after the layer
output has been computed, so the same tokens cannot appear in both attention
branches.

The current tokens attend each other causally in a prompt prefill or canvas
commit and bidirectionally in a denoise step. One GPU flag per request,
FA4's `dynamic_causal`, decides which, and it counts only in a kernel mode
that reads it. `layout.current_attention_mask` chooses that mode, as the
patched vLLM backend does for `KV_BF16`:

- A global layer uses FA4's causal mode, whose mask applies the flag per
  request.
- A sliding layer keeps the symmetric `(w-1, w-1)` window of its denoise
  steps. The local mask applies the flag since flash-attention#154, the FA4
  overlay.

The pinned vLLM passed the flag in modes that ignore it, so both caches ran
every causal pass bidirectionally until patch `0006`
(`diagnostics/attention-causality-20260924T081326Z`). The prefix branch needs
no flag, because every committed key precedes every query.

## Numerical-validation data flow

```mermaid
flowchart LR
    P[Authoritative paged INT4 payload] --> U[Unpack every committed token]
    S[Per-layer F16 scales] --> U
    M[token_to_group] --> U
    U --> F[Contiguous committed K and V in F16]
    O[original_position] --> R[Apply layer RoPE to K]
    C[Layer cos_sin_cache] --> R
    F --> R
    R --> A[FA4 attention]
    F --> A
    D2[Timed rebuilt path on the same inputs] --> E[Reader-parity report]
    D3[Packed tiled reader on the same inputs] --> E
    A --> E
```

`INT4_DEQUANT_BF16_VALIDATE` records complete committed-cache dense
materialization. It keeps no copy of the original K/V: instead, at every
forward and layer, it runs two packed-prefix readers beside its own
materialized reference.

- **The timed path**, rebuilt and attended chunk by chunk and planned from the
  scheduler bound exactly as in `INT4_CANVAS256`, is the one the gate holds to
  the tolerances.
- **The packed tiled reader**, an independent implementation of the same
  attention, is compared under `legacy_` keys and gated alike.

It also compares its current-token RoPE against vLLM's own rotation of the same
K, and writes `reader_parity_attempt_NN.jsonl`. That is the numerical gate for
the prefix read; the end-to-end token traces
of the two modes are recorded but never compared as a gate, because the two
readers accumulate in different orders and one flipped sampling decision
changes every later canvas. Its latency and throughput are never included in
the formal performance comparison.

During engine construction, pinned vLLM's memory profiler invokes the model
with `skip_attn=True` and no attention metadata. The DGKV backend handles only
that synthetic no-attention forward by zero-filling the provided output and
returning before any cache state, mechanism counter, or attention kernel is
touched. Every real scheduled forward still requires `DGKVInt4Metadata`; the
profile guard is not an F16 or alternate-attention fallback.

## Exact metadata placement

The packed bytes remain inside the vLLM paged-cache allocation. Scales are not
embedded in the packed pages because their lifetime is one prompt/canvas group,
not one physical block.

| Owner | Tensor and dtype | Shape | Purpose |
| --- | --- | --- | --- |
| Each attention layer | packed K/V `uint8` | `[2, num_blocks, block_size, num_kv_heads, head_dim / 2]` | Axis 0 selects K or V; each byte stores two signed nibbles. |
| Each attention layer, registered buffer `dgkv_scale_bank` | K/V scales `float16` | `[2, request_slots, max_groups, num_kv_heads, head_dim]` | Supplies one independent scale per K/V channel for each explicit group. |
| `DiffusionGemmaRequestStates` | `group_start` `int32` | `[request_slots, max_groups]` | First logical token of each group. |
| `DiffusionGemmaRequestStates` | `group_valid_length` `int32` | `[request_slots, max_groups]` | Number of valid tokens, excluding padding and tokens after EOS. |
| `DiffusionGemmaRequestStates` | `group_state` `uint8` | `[request_slots, max_groups]` | `FREE`, `WRITING`, or `COMMITTED`. |
| `DiffusionGemmaRequestStates` | `group_count` `int32` | `[request_slots]` | Number of committed groups. |
| `DiffusionGemmaRequestStates` | `dgkv_committed_tokens` `int32` | `[request_slots]` | GPU-resident logical prefix length read directly by packed attention; it is persistent metadata included in the exact capacity contract. |
| `DiffusionGemmaRequestStates` | `token_to_group` `int32` | `[request_slots, max_model_len]` | Resolves explicit group identity without using `position // 256`. |
| `DiffusionGemmaRequestStates` | `original_position` `int32` | `[request_slots, max_model_len]` | Selects the layer RoPE row when K is read. |
| `DiffusionGemmaRequestStates` | `dgkv_request_valid` `bool` | `[request_slots]` | Fails the request closed when any writer or reader invariant is violated. |
| `DiffusionGemmaRequestStates` writer control | `layer_write_mask` `int32` | `[request_slots, max_groups]` | Proves that all 30 layers wrote payload and scales before commit; bits 0 through 29 correspond to model layers. |
| `DiffusionGemmaRequestStates` writer control | `dgkv_pending_group_start`, `dgkv_pending_group_count`, `dgkv_pending_valid_tokens` `int32` | `[request_slots]` each | Holds a causal append transaction until all layers complete; these three fields are counted separately from persistent reader metadata. |
| `DiffusionGemmaModelState` | `dgkv_request_slots` `int32` | `[batch_rows]` | Maps the current scheduler row to the request slot used by the group metadata and per-layer scale bank. |
| Existing vLLM metadata | `block_table` `int32` | `[batch_rows, max_blocks_per_request]` | Maps a logical block to a physical cache block. |
| Existing vLLM metadata | `slot_mapping` `int64` | `[current_tokens]` | Maps a causal write token to a physical cache slot. |
| Existing `Gemma4Attention` layer | `rotary_emb.cos_sin_cache` | `[max_position, head_dim]` | Provides that layer's RoPE values; it is referenced and not duplicated. |

The fixed 4,096-token prompt creates 16 prompt groups. Four 256-token canvases
add four separate groups, so the timed configuration allocates 20 group slots
per request.

There is no separate K-scale or V-scale pointer tensor. For logical token `t`,
`token_to_group[request_slot, t]` returns `group_id`; that value indexes axis 2
of the current layer's `dgkv_scale_bank`. Axis 0 selects K (`0`) or V (`1`).
Consequently, every layer owns its scale values, while request-wide metadata
owns the common group identity and original token position.

## Attention lookup for one cached channel

```mermaid
flowchart TD
    RT[request slot and logical token t] --> LB[logical_block = t / block_size]
    RT --> OF[block_offset = t mod block_size]
    LB --> BT[physical_block = block_table request_row, logical_block]
    RT --> TG[group = token_to_group request_slot, t]
    RT --> OP[position = original_position request_slot, t]
    BT --> PB[packed byte = payload kind, physical_block, block_offset, kv_head, channel / 2]
    OF --> PB
    TG --> SC[scale = scale_bank kind, request_slot, group, kv_head, channel]
    PB --> NB[Select low nibble for even channel or high nibble for odd channel]
    NB --> SG[Sign-extend nibble and reject code -8]
    SG --> DQ[value = signed nibble times F16 scale]
    SC --> DQ
    OP --> RP[Apply layer RoPE when kind is K]
    DQ --> RP
    RP --> AT[Accumulate QK, softmax state, and output]
```

## Group lifecycle and EOS handling

```mermaid
stateDiagram-v2
    [*] --> FREE
    FREE --> WRITING: allocate explicit group metadata
    WRITING --> WRITING: each layer writes payload and scales once
    WRITING --> COMMITTED: all 30 layer bits are present
    COMMITTED --> COMMITTED: attention reads immutable bytes and scales
```

The main PG-19 request masks EOS/stop IDs `1`, `106`, and `50` in the custom
diffusion sampler until output token 512. The scheduler retains its normal
`min_tokens` check as a second defense. The finalized canvas is scanned for EOS
on the GPU before its causal write, and that scan ignores any EOS before the
per-request minimum. `group_valid_length` ends at the first eligible EOS token,
inclusive. GSM8K and HumanEval use `min_tokens=0`. Tokens after EOS
and padding keep `token_to_group = -1` and receive no packed-cache write. A
process error while any group is `WRITING` invalidates the request artifact;
the runner does not reuse its slot without resetting every metadata field.

## One-command RunPod execution graph

```mermaid
flowchart TD
    S[Separate authorized input staging] --> DS[FP8 and GSM8K inputs_manifest on persistent volume]
    C[Explicit run_h100_fp8_int4_experiment --all] --> RA[Non-GPU installed-image audit: vLLM commit, plugin, patches, metadata-free profiler call]
    RA --> PF[Preflight: H100 sm90, image digest, source commit, exact config and offline inputs]
    DS --> PF
    PF --> BL[KV_BF16 baseline generation of the default model]
    BL --> KU[Compile/load Triton kernels and run GPU unit cases]
    KU --> VD[INT4_DEQUANT_BF16_VALIDATE with per-forward reader parity]
    VD --> DP[Direct packed-attention contract run]
    DP --> MM[Eight processes: BF16 and INT4 capacity at 1K, 16K, 64K, 128K]
    MM --> WF[Excluded KV_BF16 warmup]
    WF --> WI[Excluded INT4_CANVAS256 warmup]
    WI --> T1[Independent timed process: KV_BF16]
    T1 --> T2[INT4_CANVAS256]
    T2 --> T3[INT4_CANVAS256]
    T3 --> T4[KV_BF16]
    T4 --> T5[KV_BF16]
    T5 --> T6[INT4_CANVAS256]
    T6 --> PF16[Separate CUDA-event profile: KV_BF16]
    PF16 --> PI4[Separate CUDA-event profile: INT4_CANVAS256]
    PI4 --> PR[CPU-only profile report: CSVs and plots]
    PR --> GF[Full GSM8K test: one process per mode]
    GF --> AR[Aggregate exact canonical process plan]
    AR --> FS[Parent finalizes state and writes SHA256SUMS]
    FS --> RV[Retrieve and verify checksums locally]
    RV --> AU{Separate authorization to terminate Pod}
```

The image contains source, dependencies, vLLM patches, and Triton code. The
network volume contains model snapshots, dataset snapshots, and artifacts. The
image entrypoint starts SSH and an idle foreground process only; inference
begins only through the explicit experiment command.
Input staging runs from a separately authorized CPU checkout with an explicit
authorization variable; the H100 experiment image rejects staging downloads and
the experiment runner validates only the sealed offline inputs manifest.
From that CPU checkout, the required staging boundary is:

```bash
DGKV_INPUT_STAGING_AUTHORIZED=1 \
  ./scripts/stage_h100_fp8_int4_inputs.sh \
    --config ./configs/h100_fp8_int4.yaml \
    --persistent-root /workspace/dgkv-data
```

`KV_BF16`, `INT4_DEQUANT_BF16_VALIDATE`, and `INT4_CANVAS256` all use eager
execution in this formal experiment. The prefix rebuild consumes GPU-resident
`dgkv_committed_tokens`; it has no CPU commit-state mirror, and the backend reads
per-request state with `index_select`, never by indexing with a 0-dim CUDA
tensor, which would make PyTorch synchronize the host. A fresh artifact
root uses schema-v2 and records image digest, source commit, config hash, plan
hash, and a hash of every completed result. Resume rejects any identity
mismatch.

The parent mirrors each worker's stdout/stderr to the interactive console while
persisting the same stream on the network volume. A nonzero exit, worker-launch
error, or invalid result envelope creates a separate immutable failure report
for that attempt. The report records the failure phase, return code or signal,
classified cause, decisive exception, and bounded redacted log tail; its SHA-256
is bound into `state.json`. Earlier failed attempts remain auditable after a
successful resume.

For the eight capacity-only processes, `total_bytes` is the exact sum of
`numel * element_size` for cache and request-metadata tensors.
`torch.cuda.memory_allocated()` is a separate allocator observation. Its
non-negative difference from the logical tensor sum is recorded as
`cuda_allocator_overhead_bytes` and excluded from the cache-capacity result.

## Implemented code and remaining execution gate

The current repository contains:

- strict tensor-shape and byte-accounting contracts in `src/dgkv/int4_runtime/layout.py`;
- the `FREE -> WRITING -> COMMITTED` request metadata oracle in
  `src/dgkv/int4_runtime/metadata.py`;
- exact group quantization, paged lookup, complete committed-cache F16
  materialization, direct group-by-group packed reads, RoPE, and stable
  split-attention merging in `src/dgkv/int4_runtime/reference.py`;
- behavior counters that reject throughput claims when an F16 mirror,
  complete-cache materialization, attention fallback, CPU sampling, or
  denoiser write is observed in `src/dgkv/int4_runtime/telemetry.py`;
- the pinned experiment configuration in `configs/h100_fp8_int4.yaml`;
- vLLM patches `0001` through `0006`, which:
  - register the cache dtype;
  - allocate half-width pages and GPU metadata;
  - expose normalized pre-RoPE K;
  - enforce the 512-token main-request EOS floor;
  - limit causal writes at the first eligible EOS;
  - export schema-2 per-step/component telemetry;
  - pass the per-request causal flag where FA4 reads it, keep it an int32
    buffer that CUDA graphs read live, and add the stopping rule's argmax
    check (upstream vllm#46659, vllm#51994, vLLM b136cc2);
- the FA4 overlay `patches/flash-attention/0001` (upstream
  flash-attention#154), which makes FA4's local mask read that flag;
- `triton_kernels.py`, `prefix_attention.py` and `vllm_backend.py`, which
  implement the packed writer, the once-per-step prefix rebuild and its chunked
  FA4 attention, complete-cache validation materialization, the packed tiled
  reader kept as the validation mode's second reader, FA4 over current tokens,
  and stable output/LSE merging;
- `experiment.py` and `experiment_worker.py`, which define the isolated process
  order, atomic resume state, full GSM8K output, memory/throughput tables,
  one diagnostic profile per mode with step/component CSVs and plots, and
  per-case K/V reconstruction, complete-cache materialization, packed-attention
  error tables, checksums, live worker log mirroring, and per-attempt failure
  evidence;
- `release_audit.py`, which validates the installed vLLM commit, patched runtime,
  plugin registration, and the real metadata-free profiler call without loading
  weights or creating a CUDA context;
- `docker/h100-fp8-int4.Dockerfile` and the manual image workflow. The
  entrypoint starts SSH and an idle process only.

Local CPU tests and patch application verify contracts and syntax. The next
required evidence is the `kernels` stage on the pinned H100: it compiles Triton
for `sm_90` and checks boundary lengths through 5,120 tokens, including 20
groups, non-contiguous pages, and partial-canvas metadata on layers 14 and 29.
Until that artifact and the subsequent numerical/direct-parity stage pass,
`INT4_CANVAS256` is not eligible for throughput results.
