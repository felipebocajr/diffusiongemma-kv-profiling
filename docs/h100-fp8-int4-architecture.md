# H100/FP8 persistent KV-cache architecture

This document defines the data path that will be measured for
`KV_F16` and `INT4_CANVAS256`, plus the separate
`INT4_DEQUANT_F16_VALIDATE` numerical-validation run. The FP8 model artifact is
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

    PC[Committed paged INT4 payload] --> PR[Triton reads packed nibbles and per-channel F16 scales]
    SM[Request token_to_group and original_position] --> PR
    SB[Per-layer DGKVLayerScaleBank] --> PR
    RC[Layer RoPE cos_sin_cache] --> PR
    PR --> PO[Persistent-prefix output and LSE]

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

The current prompt or canvas is processed by FA4 as a dense tensor. FA4 does not
read the persistent INT4 pages. The Triton branch reads only groups whose state
is `COMMITTED`. A causal prompt or finalized canvas becomes persistent only
after the layer output has been computed, so the same tokens cannot appear in
both attention branches.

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
    SH[Validation-only original F16 shadow] --> E[K/V and attention error report]
    F --> E
    A --> E
```

`INT4_DEQUANT_F16_VALIDATE` records complete committed-cache F16
materialization and the validation-only original F16 shadow. Its latency and
throughput are never included in the formal performance comparison.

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
| `DiffusionGemmaRequestStates` | `token_to_group` `int32` | `[request_slots, max_model_len]` | Resolves explicit group identity without using `position // 256`. |
| `DiffusionGemmaRequestStates` | `original_position` `int32` | `[request_slots, max_model_len]` | Selects the layer RoPE row when K is read. |
| `DiffusionGemmaRequestStates` writer control | `layer_write_mask` `int32` | `[request_slots, max_groups]` | Proves that all 30 layers wrote payload and scales before commit; bits 0 through 29 correspond to model layers. |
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

The finalized canvas is scanned for EOS on the GPU before its causal write.
`group_valid_length` ends at the first EOS token, inclusive. Tokens after EOS
and padding keep `token_to_group = -1` and receive no packed-cache write. A
process error while any group is `WRITING` invalidates the request artifact;
the runner does not reuse its slot without resetting every metadata field.

## One-command RunPod execution graph

```mermaid
flowchart TD
    C[Explicit run_h100_fp8_int4_experiment --all] --> DS[Lock official GSM8K test revision on the volume]
    DS --> PF[Preflight: H100 sm90, image digest, source commit, offline model and datasets]
    PF --> KU[Compile/load Triton kernels and run GPU unit cases]
    KU --> VD[INT4_DEQUANT_F16_VALIDATE]
    VD --> DP[Direct packed-attention parity gate]
    DP --> MM[Eight processes: F16 and INT4 capacity at 1K, 16K, 64K, 128K]
    MM --> WF[Excluded KV_F16 warmup]
    WF --> WI[Excluded INT4_CANVAS256 warmup]
    WI --> T1[Independent timed process: KV_F16]
    T1 --> T2[INT4_CANVAS256]
    T2 --> T3[INT4_CANVAS256]
    T3 --> T4[KV_F16]
    T4 --> T5[KV_F16]
    T5 --> T6[INT4_CANVAS256]
    T6 --> PF16[Separate CUDA-event profile: KV_F16]
    PF16 --> PI4[Separate CUDA-event profile: INT4_CANVAS256]
    PI4 --> GF[Full GSM8K test: one process per mode]
    GF --> AR[Aggregate reports and write SHA256SUMS]
    AR --> RV[Retrieve and verify checksums locally]
    RV --> AU{Separate authorization to terminate Pod}
```

The image contains source, dependencies, vLLM patches, and Triton code. The
network volume contains model snapshots, dataset snapshots, and artifacts. The
image entrypoint starts SSH and an idle foreground process only; inference
begins only through the explicit experiment command.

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
- vLLM patches `0001`, `0002`, and `0003`, which register the cache dtype,
  allocate half-width pages and GPU metadata, expose normalized pre-RoPE K,
  limit causal writes at the first EOS, and export post-request counters;
- `triton_kernels.py` and `vllm_backend.py`, which implement the packed writer,
  complete-cache validation materialization, packed prefix attention, FA4 over
  current tokens, and stable output/LSE merging;
- `experiment.py` and `experiment_worker.py`, which define the isolated process
  order, atomic resume state, full GSM8K output, memory/throughput tables, and
  per-case K/V reconstruction, complete-cache materialization, packed-attention
  error tables, and checksums;
- `docker/h100-fp8-int4.Dockerfile` and the manual image workflow. The
  entrypoint starts SSH and an idle process only.

Local CPU tests and patch application verify contracts and syntax. The next
required evidence is the `kernels` stage on the pinned H100: it compiles Triton
for `sm_90` and checks lengths 1, 15, 16, 17, 255, 256, 257, 1,024, and 4,096 on
layers 14 and 29. Until that artifact and the subsequent numerical stage pass,
`INT4_CANVAS256` is not eligible for throughput results.
