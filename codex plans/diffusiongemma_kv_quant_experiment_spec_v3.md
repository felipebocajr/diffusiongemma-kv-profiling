# Experimental Specification — Canvas-Aligned Online KV-Cache Quantization for DiffusionGemma

## 1. Goal

Test whether DiffusionGemma's 256-token canvas can be used as the natural quantization group for online KV-cache quantization.

Main hypothesis:

> When a canvas is fully refined and committed to the KV cache, compute its quantization scales once, quantize its K/V tensors, append them to the cache, and keep those scales fixed for the rest of generation.

The experiment should isolate the effect of **canvas-aligned grouping**, not variable bit-width or complex quantization schemes.

---

## 2. Model

Use:

**`diffusiongemma-26B-A4B-it-Q8_0.gguf`**

Reuse the existing RunPod environment and the code/instrumentation from the previous DiffusionGemma profiling experiment.

Relevant generation behavior:

- canvas size: 256 tokens
- canvases are fully refined before being committed to the persistent KV cache
- previously committed canvases remain unchanged
- prompt length is arbitrary

---

## 3. What to Quantize

Quantize the **persistent committed KV cache**:

- **K cache:** quantized
- **V cache:** quantized
- transient K/V generated during refinement of the active canvas: **do not quantize**
- model weights: unchanged from the Q8_0 GGUF
- other activations: unchanged

The previous profiling experiment showed that, for DiffusionGemma, both **K and V exhibit relevant channel-wise outlier structure**. Therefore, use the same per-channel quantization strategy for both K and V in this experiment.

---

## 4. Quantization Format

Use:

**Uniform symmetric INT4**

Do not use:

- mixed precision
- variable bit-width
- non-uniform quantization
- zero-point
- sparse FP16 outlier storage
- learned/adaptive quantizers

For each quantization group $g$, KV head $h$, and channel $j$:

$$
s_{g,h,j}
=
\frac{\max_{t \in g}|X_{t,h,j}|}{7}
$$

where $X$ is either K or V.

Quantization:

$$
X^q_{t,h,j}
=
\operatorname{clip}
\left(
\operatorname{round}
\left(
\frac{X_{t,h,j}}{s_{g,h,j}}
\right),
-7,
7
\right)
$$

Dequantization:

$$
\hat X_{t,h,j}
=
s_{g,h,j}X^q_{t,h,j}
$$

Store separate scale tensors for K and V.

---

## 5. RoPE

### Keys

Quantize **K before RoPE**.

Write path:

```text
pre-RoPE K
→ compute per-channel scales
→ INT4 quantization
→ persistent K cache
```

Read path:

```text
INT4 K
→ dequantization
→ apply RoPE using original token positions
→ attention
```

This preserves the per-channel structure observed before RoPE.

### Values

V does not receive RoPE.

Quantize V directly before storing it in the persistent KV cache.

---

## 6. Quantization Groups

### Generated tokens

Use:

$$
1\ canvas = 1\ quantization\ group
$$

For every committed canvas $C_i$:

```text
C1 → INT4 K/V + scales S_K_C1 / S_V_C1
C2 → INT4 K/V + scales S_K_C2 / S_V_C2
C3 → INT4 K/V + scales S_K_C3 / S_V_C3
```

When a new canvas is committed:

- compute scales only for the new canvas
- quantize only the new canvas
- append it to the cache
- never recompute scales for previous canvases
- never re-quantize previous canvases

Different canvases may use different scale values.

### Prompt

The prompt is not a canvas and may have arbitrary length.

Use fixed contiguous **256-token quantization groups** for prompt K/V.

The last prompt group may contain fewer than 256 valid tokens.

Example:

```text
P0: 256 tokens
P1: 256 tokens
P2: remaining prompt tokens
C1: 256 tokens
C2: 256 tokens
...
```

Do not infer group identity only with:

```text
floor(token_position / 256)
```

because the prompt and partial groups can shift canvas boundaries.

---

## 7. Metadata

Each quantization group must have explicit metadata.

Conceptually:

```text
group_id
start_offset
valid_length
K_scale_index
V_scale_index
token_to_group[token_position]
original_token_position[token_position]
```

Scale storage:

```text
K_scales[layer][group, kv_head, channel]
V_scales[layer][group, kv_head, channel]
```

If the existing backend is paged, prefer:

```text
page_to_quant_group[page_id] → group_id
```

and use the corresponding K/V scale tensors from GPU memory.

The attention kernel must be able to identify which group a K/V tile belongs to and load the correct scales.

---

## 8. Partial Groups / EOS

Support:

```text
valid_length < 256
```

when necessary.

Scale computation must use only valid tokens.

Do not include padding when calculating:

$$
\max |K|
\quad\text{or}\quad
\max |V|
$$

---

## 9. Attention Read Path

During refinement of the active canvas, previously committed KV is read repeatedly.

For each cached tile:

### K

```text
INT4 K tile
→ load K scale
→ dequantize
→ apply RoPE
→ QKᵀ
```

### V

```text
INT4 V tile
→ load V scale
→ dequantize
→ attention output
```

A fused implementation is desirable later, but the first implementation should prioritize numerical correctness over kernel optimization.

---

## 10. Experiments

Minimum configurations:

### A. Baseline — `STANDARD_F16`

Persistent KV cache in F16, matching the previous Flash Attention experiment.

### B. Proposed method — `INT4_CANVAS256`

- K: INT4 symmetric, pre-RoPE, per-channel
- V: INT4 symmetric, per-channel
- generated KV groups: one group per canvas
- prompt groups: 256-token chunks
- scales computed online when each group is committed

There is no group-size or prompt-group ablation in this experiment. `group_size=256`
is an invariant: it is not exposed as a CLI option and any conflicting configuration
must fail validation.

---

## 11. Measurements

Reuse the previous experiment's prompts, seeds, layers/heads, and evaluation utilities when possible.

Measure:

### Quantization error

For K and V:

- MSE
- MAE
- max absolute error

### Attention impact

For layers 15/index 14 and 30/index 29, KV head 0:

- error in $QK^\top$
- error in attention probabilities
- error in attention output

### End-to-end

- output differences against the F16 KV baseline
- existing quality metric from the previous setup, if available
- KV-cache memory usage
- scale/metadata overhead
- latency/throughput after correctness is validated

Also record scale statistics per:

```text
layer × head × group × channel
```

### Throughput

Use one excluded warmup per mode followed by three valid measurements per mode in
this fixed order:

```text
STANDARD_F16, INT4_CANVAS256, INT4_CANVAS256,
STANDARD_F16, STANDARD_F16, INT4_CANVAS256
```

Synchronize GPU boundaries and record generation tokens/s, end-to-end tokens/s,
prefill time, refinement-and-commit time, quantization time, and total time. Model
loading, notebook startup, and artifact writes are outside the timed interval. A
measurement with fewer than 1,024 generated tokens is invalid.

### Memory capacity reservation

For `INT4_CANVAS256` only, reserve real cache tensors at 1K, 16K, 64K, and 128K
tokens and measure each component with `ggml_nbytes`. No 128K prompt or benchmark is
used. Report packed payload, K scales, V scales, all group/read-path metadata, total KV,
weights, and total model state. The one-group F16 quantization staging buffer is transient
and remains outside the persistent-KV accounting boundary. Compare against the archived F16 report whose exact
SHA-256 is:

```text
bf55c0a5002ef5205aa586079b798c567b483977267ccc04ad17bd6185859e6b
```

---

## 12. Implementation Order

1. Reuse the existing DiffusionGemma/RunPod experiment.
2. Identify interception points for:
   - pre-RoPE K
   - V before persistent-cache write
   - canvas commit
3. Implement group metadata.
4. Implement symmetric INT4 K/V quantization and dequantization.
5. Validate numerical correctness against F16.
6. Implement canvas-aligned grouping.
7. Add the fixed sequential throughput protocol and capacity-only memory test.
8. Only then optimize/fuse kernels.

Repository and image preparation happen before GPU allocation. Baseline and INT4
run sequentially in independent processes on the same future A100 80GB PCIe Pod;
they are never run simultaneously. No Pod is created or started during repository
implementation.

---

## 13. Core Research Question

> Can DiffusionGemma's committed 256-token canvas serve as an effective online quantization group for per-channel INT4 K/V cache quantization, allowing scales to be computed once per canvas and frozen without re-quantizing previous cache contents?

The result should be evaluated as a trade-off between:

- quantization error
- generation quality
- KV-cache memory reduction
- scale/metadata overhead
- online scale-computation cost
- implementation/kernel complexity
