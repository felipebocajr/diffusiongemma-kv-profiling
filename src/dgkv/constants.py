"""Pinned sources and scientific defaults for the experiment."""

from __future__ import annotations

CANVAS_LENGTH = 256
CANVAS_COUNT = 4
MAX_NEW_TOKENS = CANVAS_LENGTH * CANVAS_COUNT
SAMPLE_LIMIT = 256
SEED = 42
QUANT_GROUP_SIZE = 256
INT4_GROUP_METADATA_BYTES = 5 * 4
INT4_TOKEN_METADATA_BYTES = 2 * 4
INT4_UNPACK_METADATA_BYTES = (2 * 256 + 1) * 4
F16_BASELINE_SHA256 = "bf55c0a5002ef5205aa586079b798c567b483977267ccc04ad17bd6185859e6b"
CACHE_MODES = ("standard_f16", "int4_canvas256")
THROUGHPUT_MEASUREMENT_ORDER = (
    "standard_f16",
    "int4_canvas256",
    "int4_canvas256",
    "standard_f16",
    "standard_f16",
    "int4_canvas256",
)

HF_REPOSITORY = "unsloth/diffusiongemma-26B-A4B-it-GGUF"
HF_REVISION = "f4183a2c7a354128d02545752303c4354d165bf0"
GGUF_FILENAME = "diffusiongemma-26B-A4B-it-Q8_0.gguf"
GGUF_SHA256 = "dd43baf2fb49a842ea7c106a7f3ce8d2e862e7d28d798d1d86bf94b48e50a607"

LLAMA_CPP_REPOSITORY = "https://github.com/danielhanchen/llama.cpp.git"
LLAMA_CPP_REVISION = "ec5fbb4172905febe87edf2e5119eee4e2e80f85"

RUNPOD_BASE_IMAGE = (
    "runpod/pytorch@sha256:4d1721e62b56d345c83b4fd6090664be6daf9312caab5b2e76f23d8231941851"
)

FIXED_PROMPT = (
    "Write a self-contained, technically precise tutorial of at least 1,800 words "
    "explaining how a city can design a climate-resilient electric grid. Organize it "
    "into exactly eight titled sections, in this order: risk model, demand forecasting, "
    "generation mix, storage and transmission, real-time operations, cyber resilience, "
    "emergency response, and implementation roadmap. Use continuous prose paragraphs only, "
    "with concrete examples. Do not use bullet lists, tables, code, equations, or a "
    "conclusion before the eighth section."
)

MEMORY_CONTEXTS = {
    "1K": 1_024,
    "16K": 16_384,
    "64K": 65_536,
    "128K": 131_072,
}

# 25 sliding layers (8 KV heads x 256) and 5 full layers (2 KV heads x 512), K and V, F16.
KV_BYTES_PER_TOKEN_F16 = 225_280
