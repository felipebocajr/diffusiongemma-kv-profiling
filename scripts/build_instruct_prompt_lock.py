#!/usr/bin/env python3
"""Build a 4,096-token instruction-framed prompt lock for DiffusionGemma H100 throughput."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_RAW_LOCK = PROJECT_ROOT / "prompts" / "pg19_test_4096_redhat_fp8.json"
OUTPUT_LOCK = PROJECT_ROOT / "prompts" / "pg19_instruct_4096_redhat_fp8.json"

MODEL_REPOSITORY = "RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic"
MODEL_REVISION = "3b3dae4697494da5a290e9c0461954449e76c4f5"
TARGET_TOKENS = 4096


def token_ids_sha256(token_ids: list[int]) -> str:
    serialized = ",".join(str(item) for item in token_ids).encode("ascii")
    return hashlib.sha256(serialized).hexdigest()


def format_instruction_prompt(tok: Any, book_text_excerpt: str) -> str:
    user_instruction = (
        'Analyze the following historical document excerpt from "Reminiscences of Pioneer Days '
        'in St. Paul" by Frank Moore in exhaustive detail:\n\n'
        '"""\n'
        f"{book_excerpt_clean(book_text_excerpt)}\n"
        '"""\n\n'
        "Write an in-depth, structured academic analysis covering 8 comprehensive sections:\n"
        "1. Historical Setting and Territorial Frontier\n"
        "2. Early Settler Motivations and Settlement Patterns\n"
        "3. Frontier Social Dynamics and Community Formation\n"
        "4. Economic Realities, Commerce, and Trade Routes\n"
        "5. Infrastructure Development and Early Urbanization\n"
        "6. Notable Figures and Civic Leadership\n"
        "7. Historiographical Significance and Cultural Memory\n"
        "8. Critical Synthesis and Long-term Historical Legacy\n\n"
        "For each section, provide continuous, highly detailed prose paragraphs with concrete "
        "examples from the text. Produce a comprehensive, extensive essay of at least 1,200 words. "
        "Do not end early."
    )
    return str(
        tok.apply_chat_template(
            [{"role": "user", "content": user_instruction}],
            tokenize=False,
            add_generation_prompt=True,
        )
    )


def book_excerpt_clean(text: str) -> str:
    return text.strip()


def find_calibrated_tokens(tok: Any, full_book_text: str) -> tuple[list[int], str]:
    low = 1000
    high = len(full_book_text)
    best_tokens: list[int] = []
    best_prompt = ""

    while low <= high:
        mid = (low + high) // 2
        candidate_text = full_book_text[:mid]
        prompt = format_instruction_prompt(tok, candidate_text)
        tokens = tok.encode(prompt, add_special_tokens=False)

        if len(tokens) == TARGET_TOKENS:
            best_tokens = [int(item) for item in tokens]
            best_prompt = prompt
            break
        elif len(tokens) < TARGET_TOKENS:
            best_tokens = [int(item) for item in tokens]
            best_prompt = prompt
            low = mid + 1
        else:
            high = mid - 1

    if len(best_tokens) != TARGET_TOKENS:
        # Fine-tune with token adjustments if needed
        raise RuntimeError(f"Could not calibrate to exactly {TARGET_TOKENS} tokens (got {len(best_tokens)})")

    return best_tokens, best_prompt


def main() -> None:
    print(f"Loading tokenizer for {MODEL_REPOSITORY} @ {MODEL_REVISION}...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_REPOSITORY,
        revision=MODEL_REVISION,
    )

    if INPUT_RAW_LOCK.exists():
        print(f"Loading raw prompt text from {INPUT_RAW_LOCK}...")
        raw_payload = json.loads(INPUT_RAW_LOCK.read_text(encoding="utf-8"))
        full_book_text = tokenizer.decode(raw_payload["token_ids"])
        source_metadata = raw_payload["source"]
        tokenizer_metadata = raw_payload["tokenizer"]
    elif OUTPUT_LOCK.exists():
        print(f"Loading source metadata from {OUTPUT_LOCK}...")
        existing_payload = json.loads(OUTPUT_LOCK.read_text(encoding="utf-8"))
        full_prompt = tokenizer.decode(existing_payload["token_ids"])
        # Extract book excerpt between """ delimiters
        full_book_text = full_prompt.split('"""\n')[1].split('\n"""')[0]
        source_metadata = existing_payload["source"]
        tokenizer_metadata = existing_payload["tokenizer"]
    else:
        raise FileNotFoundError(f"Neither {INPUT_RAW_LOCK} nor {OUTPUT_LOCK} exists")

    print(f"Extracted {len(full_book_text)} characters of source book text.")

    tokens, formatted_prompt = find_calibrated_tokens(tokenizer, full_book_text)
    print(f"Calibrated prompt token count: {len(tokens)}")

    # Verify structural delimiters
    # <bos> (2), <|turn> (105), 'user' (2364) at start
    # '<turn|>\n<|turn>model\n' -> [106, 107, 105, 4368, 107] at end
    assert tokens[0] == 2, f"Expected <bos> token at index 0, got {tokens[0]}"
    assert tokens[1] == 105, f"Expected <|turn> token at index 1, got {tokens[1]}"
    assert tokens[-5:] == [106, 107, 105, 4368, 107], f"Expected model generation turn at end, got {tokens[-5:]}"

    computed_sha256 = token_ids_sha256(tokens)

    output_payload = {
        "document": {
            "publication_date": 1908,
            "short_book_title": "Reminiscences of Pioneer Days in St. Paul by Frank Moore (Instruction-framed)",
            "text_sha256": hashlib.sha256(formatted_prompt.encode("utf-8")).hexdigest(),
            "url": "http://www.gutenberg.org/ebooks/10146",
        },
        "input_tokens": TARGET_TOKENS,
        "schema_version": 1,
        "source": source_metadata,
        "token_ids": tokens,
        "token_ids_sha256": computed_sha256,
        "tokenizer": tokenizer_metadata,
    }

    OUTPUT_LOCK.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_LOCK.write_text(json.dumps(output_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_LOCK} successfully.")
    print(f"token_ids_sha256: {computed_sha256}")


if __name__ == "__main__":
    main()
