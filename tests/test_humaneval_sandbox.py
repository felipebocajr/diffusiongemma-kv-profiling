"""Tests for HumanEval code extraction and execution sandbox."""

from __future__ import annotations

import os

from dgkv.int4_runtime.experiment_worker import (
    _execute_code_sandbox,
    _extract_code_completion,
    _extract_gsm8k_answer,
    _humaneval_program,
    _quality_expected_answer,
)

PROMPT = 'from typing import List\n\n\ndef add(a: int, b: int) -> int:\n    """Add two numbers."""\n'
TEST = "def check(candidate):\n    assert candidate(2, 3) == 5\n"


def _passes(generation: str) -> bool:
    extracted = _extract_code_completion(generation, "add")
    passed, _ = _execute_code_sandbox(_humaneval_program(PROMPT, extracted, TEST, "add"), 5.0)
    return passed


def test_extract_code_completion_plain_text_continuation() -> None:
    assert _extract_code_completion("    return a + b\n", "add") == "    return a + b"
    assert _passes("    return a + b\n")


def test_extract_code_completion_markdown_fence_drops_prose() -> None:
    generation = "```python\n    return a + b\n```\nHere is an explanation of the code."
    extracted = _extract_code_completion(generation, "add")
    assert "return a + b" in extracted
    assert "explanation" not in extracted
    assert _passes(generation)


def test_chat_reply_keeps_imports_and_helper_functions() -> None:
    """A chat-style reply redefines the whole function; nothing may be cut.

    The old extractor stopped at the first top-level ``def`` after an import,
    which dropped the entry point itself from exactly this kind of reply.
    """
    generation = (
        "Sure! Here is the implementation:\n\n"
        "```python\n"
        "import math\n\n"
        "def _helper(value: int) -> int:\n"
        "    return int(math.fabs(value))\n\n"
        "def add(a: int, b: int) -> int:\n"
        "    return _helper(a) + _helper(b)\n"
        "```\n"
    )
    extracted = _extract_code_completion(generation, "add")
    assert "def _helper" in extracted and "def add" in extracted and "import math" in extracted
    assert _passes(generation)


def test_block_defining_the_entry_point_is_preferred() -> None:
    generation = (
        "```python\nprint('usage example')\n```\n"
        "```python\ndef add(a, b):\n    return a + b\n```\n"
    )
    assert _extract_code_completion(generation, "add").startswith("def add")


def test_gsm8k_extraction_prefers_the_final_hash_line() -> None:
    assert _extract_gsm8k_answer("3 + 4 = 7 apples, and 2 more.\n#### 9") == ("9", "final_hash_line")
    assert _extract_gsm8k_answer("#### 1,234.00") == ("1234", "final_hash_line")
    assert _extract_gsm8k_answer("So the total is $18.") == ("18", "last_number")
    assert _extract_gsm8k_answer("no digits here") == ("", "none")


def test_gsm8k_expected_answer_uses_the_same_canonical_form() -> None:
    row = {"answer": "Janet has 16 - 3 - 4 = <<16-3-4=9>>9 eggs.\n#### 1,800"}
    assert _quality_expected_answer(row) == "1800"


def test_sandbox_runs_in_a_bare_scratch_environment(monkeypatch) -> None:
    monkeypatch.setenv("DGKV_SECRET_FOR_TEST", "must-not-leak")
    code = (
        "import os\n"
        "assert 'DGKV_SECRET_FOR_TEST' not in os.environ\n"
        f"assert os.getcwd() != {os.getcwd()!r}\n"
    )
    passed, error = _execute_code_sandbox(code, timeout_seconds=5.0)
    assert passed is True, error


def test_sandbox_executes_passing_code() -> None:
    code = """
def is_even(n: int) -> bool:
    return n % 2 == 0

def check(fn):
    assert fn(2) is True
    assert fn(3) is False

check(is_even)
"""
    passed, error = _execute_code_sandbox(code, timeout_seconds=2.0)
    assert passed is True
    assert error == ""


def test_sandbox_catches_assertion_failure() -> None:
    code = """
def is_even(n: int) -> bool:
    return True

def check(fn):
    assert fn(3) is False

check(is_even)
"""
    passed, error = _execute_code_sandbox(code, timeout_seconds=2.0)
    assert passed is False
    assert "AssertionError" in error or "exited with" in error


def test_sandbox_catches_syntax_error() -> None:
    code = """
def broken():
    return return 1
"""
    passed, error = _execute_code_sandbox(code, timeout_seconds=2.0)
    assert passed is False
    assert "SyntaxError" in error or "exited with" in error


def test_sandbox_terminates_infinite_loop_on_timeout() -> None:
    code = """
while True:
    pass
"""
    passed, error = _execute_code_sandbox(code, timeout_seconds=0.5)
    assert passed is False
    assert "Timed out" in error
