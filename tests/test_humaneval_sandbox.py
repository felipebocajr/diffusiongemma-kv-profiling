"""Tests for HumanEval code extraction and execution sandbox."""

from __future__ import annotations

from dgkv.int4_runtime.experiment_worker import (
    _execute_code_sandbox,
    _extract_code_completion,
)


def test_extract_code_completion_plain_text() -> None:
    prompt = "def add(a: int, b: int) -> int:\n    \"\"\"Add two numbers.\"\"\"\n"
    generation = "    return a + b\n"
    extracted = _extract_code_completion(prompt, generation)
    assert extracted == "    return a + b"


def test_extract_code_completion_markdown_fence() -> None:
    prompt = "def multiply(a: int, b: int) -> int:\n    \"\"\"Multiply two numbers.\"\"\"\n"
    generation = "```python\n    return a * b\n```\nHere is an explanation of the code."
    extracted = _extract_code_completion(prompt, generation)
    assert "return a * b" in extracted
    assert "explanation" not in extracted


def test_extract_code_completion_stops_at_next_function() -> None:
    prompt = "def foo() -> int:\n"
    generation = "    x = 1\n    return x\n\ndef test_foo():\n    assert foo() == 1\n"
    extracted = _extract_code_completion(prompt, generation)
    assert extracted == "    x = 1\n    return x"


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
