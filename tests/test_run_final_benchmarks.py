"""The final run changes only what its protocol records, and keeps evidence first."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from dgkv.int4_runtime import experiment_worker as real_worker
from dgkv.int4_runtime.config import load_h100_int4_config
from dgkv.int4_runtime.layout import CACHE_MODE_BF16, CACHE_MODE_DIRECT, CACHE_MODE_VALIDATE

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "run_final_benchmarks", ROOT / "scripts" / "run_final_benchmarks.py"
)
final = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(final)

BASE = load_h100_int4_config(ROOT / "configs" / "h100_fp8_int4.yaml")


def test_mode_names_are_the_runtime_contracts() -> None:
    assert (final.CACHE_MODE_BF16, final.CACHE_MODE_DIRECT, final.CACHE_MODE_VALIDATE) == (
        CACHE_MODE_BF16,
        CACHE_MODE_DIRECT,
        CACHE_MODE_VALIDATE,
    )


def test_final_config_changes_only_the_context_budget() -> None:
    changed = dataclasses.asdict(final.final_config(BASE))
    pinned = dataclasses.asdict(BASE)
    assert {key for key in pinned if pinned[key] != changed[key]} == {
        "max_model_len",
        "max_num_batched_tokens",
    }
    assert changed["max_model_len"] == changed["max_num_batched_tokens"] == 9216
    for mode in (CACHE_MODE_BF16, CACHE_MODE_DIRECT, CACHE_MODE_VALIDATE):
        formal = BASE.engine_kwargs(mode)
        extended = final.final_config(BASE).engine_kwargs(mode)
        assert {key for key in formal if formal[key] != extended[key]} == {
            "max_model_len",
            "max_num_batched_tokens",
        }


def test_the_context_budget_covers_every_request_and_int4_group() -> None:
    # PG-19 timing, the gate, and a quality prompt shorter than 1,024 tokens.
    assert final.PROMPT_TOKENS + final.T_FWD_OUTPUT_TOKENS <= final.MAX_MODEL_LEN
    assert final.PROMPT_TOKENS + final.GATE_OUTPUT_TOKENS == final.MAX_MODEL_LEN
    assert 1024 + final.QUALITY_MAX_TOKENS == final.MAX_MODEL_LEN
    # Patch 0002 sizes the INT4 metadata as ceil(max_model_len / 256) groups.
    groups = (final.MAX_MODEL_LEN + 255) // 256
    assert groups == final.PROMPT_TOKENS // 256 + final.GATE_OUTPUT_TOKENS // 256
    assert final.QUALITY_MAX_TOKENS % 256 == 0 and final.T_FWD_OUTPUT_TOKENS // 256 == 8


@pytest.mark.parametrize("graphs", [False, True])
def test_the_wrapper_sets_the_graph_policy_and_the_triton_moe_kernel(graphs: bool) -> None:
    formal = final.final_config(BASE).engine_kwargs(CACHE_MODE_BF16)
    received: dict[str, Any] = {}
    record: dict[str, Any] = {}
    final.engine_llm(
        lambda **kwargs: received.update(kwargs), graphs=graphs, moe_backend="triton", record=record
    )(**formal)
    expected = {**formal, "enforce_eager": not graphs, "moe_backend": "triton"}
    assert received == expected and record == expected


def test_the_wrapper_refuses_arguments_that_are_not_the_formal_ones() -> None:
    with pytest.raises(final.FinalRunError, match="formal engine arguments"):
        final.engine_llm(lambda **kwargs: None, graphs=True, moe_backend="triton")(model="m")


def test_int4_never_runs_under_graphs() -> None:
    for mode in (CACHE_MODE_DIRECT, CACHE_MODE_VALIDATE):
        with pytest.raises(final.FinalRunError, match="CUDA graphs"):
            final.require_eager_for_int4(mode, True)
        final.require_eager_for_int4(mode, False)
    final.require_eager_for_int4(CACHE_MODE_BF16, True)
    assert [e.name for e in final.EXECUTIONS if e.graphs] == ["bf16-default"]


def test_the_gates_run_first_and_selection_keeps_the_canonical_order() -> None:
    assert [e.name for e in final.EXECUTIONS] == [
        "attention-gate",
        "int4-validate",
        "bf16-default",
        "int4-eager",
        "bf16-eager",
    ]
    attention, int4 = final.EXECUTIONS[:2]
    assert attention.mode == final.ATTENTION_GATE_MODE and not attention.graphs and not attention.benchmarks
    assert int4.mode == CACHE_MODE_VALIDATE and not int4.benchmarks
    assert final.GATES == ("attention-gate", "int4-validate")
    chosen = final.selected_executions(["bf16-eager", "int4-validate", "attention-gate"])
    assert [e.name for e in chosen] == ["attention-gate", "int4-validate", "bf16-eager"]
    with pytest.raises(final.FinalRunError, match="unsupported"):
        final.selected_executions(["bogus"])


def test_the_protocol_records_every_departure_from_the_pinned_config() -> None:
    protocol = final.protocol()
    assert protocol["chat_template_kwargs"] == {"enable_thinking": True}
    assert protocol["max_model_len"] == protocol["max_num_batched_tokens"] == 9216
    assert protocol["moe_backend"] == "triton"
    assert protocol["t_fwd"]["output_tokens"] == 2048
    assert protocol["gate"]["context_tokens"] == 9216
    assert protocol["quality"]["max_tokens"] == 8192
    assert len(protocol["executions"]) == 5
    json.dumps(protocol)


def test_the_protocol_records_the_attention_fixes_and_their_guards() -> None:
    attention = final.protocol()["attention"]
    assert [fix["id"] for fix in attention["fixes"]] == [
        "vllm#46659",
        "flash-attention#154",
        "vllm#51994",
        "vllm b136cc2",
    ]
    assert attention["gate"] == "attention-gate"
    assert attention["step_guard"] == {"examples": 32, "max_mean_steps_per_full_canvas": 16.0}


def test_the_image_patches_are_recorded_by_content(tmp_path: Path) -> None:
    (tmp_path / "patches" / "vllm").mkdir(parents=True)
    (tmp_path / "patches" / "flash-attention").mkdir()
    (tmp_path / "patches" / "vllm" / "0006-x.patch").write_bytes(b"six")
    (tmp_path / "patches" / "flash-attention" / "0001-y.patch").write_bytes(b"one")
    (tmp_path / "FLASH_ATTENTION_COMMIT").write_text("803020a8\n")
    assert final.image_patches(tmp_path) == {
        "patches": {
            "flash-attention/0001-y.patch": hashlib.sha256(b"one").hexdigest(),
            "vllm/0006-x.patch": hashlib.sha256(b"six").hexdigest(),
        },
        "flash_attention_commit": "803020a8",
    }
    assert final.image_patches(tmp_path / "missing") == {"patches": {}, "flash_attention_commit": None}


class _Tokenizer:
    """Renders ``<think>`` as id 98 when thinking is on; decodes a tiny vocabulary."""

    vocabulary = {7: "draft", 500: "#### 18", 501: "#### 5", 600: "```python\ndef f():\n    return 1\n```"}

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(self, messages, **kwargs) -> str:
        self.calls.append(kwargs)
        prefix = "<think>" if kwargs.get("enable_thinking") else ""
        return prefix + messages[0]["content"]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens is False
        return ([2, 98] if text.startswith("<think>") else [2]) + [len(text)]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        assert skip_special_tokens
        return " ".join(self.vocabulary[i] for i in ids if i in self.vocabulary)


def test_prompts_switch_thinking_on_and_require_the_think_token() -> None:
    tokenizer = _Tokenizer()
    ids = final.thinking_prompt_ids(tokenizer, "question")
    assert 98 in ids
    assert tokenizer.calls == [{"tokenize": False, "add_generation_prompt": True, "enable_thinking": True}]

    class _NoThinking(_Tokenizer):
        def apply_chat_template(self, messages, **kwargs) -> str:
            return messages[0]["content"]

    with pytest.raises(final.FinalRunError, match="thinking is off"):
        final.thinking_prompt_ids(_NoThinking(), "question")


def test_the_answer_is_what_follows_the_last_closed_thought() -> None:
    assert final.split_answer([100, 7, 7, 101, 500, 106]) == ("closed", [500, 106], 4)
    assert final.split_answer([100, 7, 101, 7, 100, 7, 101, 501]) == ("closed", [501], 7)
    assert final.split_answer([100, 7, 7, 7]) == ("unterminated", [], 4)
    assert final.split_answer([500, 106]) == ("absent", [500, 106], 0)


def _telemetry(request_id: str, tokens: int = 10, **extra: Any) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "finalized_tokens": tokens,
        "denoising_forwards": 3,
        "causal_encoder_forwards": 1,
        "request_wall_seconds": 0.5,
        "prefill_cuda_seconds": 0.01,
        "steps": [],
        **extra,
    }


def test_the_telemetry_tail_reads_incrementally_and_waits_for_whole_lines(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.jsonl"
    tail = final.TelemetryTail(path)
    with pytest.raises(final.FinalRunError, match="no telemetry"):
        tail.find("0", timeout_seconds=0.01)
    first = json.dumps(_telemetry("30-ffff")) + "\n" + json.dumps(_telemetry("3-abcd"))
    path.write_text(first[:-5], encoding="utf-8")
    # "3" must not match "30-ffff", and the partial record is not read yet.
    with pytest.raises(final.FinalRunError):
        tail.find("3", timeout_seconds=0.01)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(first[-5:] + "\n")
    assert tail.find("3")["request_id"] == "3-abcd"
    assert tail.find("30")["request_id"] == "30-ffff"


def test_pg19_is_complete_only_when_one_attempt_has_every_repeat(tmp_path: Path) -> None:
    path = tmp_path / "pg19.jsonl"
    assert not final.pg19_complete(path)
    path.write_text(
        "".join(json.dumps({"attempt": 1, "repeat": r}) + "\n" for r in range(3))
        + "".join(json.dumps({"attempt": 2, "repeat": r}) + "\n" for r in range(5)),
        encoding="utf-8",
    )
    assert not final.pg19_complete(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"attempt": 2, "repeat": 5}) + "\n")
    assert final.pg19_complete(path)


def test_attempt_numbers_count_every_attempt_file(tmp_path: Path) -> None:
    assert final.next_attempt(tmp_path / "missing") == 1
    (tmp_path / "child_attempt_01.log").write_text("")
    (tmp_path / "vllm_telemetry_attempt_03.jsonl").write_text("")
    (tmp_path / "pg19.jsonl").write_text("")
    assert final.next_attempt(tmp_path) == 4


def test_generation_evidence_drops_the_outdated_throughputs() -> None:
    generation = {
        "finalized_output_tokens": 2048,
        "tps_observed": 1.0,
        "tps_report_style": 2.0,
        "t_fwd_denoise_seconds": 0.04,
        "tpf": 7.0,
        "telemetry": {"request_id": "0"},
    }
    assert final.generation_evidence(generation) == {
        "finalized_output_tokens": 2048,
        "telemetry": {"request_id": "0"},
    }


def test_checksums_use_the_sha256sum_format(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.json").write_bytes(b"x")
    (tmp_path / "run.json").write_bytes(b"{}")
    lines = final.write_checksums(tmp_path).read_text().splitlines()
    assert lines == [
        f"{hashlib.sha256(b'x').hexdigest()}  a/x.json",
        f"{hashlib.sha256(b'{}').hexdigest()}  run.json",
    ]


# -- the benchmark loop, against the real scoring functions ------------------


class _Output:
    def __init__(self, request_id: str, token_ids: list[int]) -> None:
        self.request_id = request_id
        self.outputs = [
            types.SimpleNamespace(token_ids=token_ids, text="fused", finish_reason="stop", stop_reason="106")
        ]


class _LLM:
    """Answers each prompt from a script and writes the engine's telemetry line."""

    def __init__(
        self,
        telemetry_path: Path,
        answers: list[list[int]],
        int4: dict | None = None,
        canvas_steps: int | None = None,
    ) -> None:
        self.telemetry_path = telemetry_path
        self.answers = answers
        self.int4 = int4
        # With per-step telemetry: two full canvases of this many steps, then a partial one.
        self.canvas_steps = canvas_steps
        self.calls = 0

    def generate(self, prompt: dict, sampling: Any, use_tqdm: bool = False) -> list[_Output]:
        assert 98 in prompt["prompt_token_ids"] and sampling == "quality-sampling"
        request_id = str(self.calls)
        token_ids = self.answers[self.calls % len(self.answers)]
        self.calls += 1
        extra: dict[str, Any] = {} if self.int4 is None else {"int4_runtime": dict(self.int4)}
        if self.canvas_steps is not None:
            extra["steps"] = [
                {"phase": "causal_append", "canvas_index": canvas, "step_in_canvas": steps, "finalized_tokens": tokens}
                for canvas, steps, tokens in ((1, self.canvas_steps, 256), (2, self.canvas_steps, 256), (3, 3, 40))
            ]
        with self.telemetry_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_telemetry(f"{request_id}-beef", len(token_ids), **extra)) + "\n")
        return [_Output(request_id, token_ids)]


def _worker(gsm8k: int, humaneval: int) -> types.SimpleNamespace:
    names = (
        "ExperimentWorkerError",
        "_assert_int4_runtime_contract",
        "_int4_violation_limit",
        "_gsm8k_user_message",
        "_humaneval_user_message",
        "_extract_gsm8k_answer",
        "_quality_expected_answer",
        "_quality_question_sha256",
        "_extract_code_completion",
        "_humaneval_program",
        "_execute_code_sandbox",
        "_termination_kind",
        "token_ids_sha256",
    )
    rows = [{"index": i, "question": f"q{i}", "answer": "so #### 18"} for i in range(gsm8k)]
    tasks = [
        {
            "index": i,
            "task_id": f"HumanEval/{i}",
            "prompt": 'def f():\n    """Return one."""\n',
            "test": "def check(candidate):\n    assert candidate() == 1\n",
            "entry_point": "f",
        }
        for i in range(humaneval)
    ]
    return types.SimpleNamespace(
        **{name: getattr(real_worker, name) for name in names},
        _gsm8k_rows=lambda config: (rows, {"sha256": "g"}),
        _humaneval_rows=lambda config: (tasks, {"sha256": "h"}),
    )


def _benchmark(tmp_path: Path, benchmark: str, llm: _LLM, mode: str, guard: Counter | None = None, **sizes):
    base = dataclasses.replace(
        BASE, gsm8k_expected_examples=sizes.get("gsm8k", 3), humaneval_expected_examples=sizes.get("humaneval", 2)
    )
    config = final.output_config(final.final_config(base), min_tokens=0, max_tokens=final.QUALITY_MAX_TOKENS)
    worker = _worker(base.gsm8k_expected_examples, base.humaneval_expected_examples)
    prepared = final.prepare_benchmark(benchmark, worker=worker, base=base, tokenizer=_Tokenizer())
    return final._run_benchmark(
        prepared,
        worker=worker,
        base=base,
        quality_config=config,
        mode=mode,
        initialized={"llm": llm, "tokenizer": _Tokenizer(), "sampling": "quality-sampling"},
        tail=final.TelemetryTail(llm.telemetry_path),
        directory=tmp_path,
        attempt=1,
        guard=Counter() if guard is None else guard,
    )


def test_gsm8k_scores_only_the_answer_after_the_thought(tmp_path: Path) -> None:
    # The thought mentions "#### 5"; only the answer after it counts.
    llm = _LLM(tmp_path / "t.jsonl", [[100, 501, 101, 500, 106], [100, 7, 7], [500, 106]])
    summary = _benchmark(tmp_path, "gsm8k", llm, CACHE_MODE_BF16)
    records = final.read_jsonl(tmp_path / "gsm8k.jsonl")
    assert summary["generated_this_attempt"] == 3
    assert [r["thinking"]["state"] for r in records] == ["closed", "unterminated", "absent"]
    assert [r["exact_match"] for r in records] == [True, False, True]
    assert records[0]["answer_text"] == "#### 18" and records[1]["answer_text"] == ""
    assert records[0]["telemetry"]["request_id"] == "0-beef"
    assert all(r["int4_contract_violation"] is None for r in records)


def test_humaneval_runs_the_answer_and_never_an_unclosed_thought(tmp_path: Path) -> None:
    llm = _LLM(tmp_path / "t.jsonl", [[100, 7, 101, 600, 106], [100, 600, 7]])
    _benchmark(tmp_path, "humaneval", llm, CACHE_MODE_BF16)
    first, second = final.read_jsonl(tmp_path / "humaneval.jsonl")
    assert first["passed"] is True and first["extracted_code"].startswith("def f():")
    assert second["passed"] is False and "never closed" in second["error_message"]


def test_every_prompt_is_checked_against_the_context_budget_before_generation() -> None:
    base = dataclasses.replace(BASE, gsm8k_expected_examples=2)
    worker = _worker(2, 0)

    class _Long(_Tokenizer):
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [2, 98] + [5] * 1023

    with pytest.raises(final.FinalRunError, match="exceeds max_model_len"):
        final.prepare_benchmark("gsm8k", worker=worker, base=base, tokenizer=_Long())
    prepared = final.prepare_benchmark("gsm8k", worker=worker, base=base, tokenizer=_Tokenizer())
    assert sorted(prepared["prompts"]) == [0, 1] and prepared["longest_prompt_tokens"] == 3


def test_a_resumed_benchmark_generates_only_what_is_missing(tmp_path: Path) -> None:
    (tmp_path / "gsm8k.jsonl").write_text(json.dumps({"index": 1}) + "\n", encoding="utf-8")
    llm = _LLM(tmp_path / "t.jsonl", [[100, 7, 101, 500]])
    summary = _benchmark(tmp_path, "gsm8k", llm, CACHE_MODE_BF16)
    assert summary["generated_this_attempt"] == 2 and llm.calls == 2
    assert sorted(r["index"] for r in final.read_jsonl(tmp_path / "gsm8k.jsonl")) == [0, 1, 2]


def test_a_benchmark_prepared_for_a_subset_generates_and_resumes_only_within_it(tmp_path: Path) -> None:
    base = dataclasses.replace(BASE, gsm8k_expected_examples=6)
    config = final.output_config(final.final_config(base), min_tokens=0, max_tokens=final.QUALITY_MAX_TOKENS)
    worker = _worker(6, 0)
    prepared = final.prepare_benchmark("gsm8k", worker=worker, base=base, tokenizer=_Tokenizer())
    every_second = {
        **prepared,
        "rows": {i: prepared["rows"][i] for i in (0, 2, 4)},
        "prompts": {i: prepared["prompts"][i] for i in (0, 2, 4)},
    }
    (tmp_path / "gsm8k.jsonl").write_text(json.dumps({"index": 2}) + "\n", encoding="utf-8")
    llm = _LLM(tmp_path / "t.jsonl", [[100, 7, 101, 500]])
    summary = final._run_benchmark(
        every_second,
        worker=worker,
        base=base,
        quality_config=config,
        mode=CACHE_MODE_BF16,
        initialized={"llm": llm, "tokenizer": _Tokenizer(), "sampling": "quality-sampling"},
        tail=final.TelemetryTail(llm.telemetry_path),
        directory=tmp_path,
        attempt=1,
        guard=Counter(),
    )
    assert summary["examples"] == 3 and summary["generated_this_attempt"] == 2 and llm.calls == 2
    assert [r["index"] for r in final.read_jsonl(tmp_path / "gsm8k.jsonl")] == [2, 0, 4]


def test_no_thought_channel_in_the_first_answers_aborts(tmp_path: Path) -> None:
    llm = _LLM(tmp_path / "t.jsonl", [[500, 106]])
    with pytest.raises(final.FinalRunError, match="thought channel"):
        _benchmark(tmp_path, "gsm8k", llm, CACHE_MODE_BF16, gsm8k=final.THINKING_GUARD_EXAMPLES + 2)
    assert len(final.read_jsonl(tmp_path / "gsm8k.jsonl")) == final.THINKING_GUARD_EXAMPLES


def test_full_canvas_steps_come_from_commits_of_whole_canvases() -> None:
    telemetry = _telemetry(
        "r",
        steps=[
            {"phase": "denoise", "canvas_index": 1, "step_in_canvas": 1, "finalized_tokens": 0},
            {"phase": "causal_append", "canvas_index": 1, "step_in_canvas": 12, "finalized_tokens": 256},
            {"phase": "causal_append", "canvas_index": 2, "step_in_canvas": 5, "finalized_tokens": 100},
        ],
    )
    assert final.full_canvas_steps(telemetry) == [12]
    assert final.full_canvas_steps(_telemetry("r")) == []


def test_canvases_as_slow_as_an_ignored_causal_flag_stop_the_execution(tmp_path: Path) -> None:
    llm = _LLM(tmp_path / "t.jsonl", [[100, 7, 101, 500]], canvas_steps=26)
    with pytest.raises(final.FinalRunError, match="not honoring the per-request causal flag"):
        _benchmark(tmp_path, "gsm8k", llm, CACHE_MODE_BF16, gsm8k=final.STEP_GUARD_EXAMPLES + 3)
    # Evidence first: every example up to the verdict is on disk.
    assert len(final.read_jsonl(tmp_path / "gsm8k.jsonl")) == final.STEP_GUARD_EXAMPLES


def test_canvases_with_the_flag_honored_pass_the_step_guard(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    llm = _LLM(tmp_path / "t.jsonl", [[100, 7, 101, 500]], canvas_steps=11)
    summary = _benchmark(tmp_path, "gsm8k", llm, CACHE_MODE_BF16, gsm8k=final.STEP_GUARD_EXAMPLES + 3)
    assert summary["generated_this_attempt"] == final.STEP_GUARD_EXAMPLES + 3
    assert "[step-guard] 11.0 denoising steps per full canvas over 64 canvases" in capsys.readouterr().out


def test_the_step_guard_spans_the_benchmarks_of_an_attempt(tmp_path: Path) -> None:
    guard: Counter[str] = Counter()
    llm = _LLM(tmp_path / "t.jsonl", [[100, 7, 101, 500]], canvas_steps=26)
    _benchmark(tmp_path, "gsm8k", llm, CACHE_MODE_BF16, guard=guard, gsm8k=20)
    llm_code = _LLM(tmp_path / "t.jsonl", [[100, 7, 101, 600, 106]], canvas_steps=26)
    llm_code.calls = llm.calls
    with pytest.raises(final.FinalRunError, match="per-request causal flag"):
        _benchmark(tmp_path, "humaneval", llm_code, CACHE_MODE_BF16, guard=guard, gsm8k=20, humaneval=20)
    assert len(final.read_jsonl(tmp_path / "humaneval.jsonl")) == final.STEP_GUARD_EXAMPLES - 20


def test_the_step_guard_does_not_judge_without_full_canvases(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    llm = _LLM(tmp_path / "t.jsonl", [[100, 7, 101, 500]])
    _benchmark(tmp_path, "gsm8k", llm, CACHE_MODE_BF16, gsm8k=final.STEP_GUARD_EXAMPLES)
    assert "no full canvas" in capsys.readouterr().out


_VALID_INT4 = {
    "request_valid": True,
    "attention_fallbacks": 0,
    "denoiser_persistent_writes": 0,
    "committed_group_rewrites": 0,
    "invalid_nibble_codes": 0,
    "current_fa4_calls": 1,
    "causal_group_layer_writes": 1,
    "whole_cache_f16_materializations": 0,
    "whole_cache_f16_bytes": 0,
    "f16_shadow_allocated_bytes": 0,
    "packed_attention_calls": 1,
    "packed_payload_logical_bytes": 1,
    "scale_bank_logical_bytes": 1,
}


def test_int4_violations_are_recorded_until_the_limit(tmp_path: Path) -> None:
    llm = _LLM(tmp_path / "t.jsonl", [[100, 7, 101, 500]], int4={**_VALID_INT4, "request_valid": False})
    with pytest.raises(final.FinalRunError, match="systematic runtime defect"):
        _benchmark(tmp_path, "gsm8k", llm, CACHE_MODE_DIRECT)
    records = final.read_jsonl(tmp_path / "gsm8k.jsonl")
    # max(2, 1%) of three examples tolerates two; the third is kept, then fatal.
    assert len(records) == 3 and all("invalidated" in r["int4_contract_violation"] for r in records)


def test_int4_requests_that_keep_the_contract_pass(tmp_path: Path) -> None:
    llm = _LLM(tmp_path / "t.jsonl", [[100, 7, 101, 500]], int4=_VALID_INT4)
    _benchmark(tmp_path, "gsm8k", llm, CACHE_MODE_DIRECT)
    assert all(r["int4_contract_violation"] is None for r in final.read_jsonl(tmp_path / "gsm8k.jsonl"))


def test_a_bf16_request_reporting_int4_is_fatal_after_its_evidence(tmp_path: Path) -> None:
    llm = _LLM(tmp_path / "t.jsonl", [[100, 7, 101, 500]], int4=_VALID_INT4)
    with pytest.raises(final.FinalRunError, match="KV_BF16"):
        _benchmark(tmp_path, "gsm8k", llm, CACHE_MODE_BF16)
    assert len(final.read_jsonl(tmp_path / "gsm8k.jsonl")) == 1


# -- the parent: gate, keep-going, resume ------------------------------------


def _new_root(tmp_path: Path) -> Path:
    root = tmp_path / "final-run"
    root.mkdir()
    (root / "run.json").write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
    return root


def _child(outcomes: dict[str, int | str], ran: list[str]):
    def run_child(execution, root: Path, script_commit: str, attempt: int) -> int | str:
        # As ``_run_child`` does: every attempt leaves its log.
        ran.append(f"{execution.name}#{attempt}")
        directory = root / execution.name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"child_attempt_{attempt:02d}.log").write_text("")
        code = outcomes.get(execution.name, 0)
        if code == 0:
            (directory / "complete").write_text("{}")
        return code

    return run_child


@pytest.mark.parametrize("gate", ["attention-gate", "int4-validate"])
def test_a_failed_gate_stops_the_run(tmp_path: Path, gate: str) -> None:
    root = _new_root(tmp_path)
    ran: list[str] = []
    ok = final.run(root, list(final.EXECUTIONS), "abc", run_child=_child({gate: 1}, ran),
                   wait_for_idle_gpu=lambda: None)
    expected = ["attention-gate#1"] if gate == "attention-gate" else ["attention-gate#1", "int4-validate#1"]
    assert not ok and ran == expected
    exits = json.loads((root / "done").read_text())
    assert exits[gate] == 1 and list(exits)[-1] == gate
    assert (root / "SHA256SUMS").is_file()


def test_other_failures_do_not_stop_the_remaining_executions(tmp_path: Path) -> None:
    root = _new_root(tmp_path)
    ran: list[str] = []
    ok = final.run(root, list(final.EXECUTIONS), "abc", run_child=_child({"bf16-default": "silent"}, ran),
                   wait_for_idle_gpu=lambda: None)
    assert not ok
    assert ran == ["attention-gate#1", "int4-validate#1", "bf16-default#1", "int4-eager#1", "bf16-eager#1"]
    session = json.loads((root / "run.json").read_text())["sessions"][-1]
    assert session["exits"]["bf16-default"] == "silent" and session["exits"]["bf16-eager"] == 0


def test_a_resumed_run_skips_completed_executions_and_numbers_attempts(tmp_path: Path) -> None:
    root = _new_root(tmp_path)
    ran: list[str] = []
    final.run(root, list(final.EXECUTIONS), "abc", run_child=_child({"int4-eager": 1}, ran),
              wait_for_idle_gpu=lambda: None)
    ran.clear()
    assert final.run(root, list(final.EXECUTIONS), "abc", run_child=_child({}, ran),
                     wait_for_idle_gpu=lambda: None)
    assert ran == ["int4-eager#2"]
    assert len(json.loads((root / "run.json").read_text())["sessions"]) == 2


def test_int4_never_runs_before_the_gate_has_passed(tmp_path: Path) -> None:
    root = _new_root(tmp_path)
    (root / "attention-gate").mkdir()
    (root / "attention-gate" / "complete").write_text("{}")
    ran: list[str] = []
    ok = final.run(root, final.selected_executions(["int4-eager", "bf16-eager"]), "abc",
                   run_child=_child({}, ran), wait_for_idle_gpu=lambda: None)
    assert not ok and ran == ["bf16-eager#1"]
    exits = json.loads((root / "run.json").read_text())["sessions"][-1]["exits"]
    assert "INT4 gate has not passed" in exits["int4-eager"]


def test_nothing_runs_before_the_attention_gate_has_passed(tmp_path: Path) -> None:
    root = _new_root(tmp_path)
    ran: list[str] = []
    ok = final.run(root, final.selected_executions(["int4-validate", "bf16-eager"]), "abc",
                   run_child=_child({}, ran), wait_for_idle_gpu=lambda: None)
    assert not ok and ran == []
    exits = json.loads((root / "run.json").read_text())["sessions"][-1]["exits"]
    assert all("attention gate has not passed" in exits[name] for name in ("int4-validate", "bf16-eager"))


def test_a_diagnostic_execution_needs_no_attention_gate(tmp_path: Path) -> None:
    # The Triton diagnostic reuses ``run`` with its own execution.
    root = _new_root(tmp_path)
    ran: list[str] = []
    diagnostic = final.Execution("bf16-eager-triton", CACHE_MODE_BF16, graphs=False, benchmarks=True,
                                 timeout_seconds=60)
    assert final.run(root, [diagnostic], "abc", run_child=_child({}, ran), wait_for_idle_gpu=lambda: None)
    assert ran == ["bf16-eager-triton#1"]


def _gate_result(passed: bool) -> dict[str, Any]:
    case = {"layer_index": 14, "form": "current", "prefix_tokens": 0, "causal": True, "num_splits": 0, "passed": passed}
    return {
        "passed": passed,
        "failed_cases": int(not passed),
        "cases": [case],
        "max_tolerance_ratio": 0.3,
        "image": {"fixes": [{"fix": "vllm#46659", "present": True}], "passed": True},
        "prefix_priming": {"flag_dtype": "torch.int32", "layers": [], "passed": True},
    }


@pytest.mark.parametrize("passed", [True, False])
def test_the_attention_gate_records_its_evidence_before_its_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passed: bool
) -> None:
    from dgkv.int4_runtime import causal_gate

    seen: dict[str, Any] = {}

    def fake_gate(config: Any) -> dict[str, Any]:
        seen["config"] = config
        return _gate_result(passed)

    monkeypatch.setattr(final, "CONFIG", ROOT / "configs" / "h100_fp8_int4.yaml")
    monkeypatch.setattr(causal_gate, "run_causal_gate", fake_gate)
    root = _new_root(tmp_path)
    execution = final.BY_NAME["attention-gate"]
    if passed:
        final._measure(execution, root, "abc", 1)
    else:
        with pytest.raises(final.FinalRunError, match="FA4 causal gate failed.*layer 14 current"):
            final._measure(execution, root, "abc", 1)
    evidence = json.loads((root / "attention-gate" / "attention_gate_attempt_01.json").read_text())
    assert evidence["passed"] is passed and evidence["script_commit"] == "abc" and evidence["attempt"] == 1
    assert (root / "attention-gate" / "complete").is_file() is passed
    # The gate judges with the tolerances the other H100 gates use.
    assert seen["config"].direct_attention_rtol == BASE.direct_attention_rtol


def test_a_child_can_be_another_script_taking_the_child_arguments(tmp_path: Path) -> None:
    script = tmp_path / "other.py"
    script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "root = Path(sys.argv[sys.argv.index('--resume') + 1])\n"
        "(root / 'argv.json').write_text(json.dumps(sys.argv[1:]))\n"
        "print('child ran')\n",
        encoding="utf-8",
    )
    root = _new_root(tmp_path)
    execution = final.BY_NAME["bf16-eager"]
    assert final._run_child(execution, root, "abc", 3, script=script) == 0
    assert json.loads((root / "argv.json").read_text()) == [
        "--script-commit", "abc", "--child-execution", "bf16-eager", "--attempt", "3", "--resume", str(root),
    ]
    assert (root / "bf16-eager" / "child_attempt_03.log").read_text() == "child ran\n"


def test_main_refuses_unknown_executions_and_a_resume_without_a_run(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        final.main(["--script-commit", "abc", "--executions", "bogus", "--output", str(tmp_path / "x")])
    with pytest.raises(SystemExit):
        final.main(["--script-commit", "abc", "--resume", str(tmp_path)])


# -- the pod driver -----------------------------------------------------------


_FAKE_RUNNER = """
import json, os, sys
keys = ("DGKV_PERSISTENT_ROOT", "DGKV_TRICKY", "OTHER_VAR", "PYTHONPATH")
print(json.dumps({"argv": sys.argv[1:], "env": {k: os.environ.get(k) for k in keys}}))
"""


def test_the_driver_exports_the_container_environment_without_evaluating_it(tmp_path: Path) -> None:
    bin_dir = tmp_path / "scripts"
    bin_dir.mkdir()
    shutil.copy(ROOT / "scripts" / "final_run_on_pod.sh", bin_dir / "final_run_on_pod.sh")
    (bin_dir / "run_final_benchmarks.py").write_text(_FAKE_RUNNER, encoding="utf-8")
    volume = tmp_path / "volume"
    tricky = "a 'b' \"c\" $(touch pwned) `touch pwned2`"
    environ = [
        f"DGKV_PERSISTENT_ROOT={volume}",
        f"DGKV_TRICKY={tricky}",
        "OTHER_VAR=not exported",
        f"PATH={os.path.dirname(sys.executable)}:{os.environ['PATH']}",
    ]
    (tmp_path / "environ").write_bytes(b"\0".join(item.encode() for item in environ) + b"\0")
    completed = subprocess.run(
        [shutil.which("bash"), str(bin_dir / "final_run_on_pod.sh"), "--resume", "/x"],
        env={"HOME": str(tmp_path), "SCRIPT_COMMIT": "abc123", "DGKV_ENV_SOURCE": str(tmp_path / "environ")},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    status = (volume / "diagnostics" / "final-run.status").read_text().splitlines()
    assert status[0].startswith("started ") and "commit=abc123" in status[0]
    assert status[1].startswith("exit=0") and status[-1] == "done"
    (log,) = (volume / "logs").glob("final-run-*.log")
    payload = json.loads(log.read_text())
    assert payload["argv"] == ["--script-commit", "abc123", "--resume", "/x"]
    assert payload["env"] == {
        "DGKV_PERSISTENT_ROOT": str(volume),
        "DGKV_TRICKY": tricky,
        "OTHER_VAR": None,
        "PYTHONPATH": "/opt/dgkv/src",
    }
    assert not (tmp_path / "pwned").exists() and not (tmp_path / "pwned2").exists()


def _drive(tmp_path: Path, run: str | None) -> tuple[subprocess.CompletedProcess, Path]:
    bin_dir = tmp_path / "scripts"
    bin_dir.mkdir()
    shutil.copy(ROOT / "scripts" / "final_run_on_pod.sh", bin_dir / "final_run_on_pod.sh")
    for name in ("run_final_benchmarks.py", "diagnose_attention_causality.py", "profile_kernels.py"):
        (bin_dir / name).write_text(f"import sys\nprint({name!r}, sys.argv[1:])\n", encoding="utf-8")
    volume = tmp_path / "volume"
    (tmp_path / "environ").write_bytes(
        f"DGKV_PERSISTENT_ROOT={volume}\0PATH={os.path.dirname(sys.executable)}:{os.environ['PATH']}\0".encode()
    )
    env = {"HOME": str(tmp_path), "SCRIPT_COMMIT": "abc123", "DGKV_ENV_SOURCE": str(tmp_path / "environ")}
    if run is not None:
        env["DGKV_RUN"] = run
    completed = subprocess.run(
        [shutil.which("bash"), str(bin_dir / "final_run_on_pod.sh"), "--resume", "/x"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    return completed, volume


def test_the_driver_runs_the_attention_diagnostic_under_its_own_status(tmp_path: Path) -> None:
    completed, volume = _drive(tmp_path, "attention-causality")
    assert completed.returncode == 0, completed.stderr
    status = (volume / "diagnostics" / "attention-causality.status").read_text().splitlines()
    assert status[0].startswith("started ") and status[-1] == "done"
    assert not (volume / "diagnostics" / "final-run.status").exists()
    (log,) = (volume / "logs").glob("attention-causality-*.log")
    assert log.read_text().startswith("diagnose_attention_causality.py ['--script-commit', 'abc123', '--resume'")


def test_the_driver_runs_the_kernel_profile_under_its_own_status(tmp_path: Path) -> None:
    completed, volume = _drive(tmp_path, "kernel-profile")
    assert completed.returncode == 0, completed.stderr
    status = (volume / "diagnostics" / "kernel-profile.status").read_text().splitlines()
    assert status[0].startswith("started ") and status[-1] == "done"
    assert not (volume / "diagnostics" / "final-run.status").exists()
    (log,) = (volume / "logs").glob("kernel-profile-*.log")
    assert log.read_text().startswith("profile_kernels.py ['--script-commit', 'abc123', '--resume'")


def test_the_driver_refuses_an_unknown_run(tmp_path: Path) -> None:
    completed, volume = _drive(tmp_path, "../../bin/sh")
    assert completed.returncode == 2
    assert (volume / "diagnostics" / "final-run.status").read_text().splitlines() == [
        "error: unknown DGKV_RUN ../../bin/sh",
        "done",
    ]
    assert not list((volume / "logs").glob("*.log"))


def test_the_driver_without_a_commit_leaves_an_error_status(tmp_path: Path) -> None:
    volume = tmp_path / "volume"
    (tmp_path / "environ").write_bytes(f"DGKV_PERSISTENT_ROOT={volume}\0".encode())
    completed = subprocess.run(
        [shutil.which("bash"), str(ROOT / "scripts" / "final_run_on_pod.sh")],
        env={"HOME": str(tmp_path), "PATH": os.environ["PATH"], "DGKV_ENV_SOURCE": str(tmp_path / "environ")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 2
    assert (volume / "diagnostics" / "final-run.status").read_text().splitlines() == [
        "error: set SCRIPT_COMMIT to the commit of run_final_benchmarks.py",
        "done",
    ]
