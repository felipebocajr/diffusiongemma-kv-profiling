"""The reader-parity gate must pass two correct readers and fail real defects.

The validation mode runs both readers on every forward: FlashAttention over a
materialized dense prefix, and the packed tiled Triton kernel. Both accumulate
in fp32 and emit bfloat16, but in different orders, so a handful of elements
out of millions land just past a 2% tolerance. The first smoke run of
2026-09-20 measured 36 such elements, a worst case of 1.38x the tolerance, and
`rope_max_relative_error` of exactly 0.

Demanding zero outliers therefore fails a *correct* reader. The gate instead
bounds how far one element may drift and how many may drift at all, and keeps
the sharp checks that no statistical bound can replace — `lse_max_abs_error`
compares the softmax normalizer, which moves by roughly a key's own weight if
the readers ever attend different key sets.

These tests fix the shapes that must pass and the four defect classes that
must still fail.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dgkv.int4_runtime.config import load_h100_int4_config
from dgkv.int4_runtime.experiment_worker import (
    READER_PARITY_MAX_TOLERANCE_RATIO,
    READER_PARITY_MAX_VIOLATION_RATE,
    ExperimentWorkerError,
    _reader_parity_summary,
)

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "h100_fp8_int4.yaml"
LAYERS = 30
FORWARDS = 4
# 256 query tokens x 8 query heads x 256 channels, the sliding-layer shape.
ELEMENTS_PER_FORWARD = 256 * 8 * 256


@pytest.fixture
def config() -> Any:
    return load_h100_int4_config(CONFIG)


def _write(
    path: Path,
    *,
    violations_total: int = 0,
    max_tolerance_ratio: float = 1.0,
    lse_max_abs_error: float = 1e-5,
    nonfinite: int = 0,
    lse_finiteness_mismatches: int = 0,
    rope_max_abs_error: float = 0.0,
    layers: int = LAYERS,
    readers: tuple[str, ...] = ("", "legacy_"),
    clean_readers: tuple[str, ...] = (),
) -> Path:
    """Write evidence shaped like a real validation run.

    ``readers`` get the requested disagreement; ``clean_readers`` agree
    closely with the reference.
    """
    rows: list[dict[str, Any]] = []
    remaining = violations_total
    for layer in range(layers):
        for forward in range(FORWARDS):
            share = 0
            if remaining > 0:
                share = min(remaining, max(1, violations_total // (layers * FORWARDS)))
                remaining -= share
            rows.append(
                {
                    "layer": layer,
                    "forward": forward,
                    "causal": forward == 0,
                    "query_tokens": 256,
                    "prefix_tokens": 512,
                    "scheduler_prefix_upper_bound": 768,
                    "rope_max_abs_error": rope_max_abs_error,
                    "rope_reference_max_abs": 1.0,
                }
            )
            comparison = {
                "output_elements": ELEMENTS_PER_FORWARD,
                "output_max_abs_error": 0.0625,
                "output_max_tolerance_ratio": max_tolerance_ratio if share else 0.5,
                "output_violations": share,
                "output_nonfinite": nonfinite if (layer == 0 and forward == 0) else 0,
                "lse_max_abs_error": lse_max_abs_error,
                "lse_finiteness_mismatches": (
                    lse_finiteness_mismatches if (layer == 0 and forward == 0) else 0
                ),
            }
            # Both packed-prefix readers are compared with the reference: the
            # timed path unprefixed, the legacy tiled reader under legacy_.
            for prefix in readers:
                rows[-1].update({prefix + name: value for name, value in comparison.items()})
            for prefix in clean_readers:
                rows[-1].update(
                    {
                        prefix + "output_elements": ELEMENTS_PER_FORWARD,
                        prefix + "output_max_abs_error": 0.0078125,
                        prefix + "output_max_tolerance_ratio": 0.4,
                        prefix + "output_violations": 0,
                        prefix + "output_nonfinite": 0,
                        prefix + "lse_max_abs_error": 1e-6,
                        prefix + "lse_finiteness_mismatches": 0,
                    }
                )
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_the_measured_smoke_run_shape_passes(tmp_path: Path, config: Any) -> None:
    """36 elements at 1.38x tolerance out of millions is two correct readers."""
    evidence = _write(
        tmp_path / "parity.jsonl", violations_total=36, max_tolerance_ratio=1.3816
    )

    summary = _reader_parity_summary(evidence, config)

    assert summary["passed"], summary["failures"]
    assert summary["output_violations"] == 36
    assert summary["output_violation_rate"] < READER_PARITY_MAX_VIOLATION_RATE
    assert summary["rope_max_relative_error"] == 0.0
    assert summary["layers_compared"] == list(range(LAYERS))


def test_an_order_one_error_on_a_single_element_still_fails(
    tmp_path: Path, config: Any
) -> None:
    """A wrong index, mask, or window shifts an element far past tolerance."""
    evidence = _write(
        tmp_path / "parity.jsonl",
        violations_total=1,
        max_tolerance_ratio=READER_PARITY_MAX_TOLERANCE_RATIO + 1.0,
    )

    summary = _reader_parity_summary(evidence, config)

    assert not summary["passed"]
    assert any("of the allowed tolerance" in failure for failure in summary["failures"])


def test_a_systematic_small_drift_still_fails_on_rate(tmp_path: Path, config: Any) -> None:
    """Many slightly-wrong elements is a defect even when each one is small."""
    total = LAYERS * FORWARDS * ELEMENTS_PER_FORWARD
    evidence = _write(
        tmp_path / "parity.jsonl",
        violations_total=int(total * 10 * READER_PARITY_MAX_VIOLATION_RATE),
        max_tolerance_ratio=1.5,
    )

    summary = _reader_parity_summary(evidence, config)

    assert not summary["passed"]
    assert any("rate" in failure for failure in summary["failures"])


def test_a_disagreement_about_which_keys_were_attended_still_fails(
    tmp_path: Path, config: Any
) -> None:
    """The sharp check no statistical bound replaces.

    Dropping or adding one key moves the softmax normalizer by roughly that
    key's own weight. The smoke run measured 9.5e-06 against a 0.05 tolerance,
    which is why the window and mask are known to agree.
    """
    evidence = _write(
        tmp_path / "parity.jsonl", lse_max_abs_error=config.lse_max_abs_error * 2
    )

    summary = _reader_parity_summary(evidence, config)

    assert not summary["passed"]
    assert any("LSE" in failure for failure in summary["failures"])


def test_non_finite_output_and_finiteness_mismatches_still_fail(
    tmp_path: Path, config: Any
) -> None:
    nonfinite = _reader_parity_summary(
        _write(tmp_path / "nonfinite.jsonl", nonfinite=1), config
    )
    mismatched = _reader_parity_summary(
        _write(tmp_path / "mismatch.jsonl", lse_finiteness_mismatches=1), config
    )

    assert not nonfinite["passed"]
    assert any("non-finite" in failure for failure in nonfinite["failures"])
    assert not mismatched["passed"]


def test_a_double_rotated_key_still_fails(tmp_path: Path, config: Any) -> None:
    """Defect 1 of 2026-09-19: every mechanism counter stayed clean."""
    evidence = _write(tmp_path / "parity.jsonl", rope_max_abs_error=0.5)

    summary = _reader_parity_summary(evidence, config)

    assert not summary["passed"]
    assert any("RoPE" in failure for failure in summary["failures"])


def test_a_layer_that_never_compared_a_prefix_still_fails(
    tmp_path: Path, config: Any
) -> None:
    evidence = _write(tmp_path / "parity.jsonl", layers=LAYERS - 1)

    summary = _reader_parity_summary(evidence, config)

    assert not summary["passed"]
    assert any("compared" in failure for failure in summary["failures"])


def test_evidence_without_element_counts_is_refused(tmp_path: Path, config: Any) -> None:
    """An older backend emitted no element count, so no rate can be computed."""
    evidence = _write(tmp_path / "parity.jsonl")
    rows = [json.loads(line) for line in evidence.read_text().splitlines()]
    for row in rows:
        row.pop("output_elements")
    evidence.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    summary = _reader_parity_summary(evidence, config)

    assert not summary["passed"]
    assert any("compared elements" in failure for failure in summary["failures"])


def test_empty_evidence_is_refused(tmp_path: Path, config: Any) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")

    with pytest.raises(ExperimentWorkerError):
        _reader_parity_summary(empty, config)


@pytest.mark.parametrize(
    ("defective", "clean", "reader"),
    [("", "legacy_", "timed prefix read"), ("legacy_", "", "legacy tiled reader")],
)
def test_either_reader_alone_fails_the_gate(
    tmp_path: Path, config: Any, defective: str, clean: str, reader: str
) -> None:
    """The timed path is the gated one; the tiled reader is a second witness."""
    evidence = _write(
        tmp_path / "parity.jsonl",
        violations_total=1,
        max_tolerance_ratio=READER_PARITY_MAX_TOLERANCE_RATIO + 1.0,
        readers=(defective,),
        clean_readers=(clean,),
    )

    summary = _reader_parity_summary(evidence, config)

    assert not summary["passed"]
    assert [failure for failure in summary["failures"] if "of the allowed tolerance" in failure] == [
        f"{reader} differs from the materialized reference by "
        f"{READER_PARITY_MAX_TOLERANCE_RATIO + 1.0:.4g} of the allowed tolerance"
    ]


def test_evidence_without_the_legacy_comparison_is_refused(tmp_path: Path, config: Any) -> None:
    evidence = _write(tmp_path / "parity.jsonl", readers=("",))

    summary = _reader_parity_summary(evidence, config)

    assert not summary["passed"]
    assert any("legacy tiled reader" in failure for failure in summary["failures"])
    assert summary["legacy_reader"]["output_elements"] == 0
