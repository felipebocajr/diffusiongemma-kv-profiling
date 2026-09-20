"""The paired statistics that accompany the quality comparison in summary.json."""

from __future__ import annotations

import math

import pytest

from dgkv.int4_runtime.experiment_worker import (
    ExperimentWorkerError,
    _paired_binary_statistics,
)


def test_mcnemar_is_exact_and_counts_only_discordant_pairs() -> None:
    baseline = [True] * 10 + [True] * 40 + [False] * 50
    candidate = [False] * 10 + [True] * 40 + [False] * 50

    stats = _paired_binary_statistics(baseline, candidate, seed=42, resamples=200)

    assert stats["baseline_only_correct"] == 10
    assert stats["candidate_only_correct"] == 0
    # Two-sided exact binomial on 10 discordant pairs, all in one direction.
    assert stats["mcnemar_exact_two_sided_p_value"] == pytest.approx(2 / 2**10)
    assert stats["accuracy_difference"] == pytest.approx(-0.1)


def test_no_discordant_pairs_cannot_be_significant() -> None:
    outcomes = [True, False, True, True]

    stats = _paired_binary_statistics(outcomes, list(outcomes), seed=1, resamples=100)

    assert stats["mcnemar_exact_two_sided_p_value"] == 1.0
    assert stats["accuracy_difference"] == 0.0
    assert stats["bootstrap_ci95_accuracy_difference"] == [0.0, 0.0]


def test_the_test_is_symmetric_in_the_two_modes() -> None:
    baseline = [True, True, False, False, True, False]
    candidate = [False, True, True, False, True, True]

    forward = _paired_binary_statistics(baseline, candidate, seed=7, resamples=200)
    reverse = _paired_binary_statistics(candidate, baseline, seed=7, resamples=200)

    assert forward["mcnemar_exact_two_sided_p_value"] == reverse["mcnemar_exact_two_sided_p_value"]
    assert forward["accuracy_difference"] == -reverse["accuracy_difference"]
    assert forward["baseline_only_correct"] == reverse["candidate_only_correct"]


def test_bootstrap_interval_is_seeded_and_brackets_the_estimate() -> None:
    baseline = [True] * 60 + [False] * 40
    candidate = [True] * 45 + [False] * 55

    first = _paired_binary_statistics(baseline, candidate, seed=42, resamples=2000)
    again = _paired_binary_statistics(baseline, candidate, seed=42, resamples=2000)
    other = _paired_binary_statistics(baseline, candidate, seed=43, resamples=2000)

    low, high = first["bootstrap_ci95_accuracy_difference"]
    assert first == again, "a fixed seed must reproduce the interval exactly"
    assert other["bootstrap_ci95_accuracy_difference"] != [low, high]
    assert low <= first["accuracy_difference"] <= high
    assert high < 0, "a 15-point drop must not have an interval touching zero"


def test_unequal_or_empty_outcome_lists_are_rejected() -> None:
    with pytest.raises(ExperimentWorkerError, match="equal, non-empty"):
        _paired_binary_statistics([True], [True, False], seed=1)
    with pytest.raises(ExperimentWorkerError, match="equal, non-empty"):
        _paired_binary_statistics([], [], seed=1)


def test_exact_p_value_matches_the_binomial_tail_for_a_split_difference() -> None:
    baseline = [True] * 7 + [False] * 3 + [True] * 5
    candidate = [False] * 7 + [True] * 3 + [True] * 5

    stats = _paired_binary_statistics(baseline, candidate, seed=3, resamples=100)

    discordant = 10
    smaller = 3
    expected = 2 * sum(math.comb(discordant, k) for k in range(smaller + 1)) / 2**discordant
    assert stats["mcnemar_exact_two_sided_p_value"] == pytest.approx(expected)
