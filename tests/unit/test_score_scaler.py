
"""Unit tests for ADWIN anomaly score normalization."""

import pytest

from src.drift.score_scaler import normalize_score


def test_zero_score():
    assert normalize_score(0.0, 0.02) == 0.0


def test_score_below_upper_bound():
    assert normalize_score(0.01, 0.02) == pytest.approx(0.5)


def test_score_at_upper_bound():
    assert normalize_score(0.02, 0.02) == 1.0


def test_score_above_upper_bound():
    assert normalize_score(0.10, 0.02) == 1.0


def test_e1_normalization():
    upper_bound = 0.002731505923438827

    assert normalize_score(
        0.001, upper_bound
    ) == pytest.approx(0.36609841897800127)


@pytest.mark.parametrize(
    "score",
    [
        -0.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        None,
        "invalid",
        True,
    ],
)
def test_rejects_invalid_scores(score):
    with pytest.raises(ValueError):
        normalize_score(score, 0.02)


@pytest.mark.parametrize(
    "upper_bound",
    [
        0.0,
        -0.02,
        float("nan"),
        float("inf"),
        float("-inf"),
        None,
        "invalid",
        True,
    ],
)
def test_rejects_invalid_upper_bounds(upper_bound):
    with pytest.raises(ValueError):
        normalize_score(0.01, upper_bound)
