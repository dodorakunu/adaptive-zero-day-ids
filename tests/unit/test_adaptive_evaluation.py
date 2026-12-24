
import numpy as np
import pytest

from src.evaluation.static_evaluator import (
    evaluate_static_predictions,
)


LABELS = [
    "BENIGN",
    "BENIGN",
    "BENIGN",
    "ATTACK",
    "BENIGN",
]

SCORES = [
    0.02,
    0.04,
    0.055,
    0.09,
    0.065,
]

ADAPTIVE_THRESHOLDS = [
    0.05,
    0.05,
    0.06,
    0.06,
    0.07,
]


def test_fixed_threshold_evaluation():

    metrics = evaluate_static_predictions(
        LABELS,
        SCORES,
        0.05,
    )

    assert metrics["confusion_matrix"] == {
        "tn": 2,
        "fp": 2,
        "fn": 0,
        "tp": 1,
    }

    assert metrics["threshold"] == 0.05

    assert metrics["false_positive_rate"] == 0.5


def test_adaptive_threshold_evaluation():

    metrics = evaluate_static_predictions(
        LABELS,
        SCORES,
        ADAPTIVE_THRESHOLDS,
    )

    assert metrics["confusion_matrix"] == {
        "tn": 4,
        "fp": 0,
        "fn": 0,
        "tp": 1,
    }

    assert metrics["false_positive_rate"] == 0.0
    assert metrics["recall"] == 1.0
    assert metrics["accuracy"] == 1.0


def test_threshold_summary():

    metrics = evaluate_static_predictions(
        LABELS,
        SCORES,
        ADAPTIVE_THRESHOLDS,
    )

    summary = metrics["threshold_summary"]

    assert summary["first"] == 0.05
    assert summary["last"] == 0.07
    assert summary["minimum"] == 0.05
    assert summary["maximum"] == 0.07
    assert summary["mean"] == pytest.approx(0.058)


def test_constant_threshold_array_matches_scalar():

    fixed = evaluate_static_predictions(
        LABELS,
        SCORES,
        0.05,
    )

    adaptive = evaluate_static_predictions(
        LABELS,
        SCORES,
        [0.05] * len(SCORES),
    )

    assert (
        fixed["confusion_matrix"]
        == adaptive["confusion_matrix"]
    )

    assert fixed["f1_score"] == adaptive["f1_score"]


def test_threshold_independent_metrics_unchanged():

    fixed = evaluate_static_predictions(
        LABELS,
        SCORES,
        0.05,
    )

    adaptive = evaluate_static_predictions(
        LABELS,
        SCORES,
        ADAPTIVE_THRESHOLDS,
    )

    for metric in (
        "roc_auc",
        "pr_auc",
        "average_precision",
    ):
        assert fixed[metric] == adaptive[metric]


def test_strict_threshold_boundary():

    metrics = evaluate_static_predictions(
        ["BENIGN", "ATTACK"],
        [0.05, 0.06],
        [0.05, 0.06],
    )

    assert metrics["confusion_matrix"]["tn"] == 1
    assert metrics["confusion_matrix"]["fn"] == 1


def test_benign_only_evaluation():

    metrics = evaluate_static_predictions(
        ["BENIGN", "BENIGN"],
        [0.01, 0.08],
        [0.05, 0.05],
    )

    assert metrics["false_positive_rate"] == 0.5
    assert metrics["recall"] is None
    assert metrics["roc_auc"] is None


def test_attack_only_evaluation():

    metrics = evaluate_static_predictions(
        ["ATTACK", "ATTACK"],
        [0.01, 0.08],
        [0.05, 0.05],
    )

    assert metrics["false_positive_rate"] is None
    assert metrics["recall"] == 0.5
    assert metrics["roc_auc"] is None


@pytest.mark.parametrize(
    "threshold",
    [
        [],
        [0.05],
        [0.05] * 6,
        [[0.05] * 5],
        [np.nan] * 5,
        [np.inf] * 5,
        [-0.05] * 5,
    ],
)
def test_invalid_adaptive_thresholds(threshold):

    with pytest.raises(ValueError):

        evaluate_static_predictions(
            LABELS,
            SCORES,
            threshold,
        )
