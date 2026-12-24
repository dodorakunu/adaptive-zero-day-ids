"""Unit tests for static IDS performance evaluation."""

import pytest

from src.evaluation.static_evaluator import (
    evaluate_static_predictions,
)


def test_confusion_matrix_and_metrics():
    result = evaluate_static_predictions(
        labels=["BENIGN", "BENIGN", "FTP", "SSH"],
        scores=[0.01, 0.04, 0.03, 0.005],
        threshold=0.02,
    )

    assert result["confusion_matrix"] == {
        "tn": 1, "fp": 1, "fn": 1, "tp": 1
    }

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "false_negative_rate",
    ]:
        assert result[metric] == pytest.approx(0.5)

    assert result["roc_auc"] == pytest.approx(0.25)
    assert result["pr_auc"] == pytest.approx(1 / 3)
    assert result["average_precision"] == pytest.approx(0.5)


def test_perfect_detection():
    result = evaluate_static_predictions(
        ["BENIGN", "BENIGN", "FTP", "SSH"],
        [0.001, 0.002, 0.1, 0.2],
        0.02,
    )

    for metric in [
        "accuracy", "precision", "recall",
        "f1_score", "roc_auc", "pr_auc",
        "average_precision",
    ]:
        assert result[metric] == pytest.approx(1.0)

    assert result["false_positive_rate"] == 0
    assert result["false_negative_rate"] == 0


def test_all_attacks_missed():
    result = evaluate_static_predictions(
        ["BENIGN", "FTP", "SSH"],
        [0.001, 0.002, 0.003],
        0.02,
    )

    assert result["recall"] == 0
    assert result["f1_score"] == 0
    assert result["false_negative_rate"] == 1
    assert result["confusion_matrix"]["fn"] == 2


def test_normal_only_dataset():
    result = evaluate_static_predictions(
        ["BENIGN", "BENIGN"],
        [0.001, 0.03],
        0.02,
    )

    assert result["attack_records"] == 0
    assert result["false_positive_rate"] == 0.5

    for metric in [
        "recall", "f1_score", "roc_auc",
        "pr_auc", "average_precision",
        "false_negative_rate",
    ]:
        assert result[metric] is None


def test_attack_only_dataset():
    result = evaluate_static_predictions(
        ["FTP", "SSH"],
        [0.03, 0.01],
        0.02,
    )

    assert result["normal_records"] == 0
    assert result["false_positive_rate"] is None
    assert result["roc_auc"] is None
    assert result["recall"] == 0.5


def test_threshold_boundary():
    result = evaluate_static_predictions(
        ["BENIGN", "FTP"],
        [0.02, 0.021],
        0.02,
    )

    assert result["confusion_matrix"] == {
        "tn": 1, "fp": 0, "fn": 0, "tp": 1
    }


def test_attack_type_detection_rates():
    result = evaluate_static_predictions(
        ["BENIGN", "FTP", "FTP", "SSH"],
        [0.001, 0.03, 0.01, 0.04],
        0.02,
    )

    attacks = result["attack_type_results"]

    assert attacks["FTP"]["total"] == 2
    assert attacks["FTP"]["detected"] == 1
    assert attacks["FTP"]["missed"] == 1
    assert attacks["FTP"]["detection_rate"] == 0.5

    assert attacks["SSH"]["detection_rate"] == 1.0


def test_label_normalization():
    result = evaluate_static_predictions(
        [" benign ", "ftp"],
        [0.001, 0.1],
        0.02,
    )

    assert result["normal_records"] == 1
    assert result["attack_records"] == 1
    assert result["accuracy"] == 1.0


@pytest.mark.parametrize(
    "labels,scores,threshold",
    [
        ([], [], 0.02),
        (["BENIGN"], [0.01, 0.02], 0.02),
        (["BENIGN"], [float("nan")], 0.02),
        (["BENIGN"], [float("inf")], 0.02),
        (["BENIGN"], [-0.01], 0.02),
        (["BENIGN"], [0.01], -0.02),
        (["BENIGN"], [0.01], float("nan")),
        (["BENIGN"], [0.01], float("inf")),
        (["UNKNOWN"], [0.01], 0.02),
        ([""], [0.01], 0.02),
        (["BENIGN"], [[0.01]], 0.02),
    ],
)
def test_rejects_invalid_inputs(labels, scores, threshold):
    with pytest.raises(ValueError):
        evaluate_static_predictions(
            labels, scores, threshold
        )