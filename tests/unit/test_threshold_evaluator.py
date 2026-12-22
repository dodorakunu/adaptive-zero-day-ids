
import numpy as np
import pytest

from src.config_loader import load_config

from src.threshold.calibrator import (
    calibrate_initial_threshold,
)

from src.threshold.decider import ThresholdDecider

from src.evaluation.threshold_evaluator import (
    evaluate_adaptive_threshold,
)


class FakeDriftDetector:

    def __init__(self, positions):

        self.positions = set(positions)

    def update(self, score, *, seq):

        if seq in self.positions:
            return {"seq_end": seq}

        return None


def create_decider():

    artifact = calibrate_initial_threshold(
        np.linspace(0.01, 0.99, 10001),
        model_id="model-001",
    )

    return ThresholdDecider(artifact)


def create_config(enabled=True):

    config = load_config()

    config["threshold_adaptation"] = enabled
    config["threshold_window_size"] = 4
    config["threshold_min_samples"] = 4

    return config


def run_evaluation(
    scores,
    labels=None,
    positions=(),
    enabled=True,
    decider=None,
):

    if labels is None:
        labels = ["BENIGN"] * len(scores)

    if decider is None:
        decider = create_decider()

    return evaluate_adaptive_threshold(
        labels,
        scores,
        decider=decider,
        bundle_id="bundle-001",
        config=create_config(enabled),
        drift_detector=FakeDriftDetector(positions),
    )


def test_no_drift_matches_fixed_threshold():

    result = run_evaluation(
        [0.2, 0.4, 0.6, 1.5],
        labels=[
            "BENIGN",
            "BENIGN",
            "BENIGN",
            "ATTACK",
        ],
    )

    assert (
        result["fixed_metrics"]["confusion_matrix"]
        == result["adaptive_metrics"]["confusion_matrix"]
    )

    assert result["comparison"]["changed_predictions"] == 0

    assert (
        result["adaptation_metrics"]["total_threshold_updates"]
        == 0
    )


def test_successful_adaptive_update():

    result = run_evaluation(
        [0.5, 0.6, 0.6, 0.6, 0.6, 0.7],
        positions=[0],
    )

    metrics = result["adaptation_metrics"]

    assert metrics["total_drift_events"] == 1
    assert metrics["total_threshold_updates"] == 1

    assert (
        metrics["final_threshold"]
        > metrics["initial_threshold"]
    )


def test_threshold_history_is_causal():

    result = run_evaluation(
        [0.5, 0.6, 0.6, 0.6, 0.6, 0.7],
        positions=[0],
    )

    thresholds = result["adaptive_thresholds"]
    initial = result["fixed_threshold"]

    assert np.all(thresholds[:5] == initial)
    assert thresholds[5] > initial

    assert result["update_flags"][4]
    assert not result["update_flags"][5]


def test_prediction_alignment():

    scores = [0.5, 0.6, 0.6, 0.6, 0.6, 1.5]

    result = run_evaluation(
        scores,
        positions=[0],
    )

    expected = (
        np.asarray(scores)
        > result["adaptive_thresholds"]
    ).astype(int)

    np.testing.assert_array_equal(
        result["adaptive_predictions"],
        expected,
    )


def test_attack_heavy_update_is_rejected():

    result = run_evaluation(
        [0.5, 0.2, 0.3, 5.0, 10.0],
        positions=[0],
    )

    metrics = result["adaptation_metrics"]

    assert metrics["total_threshold_updates"] == 0
    assert metrics["total_skipped_updates"] == 1

    assert metrics["skipped_update_reasons"] == {
        "high_anomaly_ratio": 1,
    }


def test_disabled_adaptation():

    result = run_evaluation(
        [0.5, 0.6, 0.6, 0.6, 0.6, 0.7],
        positions=[0],
        enabled=False,
    )

    metrics = result["adaptation_metrics"]

    assert metrics["total_drift_events"] == 1
    assert metrics["total_threshold_updates"] == 0
    assert metrics["total_update_attempts"] == 0

    assert np.all(
        result["adaptive_thresholds"]
        == result["fixed_threshold"]
    )


def test_original_decider_is_unchanged():

    decider = create_decider()
    original = decider.to_dict()

    run_evaluation(
        [0.5, 0.6, 0.6, 0.6, 0.6, 0.7],
        positions=[0],
        decider=decider,
    )

    assert decider.to_dict() == original


def test_labels_do_not_affect_adaptation():

    scores = [0.5, 0.6, 0.6, 0.6, 0.6, 0.7]

    benign = run_evaluation(
        scores,
        labels=["BENIGN"] * len(scores),
        positions=[0],
    )

    attacks = run_evaluation(
        scores,
        labels=["ATTACK"] * len(scores),
        positions=[0],
    )

    np.testing.assert_array_equal(
        benign["adaptive_thresholds"],
        attacks["adaptive_thresholds"],
    )


def test_pending_adaptation_at_end():

    result = run_evaluation(
        [0.5, 0.6, 0.6],
        positions=[0],
    )

    metrics = result["adaptation_metrics"]

    assert metrics["adaptation_pending_at_end"]
    assert metrics["pending_samples_at_end"] == 2


def test_zero_fixed_false_positives():

    result = run_evaluation([0.1, 0.2, 0.3])

    assert (
        result["comparison"][
            "false_positive_reduction_percent"
        ]
        is None
    )


def test_threshold_version_history():

    result = run_evaluation(
        [0.5, 0.6, 0.6, 0.6, 0.6, 0.7],
        positions=[0],
    )

    ids = result["threshold_ids"]

    assert len(set(ids[:5])) == 1
    assert ids[5] != ids[0]


def test_event_alignment():

    result = run_evaluation(
        [0.5, 0.6, 0.6, 0.6, 0.6, 0.7],
        positions=[0],
    )

    assert np.flatnonzero(
        result["drift_flags"]
    ).tolist() == [0]

    assert np.flatnonzero(
        result["update_flags"]
    ).tolist() == [4]

    assert result["update_events"][0]["drift_seq"] == 0


@pytest.mark.parametrize(
    "scores",
    [
        [],
        [-0.1],
        [np.nan],
        [np.inf],
        [[0.1, 0.2]],
    ],
)
def test_invalid_scores(scores):

    with pytest.raises(ValueError):
        run_evaluation(scores)


def test_label_length_mismatch():

    with pytest.raises(ValueError):
        run_evaluation(
            [0.1, 0.2],
            labels=["BENIGN"],
        )


def test_real_adwin_integration():

    decider = create_decider()

    config = create_config()

    config["drift_min_records"] = 32
    config["drift_delta"] = 0.01

    upper = decider.adwin_scale_upper_bound

    scores = np.concatenate([
        np.full(4096, upper * 0.05),
        np.full(4096, upper * 0.80),
    ])

    result = evaluate_adaptive_threshold(
        ["BENIGN"] * len(scores),
        scores,
        decider=decider,
        bundle_id="bundle-real-adwin",
        config=config,
    )

    assert (
        result["adaptation_metrics"]["total_drift_events"]
        >= 1
    )

    assert len(
        result["adaptive_thresholds"]
    ) == len(scores)

    for event in result["drift_events"]:

        assert result["drift_flags"][event.seq_end]
