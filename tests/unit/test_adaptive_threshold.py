
import numpy as np
import pytest

from src.threshold.calibrator import (
    calibrate_initial_threshold,
)
from src.threshold.decider import ThresholdDecider
from src.threshold.adaptive_threshold import (
    AdaptiveThresholdManager,
)


@pytest.fixture
def decider():

    scores = np.linspace(
        0.01, 0.99, 10001
    )

    artifact = calibrate_initial_threshold(
        scores,
        model_id="model-001",
    )

    return ThresholdDecider(artifact)


@pytest.fixture
def manager():

    return AdaptiveThresholdManager(
        min_samples=4,
    )


def test_upward_threshold_update(manager, decider):

    result = manager.propose_update(
        decider,
        [0.50, 0.55, 0.65, 0.70],
        drift_detected=True,
        valid_from_seq=4,
    )

    assert result["status"] == "proposed"
    assert result["new_threshold"] > decider.threshold
    assert result["scale_factor"] == pytest.approx(1.2)

    expected = decider.threshold * 1.04

    assert result["new_threshold"] == pytest.approx(
        expected
    )


def test_downward_threshold_update(manager, decider):

    result = manager.propose_update(
        decider,
        [0.10, 0.20, 0.30, 0.40],
        drift_detected=True,
        valid_from_seq=4,
    )

    assert result["status"] == "proposed"
    assert result["new_threshold"] < decider.threshold


def test_no_drift(manager, decider):

    result = manager.propose_update(
        decider,
        [0.50, 0.55, 0.65, 0.70],
        drift_detected=False,
        valid_from_seq=4,
    )

    assert result["status"] == "skipped"
    assert result["reason"] == "no_drift"
    assert result["artifact"] is None


def test_insufficient_samples(manager, decider):

    result = manager.propose_update(
        decider,
        [0.10, 0.20],
        drift_detected=True,
        valid_from_seq=2,
    )

    assert result["reason"] == "insufficient_samples"


def test_disabled_adaptation(decider):

    manager = AdaptiveThresholdManager(
        enabled=False,
        min_samples=4,
    )

    result = manager.propose_update(
        decider,
        [0.20, 0.30, 0.40, 0.50],
        drift_detected=True,
        valid_from_seq=4,
    )

    assert result["reason"] == "adaptation_disabled"


def test_high_anomaly_ratio(manager, decider):

    result = manager.propose_update(
        decider,
        [0.20, 0.30, 5.0, 10.0],
        drift_detected=True,
        valid_from_seq=4,
    )

    assert result["reason"] == "high_anomaly_ratio"
    assert result["artifact"] is None


def test_low_confidence_ratio(manager, decider):

    uncertain = (
        decider.confidence_threshold_q95
        + decider.threshold
    ) / 2

    result = manager.propose_update(
        decider,
        [0.20, uncertain, uncertain, uncertain],
        drift_detected=True,
        valid_from_seq=4,
    )

    assert result["reason"] == "low_confidence_ratio"


def test_unchanged_threshold(manager, decider):

    result = manager.propose_update(
        decider,
        [0.50, 0.50, 0.50, 0.50],
        drift_detected=True,
        valid_from_seq=4,
    )

    assert result["reason"] == "threshold_unchanged"


def test_lower_bound(decider):

    manager = AdaptiveThresholdManager(
        smoothing_alpha=0.9,
        min_samples=4,
    )

    result = manager.propose_update(
        decider,
        [0.01, 0.01, 0.01, 0.01],
        drift_detected=True,
        valid_from_seq=4,
    )

    assert result["new_threshold"] == pytest.approx(
        0.5 * decider.initial_threshold
    )


def test_artifact_versioning(manager, decider):

    original = decider.to_dict()

    result = manager.propose_update(
        decider,
        [0.50, 0.55, 0.65, 0.70],
        drift_detected=True,
        valid_from_seq=4,
    )

    artifact = result["artifact"]
    new_decider = ThresholdDecider(artifact)

    assert (
        new_decider.threshold_id
        != decider.threshold_id
    )

    assert new_decider.model_id == decider.model_id
    assert new_decider.valid_from_seq == 4

    assert (
        new_decider.initial_threshold
        == decider.initial_threshold
    )

    assert (
        new_decider.adwin_scale_upper_bound
        == decider.adwin_scale_upper_bound
    )

    assert decider.to_dict() == original


@pytest.mark.parametrize(
    "scores",
    [
        [-1.0, 0.20],
        [float("nan")],
        [float("inf")],
        [[0.20, 0.30]],
    ],
)
def test_invalid_scores(manager, decider, scores):

    with pytest.raises(ValueError):

        manager.propose_update(
            decider,
            scores,
            drift_detected=True,
            valid_from_seq=4,
        )


def test_unstable_median(manager, decider):

    result = manager.propose_update(
        decider,
        [0.0, 0.0, 0.0, 0.0],
        drift_detected=True,
        valid_from_seq=4,
    )

    assert result["reason"] == "unstable_median"


def test_invalid_sequence(manager, decider):

    with pytest.raises(ValueError):

        manager.propose_update(
            decider,
            [0.20, 0.30, 0.40, 0.50],
            drift_detected=True,
            valid_from_seq=0,
        )
