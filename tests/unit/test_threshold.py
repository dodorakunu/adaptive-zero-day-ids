import numpy as np
import pytest

from src.threshold.calibrator import (
    DEFAULT_EPSILON,
    RECOMMENDED_MIN_CALIBRATION_SAMPLES,
    calibrate_initial_threshold,
)
from src.threshold.decider import ThresholdDecider


def test_calibrates_quantile_threshold_and_reports_small_sample_warning():
    scores = np.linspace(0.0, 1.0, 1001, dtype=np.float64)
    artifact = calibrate_initial_threshold(scores, model_id="model-001", quantile=0.999)

    assert artifact["threshold"] == pytest.approx(0.999)
    assert artifact["initial_threshold"] == artifact["threshold"]
    assert artifact["allowed_range"] == pytest.approx([0.5 * 0.999, 2.0 * 0.999])
    assert artifact["calibration_summary"]["sample_count"] == 1001
    assert artifact["calibration_summary"]["reliability_warning"] is not None

    large_scores = np.linspace(0.0, 1.0, RECOMMENDED_MIN_CALIBRATION_SAMPLES, dtype=np.float64)
    large_artifact = calibrate_initial_threshold(large_scores, model_id="model-001", quantile=0.999)
    assert large_artifact["calibration_summary"]["reliability_warning"] is None


def test_enforces_minimum_epsilon_floor_for_zero_scores():
    zero_scores = np.zeros(200, dtype=np.float64)
    artifact = calibrate_initial_threshold(zero_scores, model_id="model-001", quantile=0.999)
    assert artifact["threshold"] == DEFAULT_EPSILON


def test_decider_applies_strict_greater_than_boundary_and_rejects_non_finite():
    artifact = calibrate_initial_threshold(
        np.array([0.1, 0.2, 0.5], dtype=np.float64),
        model_id="model-001",
        quantile=0.5,
    )
    decider = ThresholdDecider(artifact)
    tau = decider.threshold
    assert tau == pytest.approx(0.2)

    below = decider.decide(tau - 0.01, run_id="run-1", record_id="r:1", bundle_id="b-1", latency_ns=100)
    equal = decider.decide(tau, run_id="run-1", record_id="r:2", bundle_id="b-1", latency_ns=120)
    above = decider.decide(tau + 1e-6, run_id="run-1", record_id="r:3", bundle_id="b-1", latency_ns=150)

    assert below.decision == "normal"
    assert equal.decision == "normal"
    assert above.decision == "anomaly"
    assert above.decision_at.tzinfo is not None

    for bad_score in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="non-finite"):
            decider.decide(bad_score, run_id="run-1", record_id="r:4", bundle_id="b-1", latency_ns=100)
