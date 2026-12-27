import numpy as np
import pytest
from importlib import import_module

_runner = import_module("experiments.fpr_reduction.03_latent_distance.evaluate_latent_distance")
empirical_percentile = _runner.empirical_percentile
target_threshold = _runner.target_threshold


def test_empirical_percentile_is_finite_monotone_and_calibration_anchored():
    cal = np.array([0.1, 0.2, 0.3, 0.4])
    values = np.array([0.0, 0.2, 0.5])
    mapped = empirical_percentile(cal, values)
    assert np.all(np.isfinite(mapped))
    assert np.all(np.diff(mapped) >= 0)
    assert np.allclose(empirical_percentile(cal, cal), [0.25, 0.5, 0.75, 1.0])


def test_calibration_threshold_uses_only_supplied_normal_score_distribution():
    normal_scores = np.arange(1000, dtype=float)
    threshold = target_threshold(normal_scores, 0.01)
    assert threshold == 990.0
    assert np.count_nonzero(normal_scores > threshold) == 9


def test_nonfinite_scores_are_rejected_before_calibration():
    with pytest.raises(ValueError):
        empirical_percentile(np.array([0.1, np.nan]), np.array([0.2]))
