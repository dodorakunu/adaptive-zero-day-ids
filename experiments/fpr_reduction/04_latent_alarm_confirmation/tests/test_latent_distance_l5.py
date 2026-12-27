import numpy as np
from importlib import import_module

_runner = import_module("experiments.fpr_reduction.04_latent_alarm_confirmation.evaluate_latent_distance_l5")
_base = import_module("experiments.fpr_reduction.03_latent_distance.evaluate_latent_distance")
preserved_red_min_fpr = _runner.preserved_red_min_fpr
second_stage_decisions = _runner.second_stage_decisions
binary_metrics = _base.binary_metrics


def test_second_stage_only_suppresses_selected_tiers_and_keeps_unselected_red():
    base = np.array([True, True, True, False])
    tiers = np.array(["red", "orange", "yellow", "normal"])
    latent_pass = np.array([False, False, True, False])
    pred, suppressed = second_stage_decisions(base, tiers, latent_pass, ["orange", "yellow"])
    assert pred.tolist() == [True, False, True, False]
    assert suppressed.tolist() == [False, True, False, False]


def test_red_preserving_theoretical_fpr_is_red_benign_fraction():
    tiers = np.array(["red", "red", "orange", "yellow", "normal"])
    labels = np.array(["BENIGN", "FTP-PATATOR", "BENIGN", "BENIGN", "BENIGN"])
    assert preserved_red_min_fpr(tiers, labels) == 0.25


def test_benign_only_split_is_counted_as_false_positives_not_true_positives():
    labels = np.full(3, "BENIGN", dtype="<U32")
    result = binary_metrics(labels, np.array([True, False, False]), np.array([.9, .1, .2]))
    assert (result["tp"], result["fp"], result["tn"], result["fn"]) == (0, 1, 2, 0)
