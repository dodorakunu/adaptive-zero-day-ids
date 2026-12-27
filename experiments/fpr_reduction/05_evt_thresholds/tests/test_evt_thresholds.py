import numpy as np
from importlib import import_module

_runner = import_module("experiments.fpr_reduction.05_evt_thresholds.run_evt_thresholds")
OnlineEVTConfirmer = _runner.OnlineEVTConfirmer
empirical_thresholds = _runner.empirical_thresholds
pot_thresholds = _runner.pot_thresholds
from src.threshold.alarm_confirmation import TieredConfirmationConfig


def test_empirical_thresholds_are_ordered():
    scores = np.linspace(0.01, 1.0, 1000)
    thresholds = empirical_thresholds(scores, {"low": .1, "mid": .05, "high": .01})
    assert thresholds["low"] <= thresholds["mid"] <= thresholds["high"]


def test_pot_fit_or_safe_empirical_fallback_is_finite_and_ordered():
    rng = np.random.default_rng(7)
    scores = np.concatenate([rng.beta(2, 8, 4000), rng.uniform(.5, 1.0, 1000)])
    risks = {"low": .03, "mid": .015, "high": .006}
    fit = pot_thresholds(scores, .9, risks, 50)
    assert np.isfinite(list(fit["thresholds"].values())).all()
    assert fit["thresholds"]["low"] <= fit["thresholds"]["mid"] <= fit["thresholds"]["high"]
    assert fit["fallback"] is False or bool(fit["fallback_reason"])


def test_insufficient_tail_falls_back_to_empirical_thresholds():
    scores = np.arange(1, 101, dtype=float)
    risks = {"low": .1, "mid": .05, "high": .01}
    fit = pot_thresholds(scores, .99, risks, 50)
    assert fit["fallback"] is True
    assert fit["fallback_reason"] == "tail_count<50"
    assert fit["thresholds"] == empirical_thresholds(scores, risks)


def test_online_update_is_applied_after_current_decision_and_rebind_clears_buffer():
    cfg = TieredConfirmationConfig(tau_low=.2, tau_mid=.5, tau_high=.8)
    confirmer = OnlineEVTConfirmer(cfg, {"low": .1, "mid": .05, "high": .01}, .9, 10, 100, 10, 1)
    confirmer.bind_model("m0", np.linspace(.01, 1, 1000), 0)
    current_tau = confirmer.config.tau_low
    decision = confirmer.evaluate(.15, timestamp_us=1, source_ip="s")
    assert decision.tier == "normal"
    assert confirmer.config.tau_low >= current_tau
    confirmer.buffer.append(.12)
    confirmer.bind_model("m1", np.linspace(.02, .8, 1000), 2)
    assert confirmer.bound_model_id == "m1"
    assert len(confirmer.buffer) == 0
