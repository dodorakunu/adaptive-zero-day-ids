"""Comprehensive unit & integration tests for adaptive tiered (3-tier) thresholds."""

from datetime import datetime, timezone

import numpy as np
import pytest

from src.adaptation.validator import ValidationPolicy
from src.application.adaptive_model_pipeline import AdaptiveModelPipeline
from src.application.adaptive_threshold_pipeline import AdaptiveThresholdPipeline
from src.application.static_pipeline import train_initial_bundle
from src.application.unified_pipeline import UnifiedIDSPipeline
from src.config_loader import load_config
from src.contracts import DriftEvent
from src.ingestion.feature_mapper import map_flow_record
from src.registry.bundle_store import BundleStore
from src.repository.sqlite_repository import SQLiteRepository
from src.threshold.adaptive_threshold import (
    AdaptiveTieredThresholdManager,
    TieredAdaptationPolicy,
    _enforce_monotonic_tiers,
)
from src.threshold.alarm_confirmation import (
    CausalTieredAlarmConfirmer,
    TieredConfirmationConfig,
)
from src.threshold.calibrator import calibrate_initial_threshold
from src.threshold.decider import ThresholdDecider


class _FixedSeqDriftDetector:
    """Deterministic stub detector that fires a DriftEvent at specified sequence numbers."""

    def __init__(self, trigger_seqs: set[int], bundle_id: str = "bundle-stub") -> None:
        self.trigger_seqs = set(trigger_seqs)
        self.bundle_id = bundle_id

    def update(self, score: float, *, seq: int) -> DriftEvent | None:
        if seq in self.trigger_seqs:
            return DriftEvent(
                drift_id=f"drift-seq-{seq}",
                bundle_id=self.bundle_id,
                seq_start=max(0, seq - 32),
                seq_end=seq,
                detector_params={"delta": 0.0001},
                statistics={"last_score": float(score)},
                detected_at=datetime.now(timezone.utc),
            )
        return None


def _make_calibration_scores(seed: int = 42, n: int = 10_000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.lognormal(mean=-7.0, sigma=0.75, size=n).astype(np.float64)


def _make_flow_records(
    rng: np.random.Generator,
    count: int,
    seq_start: int,
    *,
    dur_mean: float = 1000.0,
    pkt_fwd: int = 10,
) -> list:
    out = []
    for i in range(count):
        row = {
            "Protocol": "6",
            "Flow Duration": float(max(10.0, dur_mean + rng.normal(0.0, 15.0))),
            "Total Fwd Packets": pkt_fwd,
            "Total Backward Packets": 8,
            "Total Length of Fwd Packets": 600.0,
            "Total Length of Bwd Packets": 450.0,
            "Flow Packets/s": 18.0,
            "Flow Bytes/s": 1050.0,
            "Packet Length Mean": 65.0,
            "Flow IAT Mean": 55.0,
        }
        out.append(
            map_flow_record(
                row,
                source_id="adaptive_tiered_test.csv",
                seq=seq_start + i,
                event_time=None,
                received_at=datetime(2026, 12, 26, tzinfo=timezone.utc),
            )
        )
    return out


# ---------------------------------------------------------------------------
# 1. Calibrator, Decider & TieredConfirmationConfig artifact support
# ---------------------------------------------------------------------------


def test_calibrator_tiered_quantiles_opt_in_and_backwards_compatible():
    scores = _make_calibration_scores()
    base = calibrate_initial_threshold(scores, model_id="m-1", quantile=0.999)
    assert "tiered_thresholds" not in base

    tiered_art = calibrate_initial_threshold(
        scores,
        model_id="m-1",
        quantile=0.999,
        tiered_quantiles={"low": 0.88, "mid": 0.975, "high": 0.999},
    )
    assert "tiered_thresholds" in tiered_art
    assert tiered_art["threshold_id"] != base["threshold_id"]

    t = tiered_art["tiered_thresholds"]
    assert 0 < t["tau_low"] <= t["tau_mid"] <= t["tau_high"]
    assert t["quantiles"] == {"low": 0.88, "mid": 0.975, "high": 0.999}
    # Yellow upper bound multiplier (1.3x) must be tighter than Red (1.8x)
    assert t["allowed_ranges"]["low"][1] == pytest.approx(1.3 * t["initial_tau_low"])
    assert t["allowed_ranges"]["high"][1] == pytest.approx(1.8 * t["initial_tau_high"])

    decider = ThresholdDecider(tiered_art)
    assert decider.tiered_thresholds is not None
    assert decider.tiered_thresholds["tau_mid"] == pytest.approx(t["tau_mid"])

    cfg = TieredConfirmationConfig.from_threshold_metadata(tiered_art, mid_min_hits=8)
    assert cfg.tau_low == pytest.approx(t["tau_low"])
    assert cfg.tau_mid == pytest.approx(t["tau_mid"])
    assert cfg.tau_high == pytest.approx(t["tau_high"])
    assert (cfg.q_low, cfg.q_mid, cfg.q_high) == (0.88, 0.975, 0.999)
    assert cfg.mid_min_hits == 8


def test_decider_rejects_inverted_tiered_thresholds():
    scores = _make_calibration_scores(n=2000)
    art = calibrate_initial_threshold(
        scores,
        model_id="m-1",
        tiered_quantiles={"low": 0.88, "mid": 0.975, "high": 0.999},
    )
    art["tiered_thresholds"]["tau_low"] = art["tiered_thresholds"]["tau_high"] * 2.0
    with pytest.raises(ValueError, match="tau_low <= tau_mid <= tau_high"):
        ThresholdDecider(art)


def test_enforce_monotonic_tiers_never_violates_order_or_upper_cap():
    l, m, h = _enforce_monotonic_tiers(0.050, 0.020, 0.030, epsilon=1e-8)
    assert 1e-8 <= l <= m <= h <= 0.030
    assert (l, m, h) == (0.020, 0.020, 0.030)

    l2, m2, h2 = _enforce_monotonic_tiers(0.005, 0.040, 0.030, epsilon=1e-8)
    assert (l2, m2, h2) == (0.005, 0.030, 0.030)


# ---------------------------------------------------------------------------
# 2. AdaptiveTieredThresholdManager modes, asymmetry, bounds, anti-poisoning
# ---------------------------------------------------------------------------


def test_tiered_manager_asymmetric_per_tier_ema_and_step_caps():
    scores = _make_calibration_scores(seed=10, n=10_000)
    art = calibrate_initial_threshold(
        scores,
        model_id="m-1",
        quantile=0.999,
        confidence_quantile=0.80,
        tiered_quantiles={"low": 0.88, "mid": 0.975, "high": 0.999},
    )
    decider = ThresholdDecider(art)

    policy = TieredAdaptationPolicy(
        alpha_high=0.10,
        alpha_mid=0.25,
        alpha_low=0.12,
        max_step_high=0.10,
        max_step_mid=0.10,
        max_step_low=0.05,
        update_mode="median_scaled",
        min_samples=200,
        min_confidence_ratio=0.50,
        max_anomaly_ratio=0.05,
    )
    mgr = AdaptiveTieredThresholdManager(policy)

    # Shift normal distribution gently upward by 1.35x (still below anomaly ratio cap)
    shifted = scores[:500] * 1.35
    res = mgr.propose_update(
        decider,
        decider.tiered_thresholds,
        shifted,
        drift_detected=True,
        valid_from_seq=500,
        confirmed_burst_alarms=0,
    )
    assert res["status"] == "proposed"
    old = res["old_tiered_thresholds"]
    new = res["new_tiered_thresholds"]
    assert new["tau_low"] > old["tau_low"]
    assert new["tau_mid"] > old["tau_mid"]
    assert new["tau_high"] > old["tau_high"]
    assert new["tau_low"] <= new["tau_mid"] <= new["tau_high"]

    # Verify per-tier relative moves reflect asymmetric alphas & step caps:
    rel_high = (new["tau_high"] - old["tau_high"]) / old["tau_high"]
    rel_mid = (new["tau_mid"] - old["tau_mid"]) / old["tau_mid"]
    rel_low = (new["tau_low"] - old["tau_low"]) / old["tau_low"]
    assert rel_low <= 0.05 + 1e-9  # capped by max_step_low = 0.05
    assert rel_mid > rel_high      # orange adapts faster than red (0.25 vs 0.10)
    assert res["artifact"] is not None
    assert ThresholdDecider(res["artifact"]).tiered_thresholds["tau_mid"] == pytest.approx(new["tau_mid"])


def test_tiered_manager_hybrid_mode_uses_quantile_for_low_mid_and_median_scaled_for_high():
    scores = _make_calibration_scores(seed=11, n=10_000)
    art = calibrate_initial_threshold(
        scores,
        model_id="m-1",
        quantile=0.999,
        confidence_quantile=0.80,
        tiered_quantiles={"low": 0.88, "mid": 0.975, "high": 0.999},
    )
    decider = ThresholdDecider(art)

    policy = TieredAdaptationPolicy(
        update_mode="hybrid",
        min_samples=300,
        min_confidence_ratio=0.50,
        max_anomaly_ratio=0.05,
    )
    mgr = AdaptiveTieredThresholdManager(policy)

    # 500 samples: >= 64 (low Q88), >= 200 (mid Q97.5), < 5000 (high Q99.9 -> median_scaled!)
    shifted = scores[:500] * 1.15
    res = mgr.propose_update(
        decider,
        decider.tiered_thresholds,
        shifted,
        drift_detected=True,
        valid_from_seq=500,
    )
    assert res["status"] == "proposed"
    details = res["tier_details"]
    assert details["low"]["candidate_source"] == "empirical_quantile"
    assert details["mid"]["candidate_source"] == "empirical_quantile"
    assert details["high"]["candidate_source"] == "median_scaled"


def test_tiered_manager_enforces_yellow_tight_upper_bound_over_repeated_updates():
    scores = _make_calibration_scores(seed=12, n=5_000)
    art = calibrate_initial_threshold(
        scores,
        model_id="m-1",
        quantile=0.999,
        confidence_quantile=0.95,
        tiered_quantiles={"low": 0.88, "mid": 0.975, "high": 0.999},
    )
    decider = ThresholdDecider(art)
    init_low = decider.tiered_thresholds["initial_tau_low"]

    policy = TieredAdaptationPolicy(
        alpha_low=0.50,
        alpha_mid=0.50,
        alpha_high=0.50,
        max_step_low=0.20,
        max_step_mid=0.20,
        max_step_high=0.20,
        bounds_low=(0.7, 1.3),
        update_mode="median_scaled",
        min_samples=100,
        min_confidence_ratio=0.10,
        max_anomaly_ratio=0.50,
    )
    mgr = AdaptiveTieredThresholdManager(policy)

    state = dict(decider.tiered_thresholds)
    # Repeated large upward shifts: tau_low MUST never exceed 1.3 * initial_tau_low
    for step in range(1, 15):
        res = mgr.propose_update(
            decider,
            state,
            scores[:200] * 3.0,
            drift_detected=True,
            valid_from_seq=step * 200,
        )
        if res["status"] == "proposed":
            state = dict(res["tiered_state"])
    assert state["tau_low"] <= 1.3 * init_low + 1e-12
    assert state["tau_low"] == pytest.approx(1.3 * init_low, rel=1e-4)


def test_tiered_manager_anti_poisoning_gates():
    scores = _make_calibration_scores(seed=13, n=5_000)
    art = calibrate_initial_threshold(
        scores,
        model_id="m-1",
        quantile=0.999,
        confidence_quantile=0.80,
        tiered_quantiles={"low": 0.88, "mid": 0.975, "high": 0.999},
    )
    decider = ThresholdDecider(art)
    policy = TieredAdaptationPolicy(
        min_samples=100,
        min_confidence_ratio=0.70,
        max_anomaly_ratio=0.02,
        freeze_on_confirmed_burst=True,
        min_burst_alarms_to_freeze=1,
    )
    mgr = AdaptiveTieredThresholdManager(policy)

    # 1. Confirmed attack burst freezes update even if scores look benign
    frozen = mgr.propose_update(
        decider,
        decider.tiered_thresholds,
        scores[:200] * 1.10,
        drift_detected=True,
        valid_from_seq=200,
        confirmed_burst_alarms=1,
    )
    assert frozen["status"] == "skipped"
    assert frozen["reason"] == "confirmed_attack_burst_freeze"

    # 2. High anomaly ratio blocks update
    attack_heavy = np.concatenate([scores[:180], np.full(20, decider.threshold * 5.0)])
    high_anom = mgr.propose_update(
        decider,
        decider.tiered_thresholds,
        attack_heavy,
        drift_detected=True,
        valid_from_seq=200,
    )
    assert high_anom["status"] == "skipped"
    assert high_anom["reason"] == "high_anomaly_ratio"

    # 3. Low confidence ratio blocks update
    uncertain = np.full(200, (decider.confidence_threshold_q95 + decider.threshold) * 0.5)
    low_conf = mgr.propose_update(
        decider,
        decider.tiered_thresholds,
        uncertain,
        drift_detected=True,
        valid_from_seq=200,
    )
    assert low_conf["status"] == "skipped"
    assert low_conf["reason"] == "low_confidence_ratio"

    # 4. No drift blocks update
    no_drift = mgr.propose_update(
        decider,
        decider.tiered_thresholds,
        scores[:200] * 1.1,
        drift_detected=False,
        valid_from_seq=200,
    )
    assert no_drift["status"] == "skipped"
    assert no_drift["reason"] == "no_drift"


def test_recalibrate_for_adapted_model_avoids_q80_truncation_bias():
    scores = _make_calibration_scores(seed=14, n=10_000)
    art = calibrate_initial_threshold(
        scores,
        model_id="m-1",
        quantile=0.999,
        confidence_quantile=0.80,
        tiered_quantiles={"low": 0.88, "mid": 0.975, "high": 0.999},
    )
    decider = ThresholdDecider(art)
    q80 = decider.confidence_threshold_q95

    policy = TieredAdaptationPolicy(
        alpha_low=0.5,
        alpha_mid=0.5,
        alpha_high=0.5,
        max_step_low=0.25,
        max_step_mid=0.25,
        max_step_high=0.25,
        update_mode="hybrid",
    )
    mgr = AdaptiveTieredThresholdManager(policy)

    # Suppose traffic shifted 1.2x upward, and new model kept same scale on anchor
    # and reduced post-drift MSE by only 5% (model_shift = 0.95 -> net 1.14x).
    # val_pd is Q80-truncated (only scores <= q80), whereas post_drift_raw_scores is untruncated!
    raw_pd = scores[:2000] * 1.20
    active_pd = raw_pd[raw_pd <= q80]
    cand_pd = active_pd * 0.95
    cand_anchor = scores[2000:4000]

    updated, summary = mgr.recalibrate_for_adapted_model(
        previous_metadata=decider.to_dict(),
        current_tiered=decider.tiered_thresholds,
        candidate_post_drift_scores=cand_pd,
        candidate_anchor_scores=cand_anchor,
        active_post_drift_scores=active_pd,
        post_drift_raw_scores=raw_pd,
    )
    assert summary["projection_mode"] == "anchor_envelope_and_projected_raw"
    assert summary["model_shift_ratio"] == pytest.approx(0.95, rel=1e-2)
    # Must NOT collapse below initial tau_low due to Q80 truncation (in fact net distribution is >= 1.0x)
    assert updated["tau_low"] >= decider.tiered_thresholds["tau_low"] * 0.98
    assert updated["tau_mid"] >= decider.tiered_thresholds["tau_mid"] * 0.98
    assert updated["tau_low"] <= updated["tau_mid"] <= updated["tau_high"]


def test_static_tiered_thresholds_remain_unchanged_when_adaptive_tiered_disabled(tmp_path):
    cfg, store, loaded, cal_mat, _ = _build_small_bundle(tmp_path, include_tiered_in_artifact=True)
    tier_cfg = TieredConfirmationConfig.from_threshold_metadata(loaded.decider.to_dict())
    confirmer = CausalTieredAlarmConfirmer(tier_cfg)
    init_thresholds = (tier_cfg.tau_low, tier_cfg.tau_mid, tier_cfg.tau_high)

    policy = ValidationPolicy(
        max_anomaly_ratio=0.35,
        min_confidence_ratio=0.30,
        min_accepted_samples=16,
        max_post_drift_loss_ratio=0.99,
        max_anchor_loss_ratio=5.0,
        max_anchor_fpr=0.50,
    )
    pipe = AdaptiveModelPipeline(
        loaded_bundle=loaded,
        bundle_store=store,
        config=cfg,
        policy=policy,
        drift_detector=_FixedSeqDriftDetector({10}, bundle_id=loaded.bundle.bundle_id),
        min_post_drift_samples=48,
        adaptation_cooldown_records=0,
        confidence_quantile=0.80,
        alarm_confirmer=confirmer,
        adaptive_tiered_thresholds=False,
    )
    pipe.seed_replay_anchors(cal_mat)

    rng = np.random.default_rng(77)
    stream_recs = [
        *_make_flow_records(rng, 12, 1001, dur_mean=1000.0),
        *_make_flow_records(rng, 64, 1013, dur_mean=1014.0),
    ]
    stream_mat, _, _ = loaded.transformer.transform_batch_matrix(stream_recs)
    n = stream_mat.shape[0]
    pipe.process_matrix(
        stream_mat,
        batch_size=32,
        timestamps_us=np.arange(n, dtype=np.int64) * 1_000_000,
        source_ips=[f"10.0.0.{(i % 20) + 1}" for i in range(n)],
    )
    assert pipe.total_activations >= 1
    assert pipe.total_tiered_updates == 0
    assert confirmer.threshold_updates == 0
    assert (confirmer.config.tau_low, confirmer.config.tau_mid, confirmer.config.tau_high) == init_thresholds


def test_confirmer_tracks_threshold_history_and_preserves_quantiles():
    scores = _make_calibration_scores(seed=15, n=2_000)
    cfg = TieredConfirmationConfig.from_calibration_scores(
        scores, q_high=0.999, q_mid=0.975, q_low=0.88
    )
    conf = CausalTieredAlarmConfirmer(cfg)
    assert conf.threshold_updates == 0
    assert len(conf.threshold_history) == 1

    changed = conf.update_thresholds(
        tau_high=cfg.tau_high * 1.05,
        tau_mid=cfg.tau_mid * 1.05,
        tau_low=cfg.tau_low * 1.03,
        seq=500,
        reason="test_adapt",
    )
    assert changed is True
    assert conf.threshold_updates == 1
    assert (conf.config.q_low, conf.config.q_mid, conf.config.q_high) == (0.88, 0.975, 0.999)
    assert conf.threshold_history[-1]["reason"] == "test_adapt"
    assert conf.threshold_history[-1]["seq"] == 500
    assert conf.summary()["threshold_updates"] == 1

    # No-op update does not increment counter
    changed_again = conf.update_thresholds(
        tau_high=conf.config.tau_high,
        tau_mid=conf.config.tau_mid,
        tau_low=conf.config.tau_low,
        seq=600,
        reason="noop",
    )
    assert changed_again is False
    assert conf.threshold_updates == 1


# ---------------------------------------------------------------------------
# 3. End-to-End Pipeline Integration Tests
# ---------------------------------------------------------------------------


def _build_small_bundle(tmp_path, *, include_tiered_in_artifact: bool = True):
    rng = np.random.default_rng(42)
    cfg = load_config()
    cfg["max_epochs"] = 8
    cfg["train_batch_size"] = 64
    cfg["threshold_quantile"] = 0.99
    cfg["drift_min_records"] = 24
    cfg["threshold_min_samples"] = 48
    cfg["threshold_window_size"] = 128
    cfg["replay_buffer_size"] = 256
    cfg["adapt_lr"] = 0.002
    cfg["adapt_max_epochs"] = 5

    store_root = tmp_path / "artifacts"
    loaded = train_initial_bundle(
        _make_flow_records(rng, 160, 1, dur_mean=1000.0),
        _make_flow_records(rng, 48, 201, dur_mean=1000.0),
        _make_flow_records(rng, 96, 301, dur_mean=1000.0),
        config=cfg,
        artifacts_root=store_root,
        bundle_id="bundle-init",
    )
    cal_mat, _, _ = loaded.transformer.transform_batch_matrix(
        _make_flow_records(rng, 120, 401, dur_mean=1000.0)
    )
    cal_scores = loaded.scorer.score_batch(cal_mat)

    store = BundleStore(store_root)
    if include_tiered_in_artifact:
        thr_meta = calibrate_initial_threshold(
            cal_scores,
            model_id=loaded.bundle.model_id,
            quantile=0.99,
            confidence_quantile=0.80,
            valid_from_seq=0,
            tiered_quantiles={"low": 0.80, "mid": 0.95, "high": 0.99},
        )
        thr_id, _, _ = store.save_threshold(thr_meta)
        store.create_bundle(
            model_id=loaded.bundle.model_id,
            preprocessing_id=loaded.bundle.preprocessing_id,
            threshold_id=thr_id,
            valid_from_seq=0,
            bundle_id="bundle-init-tiered",
        )
        loaded = store.activate_bundle("bundle-init-tiered", device="cpu")

    return cfg, store, loaded, cal_mat, cal_scores


def test_adaptive_model_pipeline_syncs_tiered_thresholds_on_activation_and_rollback(tmp_path):
    cfg, store, loaded, cal_mat, _ = _build_small_bundle(tmp_path, include_tiered_in_artifact=True)
    tier_cfg = TieredConfirmationConfig.from_threshold_metadata(
        loaded.decider.to_dict(),
        mid_min_hits=5,
        low_min_hits=6,
    )
    confirmer = CausalTieredAlarmConfirmer(tier_cfg)
    init_thresholds = (tier_cfg.tau_low, tier_cfg.tau_mid, tier_cfg.tau_high)

    # Relax validation thresholds so synthetic shift triggers clean model activation deterministically
    policy = ValidationPolicy(
        max_anomaly_ratio=0.35,
        min_confidence_ratio=0.30,
        min_accepted_samples=16,
        max_post_drift_loss_ratio=0.99,
        max_anchor_loss_ratio=5.0,
        max_anchor_fpr=0.50,
    )
    tiered_policy = TieredAdaptationPolicy(
        alpha_high=0.30,
        alpha_mid=0.35,
        alpha_low=0.30,
        max_step_high=0.15,
        max_step_mid=0.15,
        max_step_low=0.12,
        update_mode="hybrid",
        min_samples=48,
        min_confidence_ratio=0.30,
        max_anomaly_ratio=0.35,
    )

    pipe = AdaptiveModelPipeline(
        loaded_bundle=loaded,
        bundle_store=store,
        config=cfg,
        policy=policy,
        drift_detector=_FixedSeqDriftDetector({10}, bundle_id=loaded.bundle.bundle_id),
        min_post_drift_samples=48,
        adaptation_cooldown_records=0,
        confidence_quantile=0.80,
        alarm_confirmer=confirmer,
        freeze_adaptation_on_confirmed_burst=False,
        adaptive_tiered_thresholds=True,
        tiered_policy=tiered_policy,
    )
    pipe.seed_replay_anchors(cal_mat)

    rng = np.random.default_rng(77)
    stream_recs = [
        *_make_flow_records(rng, 12, 1001, dur_mean=1000.0),
        *_make_flow_records(rng, 64, 1013, dur_mean=1014.0),
    ]
    stream_mat, _, _ = loaded.transformer.transform_batch_matrix(stream_recs)
    n = stream_mat.shape[0]
    ts = np.arange(n, dtype=np.int64) * 1_000_000
    srcs = [f"10.0.0.{(i % 20) + 1}" for i in range(n)]

    out = pipe.process_matrix(
        stream_mat,
        batch_size=32,
        timestamps_us=ts,
        source_ips=srcs,
    )
    assert pipe.total_activations >= 1
    assert pipe.total_tiered_updates >= 1
    assert confirmer.threshold_updates >= 1
    assert len(out["tiered_updates"]) >= 1

    # Active bundle's threshold.json must contain the synced tiered_thresholds!
    active_tiered = pipe.active_loaded.decider.tiered_thresholds
    assert active_tiered is not None
    assert confirmer.config.tau_low == pytest.approx(active_tiered["tau_low"])
    assert confirmer.config.tau_mid == pytest.approx(active_tiered["tau_mid"])
    assert confirmer.config.tau_high == pytest.approx(active_tiered["tau_high"])
    assert (confirmer.config.tau_low, confirmer.config.tau_mid, confirmer.config.tau_high) != init_thresholds

    # Rollback MUST atomically restore the initial bundle's exact tiered thresholds!
    pipe.rollback(reason="test_revert")
    assert pipe.active_loaded.bundle.bundle_id == "bundle-init-tiered"
    assert confirmer.config.tau_low == pytest.approx(init_thresholds[0])
    assert confirmer.config.tau_mid == pytest.approx(init_thresholds[1])
    assert confirmer.config.tau_high == pytest.approx(init_thresholds[2])


def test_adaptive_model_pipeline_drift_only_tiered_adaptation_when_model_adaptation_disabled(tmp_path):
    cfg, store, loaded, cal_mat, _ = _build_small_bundle(tmp_path, include_tiered_in_artifact=True)
    cfg["model_adaptation"] = False
    cfg["threshold_adaptation"] = True

    tier_cfg = TieredConfirmationConfig.from_threshold_metadata(loaded.decider.to_dict())
    confirmer = CausalTieredAlarmConfirmer(tier_cfg)
    init_thresholds = (tier_cfg.tau_low, tier_cfg.tau_mid, tier_cfg.tau_high)

    tiered_policy = TieredAdaptationPolicy(
        update_mode="median_scaled",
        min_samples=48,
        min_confidence_ratio=0.20,
        max_anomaly_ratio=0.50,
    )
    pipe = AdaptiveModelPipeline(
        loaded_bundle=loaded,
        bundle_store=store,
        config=cfg,
        drift_detector=_FixedSeqDriftDetector({10}, bundle_id=loaded.bundle.bundle_id),
        min_post_drift_samples=48,
        adaptation_cooldown_records=0,
        alarm_confirmer=confirmer,
        adaptive_tiered_thresholds=True,
        tiered_policy=tiered_policy,
    )

    rng = np.random.default_rng(99)
    stream_recs = [
        *_make_flow_records(rng, 12, 2001, dur_mean=1000.0),
        *_make_flow_records(rng, 60, 2013, dur_mean=1012.0),
    ]
    stream_mat, _, _ = loaded.transformer.transform_batch_matrix(stream_recs)
    n = stream_mat.shape[0]
    ts = np.arange(n, dtype=np.int64) * 1_000_000
    srcs = [f"10.0.1.{(i % 25) + 1}" for i in range(n)]

    pipe.process_matrix(stream_mat, batch_size=32, timestamps_us=ts, source_ips=srcs)

    assert pipe.total_activations == 0
    assert pipe.total_tiered_updates == 1
    assert (confirmer.config.tau_low, confirmer.config.tau_mid, confirmer.config.tau_high) != init_thresholds
    assert confirmer.config.tau_low <= confirmer.config.tau_mid <= confirmer.config.tau_high


def test_burst_freeze_blocks_tiered_threshold_inflation_during_attack(tmp_path):
    cfg, store, loaded, cal_mat, _ = _build_small_bundle(tmp_path, include_tiered_in_artifact=True)
    cfg["model_adaptation"] = False
    cfg["threshold_adaptation"] = True

    tier_cfg = TieredConfirmationConfig.from_threshold_metadata(
        loaded.decider.to_dict(),
        mid_min_hits=4,
        low_min_hits=5,
    )
    confirmer = CausalTieredAlarmConfirmer(tier_cfg)
    init_thresholds = (tier_cfg.tau_low, tier_cfg.tau_mid, tier_cfg.tau_high)

    pipe = AdaptiveModelPipeline(
        loaded_bundle=loaded,
        bundle_store=store,
        config=cfg,
        drift_detector=_FixedSeqDriftDetector({5}, bundle_id=loaded.bundle.bundle_id),
        min_post_drift_samples=48,
        adaptation_cooldown_records=0,
        alarm_confirmer=confirmer,
        freeze_adaptation_on_confirmed_burst=True,
        min_burst_alarms_to_freeze=1,
        adaptive_tiered_thresholds=True,
        tiered_policy=TieredAdaptationPolicy(
            min_samples=48,
            min_confidence_ratio=0.10,
            max_anomaly_ratio=0.80,
            freeze_on_confirmed_burst=True,
        ),
    )

    rng = np.random.default_rng(101)
    # 6 benign flows, then a sustained attack burst from a single attacker IP + benign mix
    stream_recs = [
        *_make_flow_records(rng, 6, 3001, dur_mean=1000.0),
        *_make_flow_records(rng, 15, 3007, dur_mean=40000.0),
        *_make_flow_records(rng, 45, 3022, dur_mean=1000.0),
    ]
    stream_mat, _, _ = loaded.transformer.transform_batch_matrix(stream_recs)
    n = stream_mat.shape[0]
    ts = np.arange(n, dtype=np.int64) * 1_000_000
    srcs = ["10.0.0.1"] * 6 + ["172.16.0.99"] * 15 + ["10.0.0.2"] * 45

    out = pipe.process_matrix(stream_mat, batch_size=32, timestamps_us=ts, source_ips=srcs)
    assert pipe.total_burst_freezes >= 1
    assert pipe.total_tiered_updates == 0
    assert (confirmer.config.tau_low, confirmer.config.tau_mid, confirmer.config.tau_high) == init_thresholds
    assert any(u["reason"] == "confirmed_attack_burst_freeze" for u in out["tiered_updates"])


def test_adaptive_threshold_pipeline_integrates_tiered_confirmer():
    scores = _make_calibration_scores(seed=20, n=5_000)
    art = calibrate_initial_threshold(
        scores,
        model_id="m-1",
        quantile=0.999,
        confidence_quantile=0.80,
        tiered_quantiles={"low": 0.88, "mid": 0.975, "high": 0.999},
    )
    decider = ThresholdDecider(art)
    tier_cfg = TieredConfirmationConfig.from_threshold_metadata(art, mid_min_hits=4, low_min_hits=5)
    confirmer = CausalTieredAlarmConfirmer(tier_cfg)
    init_thresholds = (tier_cfg.tau_low, tier_cfg.tau_mid, tier_cfg.tau_high)

    cfg = load_config()
    cfg["threshold_min_samples"] = 40
    cfg["threshold_window_size"] = 128
    cfg["threshold_min_confidence_ratio"] = 0.50
    cfg["threshold_max_anomaly_ratio"] = 0.05

    pipe = AdaptiveThresholdPipeline(
        decider=decider,
        bundle_id="bundle-thr-only",
        config=cfg,
        drift_detector=_FixedSeqDriftDetector({5}, bundle_id="bundle-thr-only"),
        alarm_confirmer=confirmer,
        tiered_policy=TieredAdaptationPolicy(
            update_mode="median_scaled",
            min_samples=40,
            min_confidence_ratio=0.50,
            max_anomaly_ratio=0.05,
        ),
    )

    shifted = scores[:60] * 1.25
    last_tiered = None
    for i, sc in enumerate(shifted):
        out = pipe.process(
            float(sc),
            seq=i,
            timestamp_us=i * 1_000_000,
            source_ip=f"10.0.0.{(i % 10) + 1}",
        )
        if out["tiered_update_result"] is not None:
            last_tiered = out["tiered_update_result"]

    assert last_tiered is not None
    assert last_tiered["status"] == "proposed"
    assert pipe.total_tiered_updates == 1
    assert confirmer.config.tau_high > init_thresholds[2]
    assert confirmer.config.tau_mid > init_thresholds[1]
    assert confirmer.config.tau_low > init_thresholds[0]


def test_unified_ids_pipeline_forwards_adaptive_tiered_confirmer(tmp_path):
    cfg, store, loaded, cal_mat, _ = _build_small_bundle(tmp_path, include_tiered_in_artifact=True)
    tier_cfg = TieredConfirmationConfig.from_threshold_metadata(loaded.decider.to_dict())
    confirmer = CausalTieredAlarmConfirmer(tier_cfg)
    repo = SQLiteRepository(tmp_path / "ids.sqlite3")

    unified = UnifiedIDSPipeline(
        bundle_store=store,
        repository=repo,
        config=cfg,
        alarm_confirmer=confirmer,
        freeze_adaptation_on_confirmed_burst=True,
        adaptive_tiered_thresholds=True,
        explain_anomalies=False,
    )
    n = cal_mat.shape[0]
    summary = unified.process_matrix(
        cal_mat,
        batch_size=32,
        timestamps_us=np.arange(n, dtype=np.int64) * 1_000_000,
        source_ips=["10.0.0.1"] * n,
    )
    assert summary["pipeline"]["adaptive_tiered_thresholds"] is True
    assert "alarm_confirmer" in summary["pipeline"]
    assert summary["repository"]["total_detections"] == n


def test_main_tam_adaptif_config_and_unified_pipeline_auto_wiring(tmp_path):
    from src.config_loader import MAIN_CONFIG_PATH, load_config
    from src.ui.dashboard_service import DashboardService

    main_cfg = load_config(MAIN_CONFIG_PATH)
    assert main_cfg["threshold_quantile"] == 0.999
    assert main_cfg["threshold_min_confidence_ratio"] == 0.70
    assert main_cfg["threshold_max_anomaly_ratio"] == 0.02
    assert main_cfg["adapt_lr"] == 0.00005
    assert main_cfg["adapt_max_epochs"] == 3

    default_policy = TieredAdaptationPolicy.from_config(main_cfg)
    assert default_policy.update_mode == "median_scaled"
    assert default_policy.freeze_on_confirmed_burst is True

    # UnifiedIDSPipeline auto-activates 3-tier confirmer, Q80 confidence, burst freeze, and adaptive tiered
    cfg, store, loaded, cal_mat, _ = _build_small_bundle(tmp_path, include_tiered_in_artifact=True)
    repo = SQLiteRepository(tmp_path / "ids_auto.sqlite3")
    unified = UnifiedIDSPipeline(
        bundle_store=store,
        repository=repo,
        config=cfg,
        explain_anomalies=False,
    )
    assert unified.pipeline.alarm_confirmer is not None
    assert unified.pipeline.adaptive_tiered_thresholds is True
    assert unified.pipeline.freeze_adaptation_on_confirmed_burst is True
    assert unified.pipeline.adapter.confidence_quantile == pytest.approx(0.80)
    assert unified.pipeline.tiered_policy is not None
    assert unified.pipeline.tiered_policy.update_mode == "median_scaled"

    svc = DashboardService(db_path=tmp_path / "ids_auto.sqlite3", artifacts_root=store.root)
    reg = svc.get_bundle_registry_state()
    assert reg["tiered_thresholds"] is not None
    assert reg["tiered_thresholds"]["tau_low"] <= reg["tiered_thresholds"]["tau_mid"] <= reg["tiered_thresholds"]["tau_high"]

