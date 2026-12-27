"""Unit tests for Method 2 FPR reduction module (Per-Protocol + SPOT/DSPOT + Latent Mahalanobis-MSE)."""

import numpy as np
import pytest

from src.detection.autoencoder import SymmetricAutoencoder
from src.threshold.fpr_reduction import (
    PROTO_OTHER,
    PROTO_TCP,
    PROTO_UDP,
    LatentMahalanobisCompositeScorer,
    PerProtocolCausalTieredConfirmer,
    PerProtocolTieredConfig,
    extract_protocol_groups_from_matrix,
    extract_protocol_groups_from_numbers,
    fit_pot_gpd_threshold,
    run_dspot_stream_thresholds,
)


def test_protocol_group_extraction_from_matrix_and_numbers():
    mat = np.zeros((4, 18), dtype=np.float32)
    mat[0, 15] = 1.0  # TCP
    mat[1, 16] = 1.0  # UDP
    mat[2, 17] = 1.0  # OTHER
    mat[3, 15] = 1.0  # TCP
    g_mat = extract_protocol_groups_from_matrix(mat)
    assert list(g_mat) == [PROTO_TCP, PROTO_UDP, PROTO_OTHER, PROTO_TCP]

    g_num = extract_protocol_groups_from_numbers([6, 17, 0, 1, 6])
    assert list(g_num) == [PROTO_TCP, PROTO_UDP, PROTO_OTHER, PROTO_OTHER, PROTO_TCP]


def test_pot_gpd_threshold_is_finite_monotonic_in_risk_q():
    rng = np.random.default_rng(42)
    scores = rng.lognormal(mean=-7.0, sigma=0.8, size=10_000)

    pot_loose = fit_pot_gpd_threshold(scores, q=1e-3, init_level=0.98)
    pot_strict = fit_pot_gpd_threshold(scores, q=1e-4, init_level=0.98)

    assert pot_loose.threshold >= pot_loose.init_threshold
    assert pot_strict.threshold >= pot_loose.threshold
    assert pot_strict.n_excesses >= 150
    assert pot_strict.to_dict()["risk_q"] == pytest.approx(1e-4)


def test_dspot_stream_thresholds_adapt_upward_on_benign_drift_and_ignore_extreme_spikes():
    rng = np.random.default_rng(7)
    init_scores = rng.exponential(0.002, size=1500)
    benign_drift = rng.exponential(0.002, size=600) + 0.004
    extreme_attack = np.full(50, 5.0)
    stream = np.concatenate([benign_drift, extreme_attack, benign_drift[:200]])

    taus = run_dspot_stream_thresholds(init_scores, stream, q=1e-4, init_level=0.98, drift_window=128)
    assert taus.shape == stream.shape
    assert np.isfinite(taus).all()
    # Local moving average tracks the benign upward shift
    assert taus[550] > taus[10]
    # Extreme 5.0 spikes are NOT absorbed into the local baseline (anti-poisoning)
    assert taus[660] < 0.5


def test_latent_mahalanobis_composite_scorer_fit_score_and_serialize():
    rng = np.random.default_rng(12)
    model = SymmetricAutoencoder(input_dim=18, hidden_dims=(16, 8), latent_dim=4)
    train_mat = rng.normal(0.0, 0.2, size=(400, 18)).astype(np.float32)
    cal_mat = rng.normal(0.0, 0.2, size=(200, 18)).astype(np.float32)
    attack_mat = rng.normal(3.0, 0.5, size=(30, 18)).astype(np.float32)

    scorer = LatentMahalanobisCompositeScorer.fit(
        model, train_mat, cal_mat, latent_weight=0.25, reg_eps=1e-4
    )
    cal_scores = scorer.score_matrix(model, cal_mat)
    atk_scores = scorer.score_matrix(model, attack_mat)

    assert cal_scores.shape == (200,)
    assert np.isfinite(cal_scores).all() and (cal_scores >= 0).all()
    assert float(np.median(atk_scores)) > float(np.quantile(cal_scores, 0.99))

    restored = LatentMahalanobisCompositeScorer.from_dict(scorer.to_dict())
    assert np.allclose(restored.score_matrix(model, attack_mat), atk_scores)


def test_per_protocol_tiered_floor_protection_prevents_udp_collapse_and_isolates_other():
    rng = np.random.default_rng(21)
    # UDP is quiet (median ~0.0001), TCP is louder (~0.001), OTHER is very high (~0.10)
    n_tcp, n_udp, n_other = 3000, 3000, 15
    cal_scores = np.concatenate([
        rng.lognormal(-6.5, 0.7, size=n_tcp),
        rng.lognormal(-9.0, 0.5, size=n_udp),
        rng.uniform(0.09, 0.14, size=n_other),
    ])
    cal_groups = np.concatenate([
        np.full(n_tcp, PROTO_TCP, dtype=np.int8),
        np.full(n_udp, PROTO_UDP, dtype=np.int8),
        np.full(n_other, PROTO_OTHER, dtype=np.int8),
    ])

    naive = PerProtocolTieredConfig.from_calibration_scores(
        cal_scores, cal_groups, floor_with_global=False, use_spot_q_for_high=None
    )
    floored = PerProtocolTieredConfig.from_calibration_scores(
        cal_scores, cal_groups, floor_with_global=True, use_spot_q_for_high=1e-4
    )

    # Naive lowers UDP tau_low well below global; floor-protected keeps UDP >= global floor!
    global_q88 = float(np.quantile(cal_scores, 0.88))
    assert naive.udp.tau_low < global_q88 * 0.5
    assert floored.udp.tau_low >= global_q88 - 1e-12
    # OTHER gets an elevated threshold above its benign range (> 0.14)
    assert floored.other.tau_high > 0.14

    conf = PerProtocolCausalTieredConfirmer(floored)
    # Benign OTHER flow at 0.12 must NOT trigger a Red false alarm!
    dec_other = conf.evaluate(0.12, proto_group=PROTO_OTHER, timestamp_us=1_000_000, source_ip="10.0.0.5")
    assert dec_other.is_anomaly is False
    # Extreme TCP flow triggers immediate Red alarm
    dec_tcp = conf.evaluate(
        floored.tcp.tau_high * 1.5, proto_group=PROTO_TCP, timestamp_us=2_000_000, source_ip="172.16.0.1"
    )
    assert dec_tcp.is_anomaly is True
    assert dec_tcp.tier == "red"


def test_per_protocol_confirmer_batch_and_dynamic_tau_high():
    rng = np.random.default_rng(33)
    cal_scores = rng.lognormal(-7.0, 0.6, size=2000)
    cal_groups = np.zeros(2000, dtype=np.int8)
    cfg = PerProtocolTieredConfig.from_calibration_scores(
        cal_scores, cal_groups, floor_with_global=True, use_spot_q_for_high=None, mid_min_hits=4
    )
    conf = PerProtocolCausalTieredConfirmer(cfg)

    scores = np.array([0.0001, 0.0002, 0.5, 0.5], dtype=np.float64)
    groups = np.zeros(4, dtype=np.int8)
    ts = np.arange(4, dtype=np.int64) * 1_000_000
    srcs = ["10.0.0.1"] * 4
    # Dynamic tau_high allows index 2 (0.5 > 0.2) to fire RED, but blocks index 3 (0.5 < 1.0)
    dyn_h = np.array([0.2, 0.2, 0.2, 1.0], dtype=np.float64)
    out = conf.evaluate_batch(scores, proto_groups=groups, timestamps_us=ts, source_ips=srcs, dynamic_tau_high=dyn_h)
    assert list(out["tiers"]) == ["normal", "normal", "red", "normal"]
