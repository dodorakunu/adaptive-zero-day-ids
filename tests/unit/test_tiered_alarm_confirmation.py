"""Unit tests for the strictly causal 3-tier ("traffic-light") alarm confirmer and M05 integration."""

from datetime import datetime, timezone

import numpy as np
import pytest

from src.application.adaptive_model_pipeline import AdaptiveModelPipeline
from src.application.static_pipeline import train_initial_bundle
from src.config_loader import load_config
from src.ingestion.feature_mapper import map_flow_record
from src.registry.bundle_store import BundleStore
from src.threshold.alarm_confirmation import (
    CausalTieredAlarmConfirmer,
    TieredConfirmationConfig,
)
from src.threshold.calibrator import calibrate_initial_threshold


def _base_config() -> TieredConfirmationConfig:
    return TieredConfirmationConfig(
        tau_high=0.030,
        tau_mid=0.010,
        tau_low=0.003,
        window_seconds=120,
        mid_min_hits=4,
        mid_min_ratio=0.40,
        ddos_min_hits=6,
        ddos_min_distinct_sources=3,
        ddos_min_ratio=0.40,
        low_min_hits=5,
        low_min_ratio=0.90,
    )


def test_red_tier_triggers_immediately_on_single_extreme_flow():
    conf = CausalTieredAlarmConfirmer(_base_config())
    dec = conf.evaluate(0.050, timestamp_us=1_000_000, source_ip="10.0.0.5")
    assert dec.is_anomaly is True
    assert dec.tier == "red"
    # Single-flow red spike must NOT count as a confirmed multi-flow burst!
    assert dec.is_burst_confirmed is False


def test_orange_tier_catches_mixed_traffic_compromised_host_while_blocking_busy_benign():
    conf = CausalTieredAlarmConfirmer(_base_config())
    t0 = 10_000_000

    # Busy benign host: 20 normal flows + 4 medium spikes (ratio = 4/24 = 16.7% < 40%) -> NO alarm!
    for i in range(20):
        d = conf.evaluate(0.0005, timestamp_us=t0 + i * 1_000_000, source_ip="10.0.0.10")
        assert d.is_anomaly is False
    for i in range(4):
        d = conf.evaluate(0.015, timestamp_us=t0 + (20 + i) * 1_000_000, source_ip="10.0.0.10")
        assert d.is_anomaly is False

    # Compromised host: 4 normal flows + 4 attack flows (ratio = 4/8 = 50% >= 40%) -> ORANGE alarm on 4th hit!
    for i in range(4):
        d = conf.evaluate(0.0005, timestamp_us=t0 + i * 1_000_000, source_ip="10.0.0.99")
        assert d.is_anomaly is False
    tiers = []
    for i in range(4):
        d = conf.evaluate(0.015, timestamp_us=t0 + (4 + i) * 1_000_000, source_ip="10.0.0.99")
        tiers.append((d.is_anomaly, d.tier, d.is_burst_confirmed))
    assert tiers[:3] == [(False, "normal", False)] * 3
    assert tiers[3] == (True, "orange", True)


def test_orange_ddos_channel_catches_distributed_multi_source_attack():
    conf = CausalTieredAlarmConfirmer(_base_config())
    t0 = 100_000_000

    # 3 distinct attackers send 2 mid-score flows each to the SAME target service (total 6 hits, 100% ratio)
    # None of the 3 sources individually reaches mid_min_hits=4, yet orange_ddos catches the 6th flow!
    last_dec = None
    seq = 0
    for bot_ip in ("1.1.1.1", "2.2.2.2", "3.3.3.3"):
        for _ in range(2):
            last_dec = conf.evaluate(
                0.015,
                timestamp_us=t0 + seq * 1_000_000,
                source_ip=bot_ip,
                dst_ip="192.168.10.50",
                dst_port=80,
                protocol=6,
            )
            seq += 1
    assert last_dec is not None
    assert last_dec.is_anomaly is True
    assert last_dec.tier == "orange_ddos"
    assert last_dec.is_burst_confirmed is True
    assert last_dec.ddos_distinct_sources == 3


def test_yellow_tier_catches_pure_low_score_burst_but_blocks_mixed_low_score_noise():
    conf = CausalTieredAlarmConfirmer(_base_config())
    t0 = 200_000_000

    # Pure low-score attacker: 5 consecutive flows at 0.005 (above tau_low=0.003, below tau_mid=0.010) -> YELLOW!
    for i in range(4):
        d = conf.evaluate(0.005, timestamp_us=t0 + i * 1_000_000, source_ip="172.16.0.1")
        assert d.is_anomaly is False
    d5 = conf.evaluate(0.005, timestamp_us=t0 + 4_000_000, source_ip="172.16.0.1")
    assert d5.is_anomaly is True
    assert d5.tier == "yellow"
    assert d5.is_burst_confirmed is True

    # Mixed low-score benign host: 3 normal + 5 low-score flows (ratio = 5/8 = 62.5% < 90%) -> NO alarm!
    for i in range(3):
        conf.evaluate(0.0002, timestamp_us=t0 + i * 1_000_000, source_ip="192.168.10.15")
    for i in range(5):
        dn = conf.evaluate(0.005, timestamp_us=t0 + (3 + i) * 1_000_000, source_ip="192.168.10.15")
        assert dn.is_anomaly is False


def test_strict_causality_and_window_expiration():
    conf = CausalTieredAlarmConfirmer(_base_config())
    # 4 yellow hits at t=0..3s, then 1 hit at t=200s (beyond 120s window) -> old hits expire, must NOT trigger!
    for i in range(4):
        conf.evaluate(0.005, timestamp_us=i * 1_000_000, source_ip="172.16.0.9")
    late = conf.evaluate(0.005, timestamp_us=200 * 1_000_000, source_ip="172.16.0.9")
    assert late.is_anomaly is False
    assert late.source_hits_low == 1


def test_streaming_and_batch_are_bit_for_bit_identical():
    rng = np.random.default_rng(7)
    n = 150
    scores = rng.exponential(0.004, size=n)
    timestamps = np.cumsum(rng.integers(500_000, 3_000_000, size=n))
    srcs = rng.choice(["10.0.0.1", "10.0.0.2", "172.16.0.1"], size=n)
    dsts = rng.choice(["192.168.1.10", "192.168.1.20"], size=n)
    ports = rng.choice([21, 22, 80, 443], size=n)
    protos = np.full(n, 6, dtype=np.int16)

    cfg = TieredConfirmationConfig.from_calibration_scores(
        np.linspace(0.0001, 0.04, 1000),
        q_high=0.99,
        q_mid=0.90,
        q_low=0.70,
        mid_min_hits=3,
        low_min_hits=4,
    )
    c1 = CausalTieredAlarmConfirmer(cfg)
    stream_dec = []
    stream_tiers = []
    for i in range(n):
        res = c1.evaluate(
            float(scores[i]),
            timestamp_us=int(timestamps[i]),
            source_ip=str(srcs[i]),
            dst_ip=str(dsts[i]),
            dst_port=int(ports[i]),
            protocol=int(protos[i]),
        )
        stream_dec.append(res.is_anomaly)
        stream_tiers.append(res.tier)

    c2 = CausalTieredAlarmConfirmer(cfg)
    batch_out = c2.evaluate_batch(
        scores,
        timestamps_us=timestamps,
        source_ips=srcs,
        dst_ips=dsts,
        dst_ports=ports,
        protocols=protos,
    )
    assert np.array_equal(batch_out["decisions"], np.asarray(stream_dec, dtype=np.bool_))
    assert np.array_equal(batch_out["tiers"], np.asarray(stream_tiers, dtype="<U12"))


def test_calibrator_supports_custom_confidence_quantile_without_breaking_default_hash():
    scores = np.linspace(0.0, 1.0, 1001, dtype=np.float64)
    default_art = calibrate_initial_threshold(scores, model_id="m-1", quantile=0.999)
    q80_art = calibrate_initial_threshold(scores, model_id="m-1", quantile=0.999, confidence_quantile=0.80)

    assert "confidence_quantile" not in default_art
    assert default_art["confidence_threshold_q95"] == pytest.approx(0.95)
    assert q80_art["confidence_quantile"] == pytest.approx(0.80)
    assert q80_art["confidence_threshold_q95"] == pytest.approx(0.80)
    assert q80_art["threshold_id"] != default_art["threshold_id"]


def test_pipeline_integration_with_tiered_confirmer_and_burst_freeze(tmp_path):
    rng = np.random.default_rng(42)

    def _recs(count, seq_start, dur_mean=1000.0):
        out = []
        for i in range(count):
            row = {
                "Protocol": "6",
                "Flow Duration": float(max(10.0, dur_mean + rng.normal(0.0, 15.0))),
                "Total Fwd Packets": 10,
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
                    source_id="t.csv",
                    seq=seq_start + i,
                    event_time=None,
                    received_at=datetime(2026, 12, 25, tzinfo=timezone.utc),
                )
            )
        return out

    cfg = load_config()
    cfg["max_epochs"] = 8
    cfg["train_batch_size"] = 64
    cfg["threshold_quantile"] = 0.99
    cfg["drift_min_records"] = 32
    cfg["threshold_min_samples"] = 48
    cfg["threshold_window_size"] = 96
    cfg["replay_buffer_size"] = 128

    store_root = tmp_path / "artifacts"
    loaded = train_initial_bundle(
        _recs(120, 1),
        _recs(40, 201),
        _recs(80, 301),
        config=cfg,
        artifacts_root=store_root,
        bundle_id="bundle-tiered-test",
    )
    cal_mat, _, _ = loaded.transformer.transform_batch_matrix(_recs(80, 401))
    cal_scores = loaded.scorer.score_batch(cal_mat)
    tier_cfg = TieredConfirmationConfig.from_calibration_scores(
        cal_scores, q_high=0.99, q_mid=0.95, q_low=0.80, mid_min_hits=3, low_min_hits=4
    )
    confirmer = CausalTieredAlarmConfirmer(tier_cfg)

    pipe = AdaptiveModelPipeline(
        loaded_bundle=loaded,
        bundle_store=BundleStore(store_root),
        config=cfg,
        confidence_quantile=0.80,
        replay_mix_ratio=1.5,
        alarm_confirmer=confirmer,
        freeze_adaptation_on_confirmed_burst=True,
    )
    pipe.seed_replay_anchors(cal_mat)

    stream_recs = [*_recs(60, 1001, dur_mean=1000.0), *_recs(20, 1061, dur_mean=50000.0)]
    stream_mat, _, _ = loaded.transformer.transform_batch_matrix(stream_recs)
    n = stream_mat.shape[0]
    ts = np.arange(n, dtype=np.int64) * 1_000_000
    srcs = ["10.0.0.1"] * 60 + ["172.16.0.1"] * 20
    dsts = ["192.168.1.5"] * n
    ports = [22] * n
    protos = [6] * n

    out = pipe.process_matrix(
        stream_mat,
        batch_size=32,
        timestamps_us=ts,
        source_ips=srcs,
        dst_ips=dsts,
        dst_ports=ports,
        protocols=protos,
    )
    assert out["decisions"].shape == (n,)
    assert out["alarm_tiers"].shape == (n,)
    # Attack burst at end must be caught!
    assert int(out["decisions"][60:].sum()) >= 15


def test_tracked_base_bundle_loads_and_verifies_checksums():
    from pathlib import Path
    from experiments.runners.evaluate_tiered_m05 import (
        DEFAULT_BASE_BUNDLE_ID,
        DEFAULT_BASE_STORE,
    )

    assert DEFAULT_BASE_STORE.is_dir()
    loaded = BundleStore(DEFAULT_BASE_STORE).load_bundle(DEFAULT_BASE_BUNDLE_ID, device="cpu")
    assert loaded.model.input_dim == 18
    assert loaded.model.latent_dim == 8
    assert loaded.transformer.feature_profile == "connection_history_v1"
    assert loaded.transformer.numeric_transform == "log1p"
    assert loaded.decider.threshold == pytest.approx(0.0344195107, rel=1e-5)

