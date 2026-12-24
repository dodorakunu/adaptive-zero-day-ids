from datetime import datetime, timezone

import numpy as np

from src.adaptation.validator import ValidationPolicy
from src.application.adaptive_model_pipeline import AdaptiveModelPipeline
from src.application.static_pipeline import train_initial_bundle
from src.config_loader import load_config
from src.contracts import DriftEvent
from src.ingestion.feature_mapper import map_flow_record
from src.registry.bundle_store import BundleStore


class _ScriptedDriftDetector:
    """Deterministic drift stub firing at explicit sequence indices for integration testing."""

    def __init__(self, trigger_seqs: set[int]) -> None:
        self._trigger_seqs = set(trigger_seqs)

    def update(self, score: float, *, seq: int) -> DriftEvent | None:
        if seq in self._trigger_seqs:
            return DriftEvent(
                drift_id=f"drift-seq-{seq}",
                bundle_id="bundle-initial",
                seq_start=max(0, seq - 100),
                seq_end=seq,
                detector_params={"stub": True},
                statistics={"trigger_score": score},
                detected_at=datetime.now(timezone.utc),
            )
        return None


def _make_normal(count: int, seed: int, *, seq_start: int, duration_mean: float = 1000.0):
    rng = np.random.default_rng(seed)
    records = []
    for offset in range(count):
        row = {
            "Protocol": "6" if offset % 4 else "17",
            "Flow Duration": float(max(10.0, duration_mean + rng.normal(0.0, 15.0))),
            "Total Fwd Packets": int(max(1, round(10 + rng.normal(0.0, 1.0)))),
            "Total Backward Packets": int(max(1, round(8 + rng.normal(0.0, 1.0)))),
            "Total Length of Fwd Packets": float(max(1.0, 600.0 + rng.normal(0.0, 12.0))),
            "Total Length of Bwd Packets": float(max(1.0, 450.0 + rng.normal(0.0, 10.0))),
            "Flow Packets/s": float(max(1.0, 18.0 + rng.normal(0.0, 0.4))),
            "Flow Bytes/s": float(max(1.0, 1050.0 + rng.normal(0.0, 20.0))),
            "Packet Length Mean": float(max(1.0, 65.0 + rng.normal(0.0, 1.5))),
            "Flow IAT Mean": float(max(1.0, 55.0 + rng.normal(0.0, 1.5))),
        }
        records.append(
            map_flow_record(
                row,
                source_id="stream.csv",
                seq=seq_start + offset,
                event_time=None,
                received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
            )
        )
    return records


def _make_attacks(count: int, *, seq_start: int):
    records = []
    for offset in range(count):
        row = {
            "Protocol": "1",
            "Flow Duration": 50_000.0,
            "Total Fwd Packets": 500,
            "Total Backward Packets": 0,
            "Total Length of Fwd Packets": 90_000.0,
            "Total Length of Bwd Packets": 0.0,
            "Flow Packets/s": 10_000.0,
            "Flow Bytes/s": 500_000.0,
            "Packet Length Mean": 1400.0,
            "Flow IAT Mean": 0.5,
        }
        records.append(
            map_flow_record(
                row,
                source_id="stream.csv",
                seq=seq_start + offset,
                event_time=None,
                received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
            )
        )
    return records


def test_adaptive_model_pipeline_end_to_end_drift_adapt_and_poison_defense(tmp_path):
    config = load_config()
    config["max_epochs"] = 18
    config["train_batch_size"] = 64
    config["threshold_quantile"] = 0.99
    config["adapt_lr"] = 0.001
    config["adapt_max_epochs"] = 8
    config["replay_buffer_size"] = 512

    train_recs = _make_normal(240, seed=1, seq_start=1)
    val_recs = _make_normal(80, seed=2, seq_start=1001)
    cal_recs = _make_normal(120, seed=3, seq_start=2001)

    artifacts_root = tmp_path / "artifacts"
    loaded = train_initial_bundle(
        train_recs,
        val_recs,
        cal_recs,
        config=config,
        artifacts_root=artifacts_root,
        bundle_id="bundle-initial",
    )
    store = BundleStore(artifacts_root)
    train_mat, _, _ = loaded.transformer.transform_batch_matrix(train_recs)

    # Trigger drift at seq=40 (benign shift follows)
    pipeline = AdaptiveModelPipeline(
        loaded_bundle=loaded,
        bundle_store=store,
        config=config,
        run_id="run-e2e-m05",
        drift_detector=_ScriptedDriftDetector({40}),
        policy=ValidationPolicy(
            max_anomaly_ratio=0.10,
            min_confidence_ratio=0.70,
            min_accepted_samples=64,
            max_post_drift_loss_ratio=1.0,
            max_anchor_loss_ratio=3.0,
            max_anchor_fpr=0.10,
        ),
        min_post_drift_samples=120,
        adaptation_cooldown_records=0,
    )
    pipeline.seed_replay_anchors(train_mat)

    # Phase 1: 41 normal Regime A records (drift fires at seq=40)
    regime_a = _make_normal(41, seed=20, seq_start=0, duration_mean=1000.0)
    # Phase 2: 120 mildly shifted benign Regime B records (+1.2 sigma, stays high-confidence normal)
    regime_b = _make_normal(120, seed=21, seq_start=41, duration_mean=1018.0)
    # Phase 3: 15 extreme zero-day attack records after adaptation
    attacks = _make_attacks(15, seq_start=161)

    update_events = []
    attack_decisions = []

    for seq, rec in enumerate([*regime_a, *regime_b, *attacks]):
        out = pipeline.process_record(rec, seq=seq)
        if out["update_event"] is not None:
            update_events.append(out["update_event"])
        if seq >= 161:
            attack_decisions.append(out["detection"].decision)

    assert pipeline.total_drifts == 1
    assert len(update_events) == 1
    assert update_events[0].status == "activated", update_events[0].validation_summary
    assert pipeline.total_activations == 1
    assert pipeline.active_loaded.bundle.bundle_id != "bundle-initial"
    assert all(decision == "anomaly" for decision in attack_decisions)

    # Now inject a second drift followed by an attack burst -> must REJECT poisoning
    active_before_attack_drift = pipeline.active_loaded.bundle.bundle_id
    pipeline.detector = _ScriptedDriftDetector({176})
    burst_trigger = _make_normal(1, seed=99, seq_start=176, duration_mean=1030.0)
    attack_burst = _make_attacks(120, seq_start=177)

    poison_events = []
    for offset, rec in enumerate([*burst_trigger, *attack_burst]):
        out = pipeline.process_record(rec, seq=176 + offset)
        if out["update_event"] is not None:
            poison_events.append(out["update_event"])

    assert len(poison_events) == 1
    assert poison_events[0].status == "rejected"
    assert poison_events[0].validation_summary["reason"] == "high_anomaly_ratio"
    assert pipeline.active_loaded.bundle.bundle_id == active_before_attack_drift

    # Rollback reverts to bundle-initial cleanly
    rb = pipeline.rollback(reason="integration_test_rollback")
    assert rb.event.status == "rolled_back"
    assert pipeline.active_loaded.bundle.bundle_id == "bundle-initial"
    assert pipeline.total_rollbacks == 1


def test_process_matrix_matches_single_vector_streaming_across_mid_batch_activation(tmp_path):
    """Verify causal micro-batching yields identical scores, decisions, and transitions as 1-by-1."""
    config = load_config()
    config["max_epochs"] = 12
    config["train_batch_size"] = 64
    config["threshold_quantile"] = 0.99
    config["adapt_lr"] = 0.001
    config["adapt_max_epochs"] = 5
    config["replay_buffer_size"] = 256

    train_recs = _make_normal(200, seed=101, seq_start=1)
    val_recs = _make_normal(60, seed=102, seq_start=1001)
    cal_recs = _make_normal(100, seed=103, seq_start=2001)

    root_single = tmp_path / "single"
    root_batch = tmp_path / "batch"
    loaded_single = train_initial_bundle(
        train_recs, val_recs, cal_recs, config=config, artifacts_root=root_single, bundle_id="bundle-init"
    )
    loaded_batch = train_initial_bundle(
        train_recs, val_recs, cal_recs, config=config, artifacts_root=root_batch, bundle_id="bundle-init"
    )
    train_mat, _, _ = loaded_single.transformer.transform_batch_matrix(train_recs)

    stream_recs = [
        *_make_normal(25, seed=201, seq_start=0, duration_mean=1000.0),
        *_make_normal(100, seed=202, seq_start=25, duration_mean=1018.0),
        *_make_attacks(10, seq_start=125),
    ]
    stream_mat, _, _ = loaded_single.transformer.transform_batch_matrix(stream_recs)

    policy = ValidationPolicy(
        max_anomaly_ratio=0.10,
        min_confidence_ratio=0.70,
        min_accepted_samples=64,
        max_post_drift_loss_ratio=1.0,
        max_anchor_loss_ratio=3.0,
        max_anchor_fpr=0.10,
    )

    p_single = AdaptiveModelPipeline(
        loaded_bundle=loaded_single,
        bundle_store=BundleStore(root_single),
        config=config,
        run_id="run-single",
        drift_detector=_ScriptedDriftDetector({20}),
        policy=policy,
        min_post_drift_samples=90,
    )
    p_batch = AdaptiveModelPipeline(
        loaded_bundle=loaded_batch,
        bundle_store=BundleStore(root_batch),
        config=config,
        run_id="run-batch",
        drift_detector=_ScriptedDriftDetector({20}),
        policy=policy,
        min_post_drift_samples=90,
    )
    p_single.seed_replay_anchors(train_mat)
    p_batch.seed_replay_anchors(train_mat)

    single_scores = []
    single_decisions = []
    single_updates = []
    for seq in range(len(stream_mat)):
        out = p_single.process_vector(stream_mat[seq], seq=seq, record_id=f"seq:{seq}")
        single_scores.append(out["detection"].score)
        single_decisions.append(out["detection"].decision == "anomaly")
        if out["update_event"] is not None:
            single_updates.append(out["update_event"].status)

    # Use batch_size=32 so activation at seq=110 falls right in the middle of a micro-batch!
    batch_out = p_batch.process_matrix(stream_mat, start_seq=0, batch_size=32)

    assert p_single.total_activations == 1
    assert p_batch.total_activations == 1
    assert [ev.status for ev in batch_out["update_events"]] == single_updates
    np.testing.assert_allclose(batch_out["scores"], np.asarray(single_scores), rtol=1e-5, atol=1e-6)
    assert batch_out["decisions"].tolist() == single_decisions


def test_adaptation_cooldown_suppresses_rapid_retriggering(tmp_path):
    """Verify cooldown blocks repeated adaptations right after a fresh model activation."""
    config = load_config()
    config["max_epochs"] = 12
    config["train_batch_size"] = 64
    config["threshold_quantile"] = 0.99
    config["adapt_lr"] = 0.001
    config["adapt_max_epochs"] = 5
    config["replay_buffer_size"] = 256

    train_recs = _make_normal(200, seed=301, seq_start=1)
    val_recs = _make_normal(60, seed=302, seq_start=1001)
    cal_recs = _make_normal(100, seed=303, seq_start=2001)
    root = tmp_path / "cooldown_artifacts"
    loaded = train_initial_bundle(
        train_recs, val_recs, cal_recs, config=config, artifacts_root=root, bundle_id="bundle-init"
    )
    train_mat, _, _ = loaded.transformer.transform_batch_matrix(train_recs)

    pipeline = AdaptiveModelPipeline(
        loaded_bundle=loaded,
        bundle_store=BundleStore(root),
        config=config,
        run_id="run-cooldown",
        drift_detector=_ScriptedDriftDetector({10}),
        policy=ValidationPolicy(
            max_anomaly_ratio=0.10,
            min_confidence_ratio=0.70,
            min_accepted_samples=64,
            max_post_drift_loss_ratio=1.0,
            max_anchor_loss_ratio=3.0,
            max_anchor_fpr=0.10,
        ),
        min_post_drift_samples=90,
        adaptation_cooldown_records=500,
    )
    pipeline.seed_replay_anchors(train_mat)

    stream = _make_normal(120, seed=304, seq_start=0, duration_mean=1018.0)
    stream_mat, _, _ = loaded.transformer.transform_batch_matrix(stream)
    out1 = pipeline.process_matrix(stream_mat, start_seq=0, batch_size=32)
    assert pipeline.total_activations == 1
    assert pipeline.cooldown_until_seq > 120

    # Inject a second drift while still inside the 500-record cooldown window -> must be skipped
    pipeline.detector = _ScriptedDriftDetector({130})
    stream2 = _make_normal(110, seed=305, seq_start=120, duration_mean=1018.0)
    stream2_mat, _, _ = loaded.transformer.transform_batch_matrix(stream2)
    out2 = pipeline.process_matrix(stream2_mat, start_seq=120, batch_size=32)
    assert pipeline.total_activations == 1
    assert pipeline.total_cooldown_skips == 1
    assert out2["update_events"] == []
