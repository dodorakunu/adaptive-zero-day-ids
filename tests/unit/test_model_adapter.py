from datetime import datetime, timezone

import numpy as np
import pytest
import torch

from src.adaptation.model_adapter import ModelAdapter
from src.adaptation.replay_buffer import ReplayBuffer
from src.adaptation.validator import CandidateValidator, ValidationPolicy
from src.application.static_pipeline import train_initial_bundle
from src.config_loader import load_config
from src.contracts import DriftEvent
from src.ingestion.feature_mapper import map_flow_record
from src.registry.bundle_store import BundleStore
from src.threshold.calibrator import calibrate_initial_threshold, create_fixed_carryover_threshold


def _make_records(count: int, seed: int, *, seq_start: int = 1, duration_mean: float = 1000.0):
    rng = np.random.default_rng(seed)
    records = []
    for offset in range(count):
        row = {
            "Protocol": "6" if offset % 3 else "17",
            "Flow Duration": float(max(10.0, duration_mean + rng.normal(0.0, 20.0))),
            "Total Fwd Packets": int(max(1, round(10 + rng.normal(0.0, 1.0)))),
            "Total Backward Packets": int(max(1, round(8 + rng.normal(0.0, 1.0)))),
            "Total Length of Fwd Packets": float(max(1.0, 600.0 + rng.normal(0.0, 15.0))),
            "Total Length of Bwd Packets": float(max(1.0, 450.0 + rng.normal(0.0, 12.0))),
            "Flow Packets/s": float(max(1.0, 18.0 + rng.normal(0.0, 0.5))),
            "Flow Bytes/s": float(max(1.0, 1050.0 + rng.normal(0.0, 25.0))),
            "Packet Length Mean": float(max(1.0, 65.0 + rng.normal(0.0, 2.0))),
            "Flow IAT Mean": float(max(1.0, 55.0 + rng.normal(0.0, 2.0))),
        }
        records.append(
            map_flow_record(
                row,
                source_id="Monday.csv",
                seq=seq_start + offset,
                event_time=None,
                received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
            )
        )
    return records


def _train_base_bundle(tmp_path):
    config = load_config()
    config["max_epochs"] = 15
    config["train_batch_size"] = 64
    config["threshold_quantile"] = 0.99
    config["adapt_lr"] = 0.005
    config["adapt_max_epochs"] = 8
    config["replay_buffer_size"] = 512

    train_records = _make_records(240, seed=10, seq_start=1)
    val_records = _make_records(80, seed=11, seq_start=1001)
    cal_records = _make_records(120, seed=12, seq_start=2001)

    artifacts_root = tmp_path / "artifacts"
    loaded = train_initial_bundle(
        train_records,
        val_records,
        cal_records,
        config=config,
        artifacts_root=artifacts_root,
        bundle_id="bundle-initial",
    )
    train_mat, _, _ = loaded.transformer.transform_batch_matrix(train_records)
    return BundleStore(artifacts_root), loaded, config, train_mat


def test_bundle_store_threshold_idempotency_and_history_deduplication(tmp_path):
    store, loaded, _, _ = _train_base_bundle(tmp_path)

    # Re-saving identical threshold metadata with a newer created_at should succeed idempotently.
    meta_copy = loaded.decider.to_dict()
    meta_copy["created_at"] = "2099-01-01T00:00:00+00:00"
    thr_id, _, _ = store.save_threshold(meta_copy)
    assert thr_id == loaded.decider.threshold_id

    # Fixed carryover threshold binds cleanly to a model_id.
    carryover = create_fixed_carryover_threshold(
        loaded.decider.to_dict(),
        model_id=loaded.bundle.model_id,
        valid_from_seq=500,
    )
    assert carryover["method"] == "fixed_carryover"
    assert carryover["threshold"] == loaded.decider.threshold
    assert carryover["valid_from_seq"] == 500
    saved_carry_id, _, _ = store.save_threshold(carryover)
    store.create_bundle(
        model_id=loaded.bundle.model_id,
        preprocessing_id=loaded.bundle.preprocessing_id,
        threshold_id=saved_carry_id,
        valid_from_seq=500,
        bundle_id="bundle-second",
    )

    store.activate_bundle("bundle-second")
    store.activate_bundle("bundle-initial")
    pointer = store._read_pointer()
    assert pointer["active_bundle_id"] == "bundle-initial"
    assert "bundle-initial" not in pointer["history"]
    assert pointer["history"] == ["bundle-second"]


def test_validator_rejects_poisoned_windows_and_catastrophic_forgetting(tmp_path):
    _, loaded, _, _ = _train_base_bundle(tmp_path)
    validator = CandidateValidator(ValidationPolicy(max_anomaly_ratio=0.05, min_confidence_ratio=0.80))

    d_anom = validator.validate_window(
        {"total_seen": 200, "anomaly_ratio": 0.25, "confidence_ratio": 0.70},
        accepted_vectors_count=140,
    )
    assert not d_anom.accepted and d_anom.reason == "high_anomaly_ratio"

    d_conf = validator.validate_window(
        {"total_seen": 200, "anomaly_ratio": 0.01, "confidence_ratio": 0.50},
        accepted_vectors_count=100,
    )
    assert not d_conf.accepted and d_conf.reason == "low_confidence_ratio"

    # Trivial <10% post-drift improvement rejected by hardened 0.90 default gate
    strict_validator = CandidateValidator(ValidationPolicy(max_post_drift_loss_ratio=0.90))
    d_trivial = strict_validator.validate_candidate(
        candidate_model=loaded.model,
        active_post_drift_scores=np.full(50, 0.100),
        candidate_post_drift_scores=np.full(50, 0.095),
        candidate_threshold=0.50,
    )
    assert not d_trivial.accepted and d_trivial.reason == "post_drift_loss_degraded"

    # Forgetting check: anchor loss doubled and anchor FPR exceeds 2%
    d_forget = validator.validate_candidate(
        candidate_model=loaded.model,
        active_post_drift_scores=np.full(50, 0.5),
        candidate_post_drift_scores=np.full(50, 0.2),
        candidate_threshold=0.05,
        active_anchor_scores=np.full(50, 0.01),
        candidate_anchor_scores=np.full(50, 0.10),
    )
    assert not d_forget.accepted and d_forget.reason == "catastrophic_forgetting_loss"


def test_model_adapter_activates_safe_benign_adaptation_and_rolls_back(tmp_path):
    store, loaded, config, train_mat = _train_base_bundle(tmp_path)

    replay = ReplayBuffer(
        capacity=256,
        input_dim=loaded.model.input_dim,
        preprocessing_id=loaded.bundle.preprocessing_id,
        seed=42,
    )
    replay.seed_anchor(train_mat, preprocessing_id=loaded.bundle.preprocessing_id)

    # Mild benign drift: shifted normal flow duration
    drifted_records = _make_records(180, seed=55, seq_start=5000, duration_mean=1350.0)
    drifted_mat, _, _ = loaded.transformer.transform_batch_matrix(drifted_records)

    adapter = ModelAdapter(
        bundle_store=store,
        config=config,
        policy=ValidationPolicy(
            max_anomaly_ratio=0.05,
            min_confidence_ratio=0.80,
            min_accepted_samples=64,
            max_post_drift_loss_ratio=1.0,
            max_anchor_loss_ratio=2.5,
            max_anchor_fpr=0.05,
        ),
    )

    drift_event = DriftEvent(
        drift_id="drift-001",
        bundle_id=loaded.bundle.bundle_id,
        seq_start=0,
        seq_end=4999,
        detector_params={"delta": 0.0001},
        statistics={},
        detected_at=datetime.now(timezone.utc),
    )

    # Snapshot original weights to confirm copy-on-write safety
    orig_weights = {k: v.detach().clone() for k, v in loaded.model.state_dict().items()}

    result = adapter.adapt(
        active_loaded=loaded,
        post_drift_vectors=drifted_mat,
        window_stats={"total_seen": 180, "anomaly_ratio": 0.01, "confidence_ratio": 0.95},
        replay_buffer=replay,
        valid_from_seq=5200,
        drift_event=drift_event,
    )

    # Original active model instance was never mutated in-place
    for key, tensor in orig_weights.items():
        assert torch.equal(tensor, loaded.model.state_dict()[key])

    assert result.activated
    assert result.event.status == "activated"
    assert result.event.drift_id == "drift-001"
    assert result.loaded_bundle is not None
    assert result.loaded_bundle.bundle.bundle_id != loaded.bundle.bundle_id
    assert result.loaded_bundle.bundle.valid_from_seq == 5200

    # Reload from fresh BundleStore verifies immutable disk persistence and SHA-256 checks
    reloaded = BundleStore(store.root).load_active_bundle(device="cpu")
    assert reloaded.bundle.bundle_id == result.loaded_bundle.bundle.bundle_id

    # Post-drift loss strictly improved and threshold moved smoothly within +/-10% and original bounds
    cand_check = result.event.validation_summary["candidate_check"]
    assert cand_check["candidate_post_drift_loss"] < cand_check["active_post_drift_loss"]
    new_thr = result.loaded_bundle.decider.threshold
    old_thr = loaded.decider.threshold
    assert old_thr * 0.90 - 1e-12 <= new_thr <= old_thr * 1.10 + 1e-12
    assert result.loaded_bundle.decider.initial_threshold == loaded.decider.initial_threshold
    assert result.loaded_bundle.decider.to_dict()["method"] == "recalibrated_ema_bounded"

    # Rollback restores bundle-initial cleanly
    rb = adapter.rollback(current_bundle_id=reloaded.bundle.bundle_id, reason="post_check_rollback")
    assert rb.activated
    assert rb.event.status == "rolled_back"
    assert BundleStore(store.root).load_active_bundle(device="cpu").bundle.bundle_id == "bundle-initial"


def test_model_adapter_rejects_poisoning_and_respects_disabled_switch(tmp_path):
    store, loaded, config, train_mat = _train_base_bundle(tmp_path)
    replay = ReplayBuffer(
        capacity=128,
        input_dim=loaded.model.input_dim,
        preprocessing_id=loaded.bundle.preprocessing_id,
    )
    replay.seed_anchor(train_mat, preprocessing_id=loaded.bundle.preprocessing_id)

    adapter = ModelAdapter(bundle_store=store, config=config)
    rejected = adapter.adapt(
        active_loaded=loaded,
        post_drift_vectors=train_mat[:100],
        window_stats={"total_seen": 200, "anomaly_ratio": 0.40, "confidence_ratio": 0.50},
        replay_buffer=replay,
        valid_from_seq=300,
    )
    assert not rejected.activated
    assert rejected.event.status == "rejected"
    assert rejected.event.validation_summary["reason"] == "high_anomaly_ratio"
    assert store.load_active_bundle().bundle.bundle_id == "bundle-initial"

    disabled_cfg = dict(config)
    disabled_cfg["model_adaptation"] = False
    disabled_adapter = ModelAdapter(bundle_store=store, config=disabled_cfg)
    skipped = disabled_adapter.adapt(
        active_loaded=loaded,
        post_drift_vectors=train_mat[:100],
        window_stats={"total_seen": 100, "anomaly_ratio": 0.0, "confidence_ratio": 1.0},
        replay_buffer=replay,
        valid_from_seq=300,
    )
    assert not skipped.activated
    assert skipped.event.status == "skipped"
    assert skipped.event.validation_summary["reason"] == "model_adaptation_disabled"


def test_model_adapter_supports_fixed_carryover_threshold_mode(tmp_path):
    store, loaded, config, train_mat = _train_base_bundle(tmp_path)
    config["adapt_lr"] = 0.001
    replay = ReplayBuffer(
        capacity=256,
        input_dim=loaded.model.input_dim,
        preprocessing_id=loaded.bundle.preprocessing_id,
    )
    replay.seed_anchor(train_mat, preprocessing_id=loaded.bundle.preprocessing_id)
    replay.add_batch(train_mat, preprocessing_id=loaded.bundle.preprocessing_id)

    # Mild realistic benign drift (+2 sigma on duration)
    drifted_records = _make_records(160, seed=77, seq_start=6000, duration_mean=1040.0)
    drifted_mat, _, _ = loaded.transformer.transform_batch_matrix(drifted_records)

    adapter = ModelAdapter(
        bundle_store=store,
        config=config,
        threshold_mode="fixed_carryover",
        policy=ValidationPolicy(max_anchor_loss_ratio=2.0, max_anchor_fpr=0.05),
    )
    res = adapter.adapt(
        active_loaded=loaded,
        post_drift_vectors=drifted_mat,
        window_stats={"total_seen": 160, "anomaly_ratio": 0.0, "confidence_ratio": 1.0},
        replay_buffer=replay,
        valid_from_seq=6200,
    )
    assert res.activated, res.event.validation_summary
    assert res.loaded_bundle is not None
    assert res.loaded_bundle.decider.threshold == loaded.decider.threshold
    assert res.loaded_bundle.decider.to_dict()["method"] == "fixed_carryover"
    assert res.loaded_bundle.decider.model_id == res.loaded_bundle.bundle.model_id
