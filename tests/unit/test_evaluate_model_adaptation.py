from datetime import datetime, timezone

import numpy as np

from experiments.runners.evaluate_model_adaptation import (
    ALLOWED_SPLITS,
    compute_stream_metrics,
    evaluate_adaptation_modes,
)
from src.adaptation.validator import ValidationPolicy
from src.application.static_pipeline import train_initial_bundle
from src.config_loader import load_config
from src.ingestion.feature_mapper import map_flow_record


def _make_rows(count: int, seed: int, *, seq_start: int, duration_mean: float = 1000.0):
    rng = np.random.default_rng(seed)
    records = []
    for offset in range(count):
        row = {
            "Protocol": "6",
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
                source_id="test.csv",
                seq=seq_start + offset,
                event_time=None,
                received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
            )
        )
    return records


def test_runner_enforces_sdd_9_1_sealed_splits():
    assert "final_test" not in ALLOWED_SPLITS
    assert "adaptation_stream" not in ALLOWED_SPLITS


def test_compute_stream_metrics_handles_benign_only_and_mixed_streams():
    benign_only = compute_stream_metrics(
        ["BENIGN", "BENIGN", "BENIGN", "BENIGN"],
        np.array([0.01, 0.02, 0.03, 0.50]),
        np.array([False, False, False, True]),
    )
    assert benign_only["false_positive_rate"] == 0.25
    assert benign_only["roc_auc"] is None
    assert benign_only["attack_type_results"] == {}

    mixed = compute_stream_metrics(
        ["BENIGN", "BENIGN", "FTP-PATATOR", "SSH-PATATOR"],
        np.array([0.01, 0.02, 0.80, 0.05]),
        np.array([False, False, True, False]),
    )
    assert mixed["false_positive_rate"] == 0.0
    assert mixed["recall"] == 0.5
    assert mixed["roc_auc"] == 1.0
    assert mixed["attack_type_results"]["FTP-PATATOR"]["detection_rate"] == 1.0
    assert mixed["attack_type_results"]["SSH-PATATOR"]["detection_rate"] == 0.0


def test_evaluate_adaptation_modes_runs_all_three_modes_isolated(tmp_path):
    config = load_config()
    config["max_epochs"] = 10
    config["train_batch_size"] = 64
    config["threshold_quantile"] = 0.99
    config["drift_min_records"] = 32
    config["threshold_min_samples"] = 64
    config["threshold_window_size"] = 128
    config["replay_buffer_size"] = 256
    config["adapt_max_epochs"] = 3

    train_recs = _make_rows(150, seed=1, seq_start=1)
    val_recs = _make_rows(50, seed=2, seq_start=501)
    cal_recs = _make_rows(80, seed=3, seq_start=1001)
    prev_recs = _make_rows(80, seed=4, seq_start=2001)
    ref_norm = _make_rows(100, seed=5, seq_start=3001, duration_mean=1015.0)
    ref_atk = _make_rows(20, seed=6, seq_start=4001, duration_mean=50000.0)

    artifacts_root = tmp_path / "artifacts"
    loaded = train_initial_bundle(
        train_recs,
        val_recs,
        cal_recs,
        config=config,
        artifacts_root=artifacts_root,
        bundle_id="bundle-base",
    )
    cal_mat, _, _ = loaded.transformer.transform_batch_matrix(cal_recs)
    prev_mat, _, _ = loaded.transformer.transform_batch_matrix(prev_recs)
    ref_mat, _, _ = loaded.transformer.transform_batch_matrix([*ref_norm, *ref_atk])
    ref_labels = ["BENIGN"] * len(ref_norm) + ["FTP-PATATOR"] * len(ref_atk)

    out = evaluate_adaptation_modes(
        base_store_root=artifacts_root,
        base_bundle_id="bundle-base",
        config=config,
        anchor_matrix=cal_mat,
        prev_matrix=prev_mat,
        prev_labels=["BENIGN"] * len(prev_recs),
        ref_matrix=ref_mat,
        ref_labels=ref_labels,
        policy=ValidationPolicy(min_accepted_samples=32),
        batch_size=32,
    )

    assert set(out["modes"].keys()) == {
        "static",
        "adaptive_recalibrated",
        "adaptive_fixed_carryover",
    }
    for mode_data in out["modes"].values():
        assert "previous_distribution_test" in mode_data
        assert "reference_validation" in mode_data
        assert "post_adaptation_previous_dist_fpr" in mode_data["reference_validation"]
    assert out["modes"]["static"]["reference_validation"]["activations"] == 0
