"""End-to-end resilience, fault isolation, and integrity scenarios (QA-01, QA-05)."""

import csv
from datetime import datetime, timezone
import json

import numpy as np
import pytest

from src.application.static_pipeline import train_initial_bundle
from src.application.unified_pipeline import UnifiedIDSPipeline
from src.config_loader import load_config
from src.contracts import FeatureVector, TrafficRecord
from src.explainability import IntegratedGradientsExplainer
from src.ingestion.feature_mapper import map_flow_record
from src.registry.bundle_store import BundleStore
from src.repository import SQLiteRepository, export_detections_csv
from src.threshold.calibrator import create_fixed_carryover_threshold


def _normal_records(count: int, seed: int, *, seq_start: int = 1, source_id: str = "Monday.csv"):
    rng = np.random.default_rng(seed)
    return [
        map_flow_record(
            {
                "Protocol": "6" if i % 3 else "17",
                "Flow Duration": float(max(10.0, 1000.0 + rng.normal(0.0, 15.0))),
                "Total Fwd Packets": int(max(1, round(10 + rng.normal(0.0, 1.0)))),
                "Total Backward Packets": int(max(1, round(8 + rng.normal(0.0, 1.0)))),
                "Total Length of Fwd Packets": float(max(1.0, 600.0 + rng.normal(0.0, 12.0))),
                "Total Length of Bwd Packets": float(max(1.0, 450.0 + rng.normal(0.0, 10.0))),
                "Flow Packets/s": float(max(1.0, 18.0 + rng.normal(0.0, 0.4))),
                "Flow Bytes/s": float(max(1.0, 1050.0 + rng.normal(0.0, 20.0))),
                "Packet Length Mean": float(max(1.0, 65.0 + rng.normal(0.0, 1.5))),
                "Flow IAT Mean": float(max(1.0, 55.0 + rng.normal(0.0, 1.5))),
            },
            source_id=source_id,
            seq=seq_start + i,
            event_time=None,
            received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
        )
        for i in range(count)
    ]


def _attack_record(seq: int, *, source_id: str = "Tuesday.csv") -> TrafficRecord:
    return map_flow_record(
        {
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
        },
        source_id=source_id,
        seq=seq,
        event_time=None,
        received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
    )


def _train_base(tmp_path):
    config = load_config()
    config["max_epochs"] = 12
    config["train_batch_size"] = 64
    config["threshold_quantile"] = 0.99
    artifacts_root = tmp_path / "artifacts"
    loaded = train_initial_bundle(
        _normal_records(200, seed=1, seq_start=1),
        _normal_records(60, seed=2, seq_start=1001),
        _normal_records(100, seed=3, seq_start=2001),
        config=config,
        artifacts_root=artifacts_root,
        bundle_id="bundle-v1",
    )
    return BundleStore(artifacts_root), loaded, config


def test_scenario_qa01_fault_isolation_and_xai_failsafe(tmp_path):
    """Malformed records and XAI failures must never halt detection or corrupt persistence."""
    store, loaded, config = _train_base(tmp_path)
    db_path = tmp_path / "qa01.sqlite3"

    corrupted_neg_duration = map_flow_record(
        {
            "Protocol": "6",
            "Flow Duration": -100.0,
            "Total Fwd Packets": 1,
            "Total Backward Packets": 1,
            "Total Length of Fwd Packets": 10.0,
            "Total Length of Bwd Packets": 10.0,
            "Flow Packets/s": 1.0,
            "Flow Bytes/s": 10.0,
            "Packet Length Mean": 10.0,
            "Flow IAT Mean": 1.0,
        },
        source_id="bad.csv",
        seq=1,
        event_time=None,
        received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
    )
    corrupted_schema = TrafficRecord(
        record_id="bad.csv:2",
        source_id="bad.csv",
        seq=2,
        event_time=None,
        received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
        raw_features={},
        schema_version="unknown-v99",
    )

    stream = [
        *_normal_records(10, seed=50, seq_start=1),
        corrupted_neg_duration,
        _attack_record(101),
        corrupted_schema,
        *_normal_records(10, seed=51, seq_start=11),
        _attack_record(102),
    ]

    with SQLiteRepository(db_path) as repo:
        unified = UnifiedIDSPipeline(
            bundle_store=store,
            repository=repo,
            config=config,
            run_id="run-qa01",
        )
        summary = unified.process_records(stream)
        assert summary["error_count"] == 2
        assert summary["repository"]["total_detections"] == 22
        assert summary["repository"]["anomaly_count"] >= 2
        assert summary["repository"]["explanation_count"] == summary["repository"]["anomaly_count"]

        # XAI fail-safe isolation on corrupted NaN feature vector
        explainer = IntegratedGradientsExplainer.from_loaded_bundle(loaded, config)
        bad_vec = FeatureVector(
            record_id="bad:xai",
            preprocessing_id=loaded.transformer.preprocessing_id,
            feature_names=loaded.transformer.feature_names,
            feature_values=np.full(loaded.model.input_dim, np.nan, dtype=np.float32),
        )
        failed_exp = explainer.explain(bad_vec, result_id="res-xai-bad", fail_safe=True)
        assert failed_exp.status == "failed"
        assert failed_exp.contributions == {}
        repo.save_explanation(failed_exp)
        assert repo.get_explanation(failed_exp.explanation_id) == failed_exp


def test_scenario_qa05_tamper_detection_fallback_and_restart_export_safety(tmp_path):
    """Corrupted active bundle fails SHA-256 check, auto-falls back, and WAL + CSV stay intact."""
    store, loaded, config = _train_base(tmp_path)

    # Activate a second valid bundle so bundle-v1 sits in history
    carry = create_fixed_carryover_threshold(
        loaded.decider.to_dict(), model_id=loaded.bundle.model_id, valid_from_seq=0
    )
    thr2_id, _, _ = store.save_threshold(carry)
    model2_id, _, _, _ = store.save_model(
        loaded.model,
        preprocessing_id=loaded.bundle.preprocessing_id,
        hyperparameters={"seed": 42},
        training_summary={"best_epoch": 1},
        model_id="model-v2",
    )
    carry_v2 = create_fixed_carryover_threshold(
        loaded.decider.to_dict(), model_id=model2_id, valid_from_seq=0
    )
    thr2_v2_id, _, _ = store.save_threshold(carry_v2)
    store.create_bundle(
        model_id=model2_id,
        preprocessing_id=loaded.bundle.preprocessing_id,
        threshold_id=thr2_v2_id,
        valid_from_seq=0,
        bundle_id="bundle-v2",
    )
    store.activate_bundle("bundle-v2")

    # Tamper with active bundle-v2 weights on disk
    tampered_weights = store.models_dir / model2_id / "weights.npz"
    tampered_weights.write_bytes(b"CORRUPTED_WEIGHTS_PAYLOAD")

    fresh_store = BundleStore(store.root)
    with pytest.raises(ValueError, match="SHA-256 integrity check failed"):
        fresh_store.load_active_bundle(device="cpu", fallback_to_previous=False)

    recovered = fresh_store.load_active_bundle(device="cpu", fallback_to_previous=True)
    assert recovered.bundle.bundle_id == "bundle-v1"

    # Restart persistence + formula-injection neutralization on CSV export
    db_path = tmp_path / "qa05_wal.sqlite3"
    formula_attack = _attack_record(777, source_id="=HYPERLINK(\"http://bad\")")
    with SQLiteRepository(db_path) as repo:
        assert repo.journal_mode == "wal"
        unified = UnifiedIDSPipeline(
            bundle_store=fresh_store,
            repository=repo,
            config=config,
            run_id="run-qa05",
            bundle_id="bundle-v1",
        )
        unified.process_records([*_normal_records(5, seed=80, seq_start=1), formula_attack])

    # Reopen cold after restart and export safely
    with SQLiteRepository(db_path) as reopened:
        assert reopened.run_summary("run-qa05")["total_detections"] == 6
        csv_path = tmp_path / "safe_anomalies.csv"
        exported_count = export_detections_csv(reopened, csv_path, run_id="run-qa05", decision="anomaly")
        assert exported_count >= 1
        with csv_path.open("r", encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        formula_rows = [r for r in rows if "HYPERLINK" in r["record_id"]]
        assert len(formula_rows) == 1
        assert formula_rows[0]["record_id"].startswith("'=")
