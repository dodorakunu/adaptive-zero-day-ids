from datetime import datetime, timezone
import json

import numpy as np

from src.adaptation.validator import ValidationPolicy
from src.application.adaptive_model_pipeline import AdaptiveModelPipeline
from src.application.static_pipeline import train_initial_bundle
from src.config_loader import load_config
from src.contracts import DriftEvent, ExperimentRun
from src.explainability import IntegratedGradientsExplainer
from src.ingestion.feature_mapper import map_flow_record
from src.registry.bundle_store import BundleStore
from src.repository import SQLiteRepository, export_detections_csv, export_run_json


class _OneShotDrift:
    def __init__(self, seq: int) -> None:
        self._seq = seq

    def update(self, score: float, *, seq: int) -> DriftEvent | None:
        if seq == self._seq:
            return DriftEvent(
                drift_id=f"drift-{seq}",
                bundle_id="bundle-init",
                seq_start=0,
                seq_end=seq,
                detector_params={"stub": True},
                statistics={"score": score},
                detected_at=datetime.now(timezone.utc),
            )
        return None


def _make_normal(count: int, seed: int, *, seq_start: int, duration_mean: float = 1000.0):
    rng = np.random.default_rng(seed)
    records = []
    for offset in range(count):
        row = {
            "Protocol": "6" if offset % 3 else "17",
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


def test_full_pipeline_with_m05_adaptation_m07_xai_and_m08_sqlite(tmp_path):
    config = load_config()
    config["max_epochs"] = 15
    config["train_batch_size"] = 64
    config["threshold_quantile"] = 0.99
    config["adapt_lr"] = 0.001
    config["adapt_max_epochs"] = 6
    config["replay_buffer_size"] = 256
    config["ig_steps"] = 32
    config["xai_enabled"] = True

    train_recs = _make_normal(220, seed=1, seq_start=1)
    val_recs = _make_normal(60, seed=2, seq_start=1001)
    cal_recs = _make_normal(100, seed=3, seq_start=2001)

    artifacts_root = tmp_path / "artifacts"
    loaded = train_initial_bundle(
        train_recs,
        val_recs,
        cal_recs,
        config=config,
        artifacts_root=artifacts_root,
        bundle_id="bundle-init",
    )
    store = BundleStore(artifacts_root)
    train_mat, _, _ = loaded.transformer.transform_batch_matrix(train_recs)

    run_id = "run-full-m01-m10"
    pipeline = AdaptiveModelPipeline(
        loaded_bundle=loaded,
        bundle_store=store,
        config=config,
        run_id=run_id,
        drift_detector=_OneShotDrift(seq=25),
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

    stream = [
        *_make_normal(26, seed=10, seq_start=0, duration_mean=1000.0),
        *_make_normal(90, seed=11, seq_start=26, duration_mean=1018.0),
        *_make_attacks(5, seq_start=116),
    ]

    db_path = tmp_path / "telemetry.sqlite3"
    with SQLiteRepository(db_path) as repo:
        repo.save_run(
            ExperimentRun(
                run_id=run_id,
                data_manifest={"synthetic": True},
                config_hash="cfg-test",
                seed=42,
                environment={"device": "cpu"},
                metrics={},
            ),
            bundle_id=loaded.bundle.bundle_id,
        )

        explainer = IntegratedGradientsExplainer.from_loaded_bundle(pipeline.active_loaded, config)
        detections_buf = []

        for seq, rec in enumerate(stream):
            fvec = pipeline.active_loaded.transformer.transform_record(rec)
            out = pipeline.process_feature_vector(fvec, seq=seq)
            det = out["detection"]
            detections_buf.append(det)

            if out["drift_event"] is not None:
                repo.save_drift_event(out["drift_event"], run_id=run_id)

            if out["update_event"] is not None:
                repo.save_update_event(out["update_event"], run_id=run_id)
                if out["update_event"].status == "activated":
                    explainer = IntegratedGradientsExplainer.from_loaded_bundle(
                        pipeline.active_loaded, config
                    )

            if det.decision == "anomaly":
                explanation = explainer.explain(fvec, result_id=det.result_id, fail_safe=True)
                repo.save_explanation(explanation)

        repo.save_detections(detections_buf)

        # Verify persisted telemetry & safe exports
        summary = repo.run_summary(run_id)
        assert summary["total_detections"] == len(stream)
        assert summary["anomaly_count"] >= 5
        assert summary["drift_count"] == 1
        assert summary["updates_by_status"].get("activated") == 1
        assert summary["explanation_count"] == summary["anomaly_count"]

        csv_out = tmp_path / "anomalies.csv"
        json_out = tmp_path / "run_export.json"
        exported_rows = export_detections_csv(repo, csv_out, run_id=run_id, decision="anomaly")
        assert exported_rows == summary["anomaly_count"]

        export_run_json(repo, json_out, run_id=run_id, anomalies_only=True)
        exported = json.loads(json_out.read_text(encoding="utf-8"))
        assert len(exported["explanations"]) == summary["anomaly_count"]
        assert all(exp["status"] == "completed" for exp in exported["explanations"])
        # Post-adaptation attack explanations must carry the newly activated model_id
        assert exported["explanations"][-1]["model_id"] == pipeline.active_loaded.bundle.model_id
