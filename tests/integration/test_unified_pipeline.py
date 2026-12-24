from datetime import datetime, timezone

import numpy as np

from src.application.static_pipeline import train_initial_bundle
from src.application.unified_pipeline import UnifiedIDSPipeline
from src.config_loader import load_config
from src.ingestion.feature_mapper import map_flow_record
from src.registry.bundle_store import BundleStore
from src.repository import SQLiteRepository
from src.ui import DashboardService


def _make_normal(count: int, seed: int, seq_start: int = 1):
    rng = np.random.default_rng(seed)
    return [
        map_flow_record(
            {
                "Protocol": "6" if i % 2 == 0 else "17",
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
            source_id="stream.csv",
            seq=seq_start + i,
            event_time=None,
            received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
        )
        for i in range(count)
    ]


def _make_attack(seq: int):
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
        source_id="stream.csv",
        seq=seq,
        event_time=None,
        received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
    )


def test_unified_pipeline_record_isolation_and_matrix_flow_to_dashboard(tmp_path):
    config = load_config()
    config["max_epochs"] = 12
    config["train_batch_size"] = 64
    config["threshold_quantile"] = 0.99

    artifacts_root = tmp_path / "artifacts"
    loaded = train_initial_bundle(
        _make_normal(200, seed=11, seq_start=1),
        _make_normal(60, seed=12, seq_start=1001),
        _make_normal(100, seed=13, seq_start=2001),
        config=config,
        artifacts_root=artifacts_root,
        bundle_id="bundle-unified",
    )
    store = BundleStore(artifacts_root)
    db_path = tmp_path / "unified.sqlite3"

    invalid_rec = map_flow_record(
        {
            "Protocol": "6",
            "Flow Duration": -50.0,
            "Total Fwd Packets": 1,
            "Total Backward Packets": 1,
            "Total Length of Fwd Packets": 10.0,
            "Total Length of Bwd Packets": 10.0,
            "Flow Packets/s": 1.0,
            "Flow Bytes/s": 10.0,
            "Packet Length Mean": 10.0,
            "Flow IAT Mean": 1.0,
        },
        source_id="stream.csv",
        seq=999,
        event_time=None,
        received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
    )

    with SQLiteRepository(db_path) as repo:
        # 1. Record-level streaming with M02 error isolation
        u1 = UnifiedIDSPipeline(
            bundle_store=store,
            repository=repo,
            config=config,
            run_id="run-records",
        )
        s1 = u1.process_records([*_make_normal(15, seed=20, seq_start=1), invalid_rec, _make_attack(500)])
        assert s1["error_count"] == 1
        assert s1["repository"]["total_detections"] == 16
        assert s1["repository"]["anomaly_count"] >= 1
        assert s1["repository"]["explanation_count"] == s1["repository"]["anomaly_count"]

        # 2. Causal micro-batch matrix streaming with capped explanations
        u2 = UnifiedIDSPipeline(
            bundle_store=store,
            repository=repo,
            config=config,
            run_id="run-matrix",
        )
        recs = [*_make_normal(30, seed=21, seq_start=1), *[_make_attack(600 + i) for i in range(6)]]
        mat, valid, errs = loaded.transformer.transform_batch_matrix(recs)
        assert not errs
        s2 = u2.process_matrix(
            mat,
            start_seq=0,
            batch_size=16,
            record_ids=[r.record_id for r in valid],
            max_explanations=3,
        )
        assert s2["repository"]["total_detections"] == 36
        assert s2["repository"]["anomaly_count"] >= 6
        assert s2["repository"]["explanation_count"] == 3

    service = DashboardService(db_path=db_path, artifacts_root=artifacts_root)
    assert len(service.list_runs()) == 2
