from datetime import datetime, timezone
import json
from pathlib import Path
import py_compile

import numpy as np

from src.application.static_pipeline import train_initial_bundle
from src.application.unified_pipeline import UnifiedIDSPipeline
from src.config_loader import load_config
from src.ingestion.feature_mapper import map_flow_record
from src.registry.bundle_store import BundleStore
from src.repository import SQLiteRepository
from src.threshold.calibrator import create_fixed_carryover_threshold
from src.ui import DashboardService


def _make_normal(count: int, seed: int, seq_start: int = 1):
    rng = np.random.default_rng(seed)
    records = []
    for offset in range(count):
        row = {
            "Protocol": "6" if offset % 3 else "17",
            "Flow Duration": float(max(10.0, 1000.0 + rng.normal(0.0, 15.0))),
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
                source_id="Monday.csv",
                seq=seq_start + offset,
                event_time=None,
                received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
            )
        )
    return records


def _make_attacks(count: int, seq_start: int = 10_000):
    return [
        map_flow_record(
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
            source_id="Tuesday.csv",
            seq=seq_start + i,
            event_time=None,
            received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
        )
        for i in range(count)
    ]


def test_dashboard_service_queries_xai_rollback_exports_and_experiments(tmp_path):
    config = load_config()
    config["max_epochs"] = 12
    config["train_batch_size"] = 64
    config["threshold_quantile"] = 0.99

    artifacts_root = tmp_path / "artifacts"
    loaded = train_initial_bundle(
        _make_normal(200, seed=1, seq_start=1),
        _make_normal(60, seed=2, seq_start=1001),
        _make_normal(100, seed=3, seq_start=2001),
        config=config,
        artifacts_root=artifacts_root,
        bundle_id="bundle-v1",
    )
    store = BundleStore(artifacts_root)

    # Create and activate a second bundle so rollback is available
    carry = create_fixed_carryover_threshold(
        loaded.decider.to_dict(), model_id=loaded.bundle.model_id, valid_from_seq=0
    )
    thr2_id, _, _ = store.save_threshold(carry)
    store.create_bundle(
        model_id=loaded.bundle.model_id,
        preprocessing_id=loaded.bundle.preprocessing_id,
        threshold_id=thr2_id,
        valid_from_seq=0,
        bundle_id="bundle-v2",
    )
    store.activate_bundle("bundle-v2")

    db_path = tmp_path / "telemetry.sqlite3"
    run_id = "run-ui-001"
    with SQLiteRepository(db_path) as repo:
        unified = UnifiedIDSPipeline(
            bundle_store=store,
            repository=repo,
            config=config,
            run_id=run_id,
        )
        unified.process_records([*_make_normal(20, seed=9, seq_start=1), *_make_attacks(4, seq_start=100)])

    service = DashboardService(
        db_path=db_path,
        artifacts_root=artifacts_root,
        experiments_root=Path("experiments"),
    )

    runs = service.list_runs()
    assert len(runs) == 1 and runs[0]["run_id"] == run_id

    overview = service.get_run_overview(run_id)
    assert overview["summary"]["total_detections"] == 24
    assert overview["summary"]["anomaly_count"] >= 4

    anomalies = service.get_detections(run_id, decision="anomaly")
    assert len(anomalies) >= 4

    detail = service.get_anomaly_explanation(anomalies[-1]["result_id"])
    assert detail is not None
    assert detail["explanation"] is not None
    assert detail["explanation"]["status"] == "completed"
    assert "protocol" in detail["explanation"]["grouped_contributions"]
    assert len(detail["explanation"]["top_features"]) > 0

    reg_before = service.get_bundle_registry_state()
    assert reg_before["active_bundle_id"] == "bundle-v2"
    assert reg_before["can_rollback"] is True

    rb = service.rollback_active_bundle(reason="ui_test_rollback", run_id=run_id)
    assert rb["previous_bundle_id"] == "bundle-v2"
    assert rb["active_bundle_id"] == "bundle-v1"

    events = service.get_drift_and_updates(run_id)
    assert any(ev["status"] == "rolled_back" for ev in events["update_events"])

    # Safe exports
    csv_out = tmp_path / "out.csv"
    json_out = tmp_path / "out.json"
    assert service.export_csv(csv_out, run_id=run_id, decision="anomaly") == len(anomalies)
    service.export_json(json_out, run_id=run_id, anomalies_only=True)
    exported = json.loads(json_out.read_text(encoding="utf-8"))
    assert exported["summary"]["run_id"] == run_id

    # System resources & saved repository experiments discovery
    res = service.get_system_resources()
    assert res["ram_total_gb"] > 0 and res["process_rss_mb"] > 0

    reports = service.list_experiment_reports()
    report_names = {r["name"] for r in reports}
    assert "e6_connection_history" in report_names
    assert "m05_model_adaptation" in report_names


def test_streamlit_app_compiles_cleanly():
    py_compile.compile(str(Path("src/ui/streamlit_app.py")), doraise=True)
