import csv
from datetime import datetime, timezone
import json

import pytest

from src.contracts import (
    DetectionResult,
    DriftEvent,
    ExperimentRun,
    Explanation,
    UpdateEvent,
)
from src.repository import (
    SCHEMA_VERSION,
    SQLiteRepository,
    export_detections_csv,
    export_run_json,
    sanitize_csv_cell,
)


def test_sqlite_repository_wal_persistence_and_restart_roundtrip(tmp_path):
    db_path = tmp_path / "ids_state.sqlite3"
    now = datetime(2026, 12, 24, 16, 0, 0, tzinfo=timezone.utc)

    run = ExperimentRun(
        run_id="run-001",
        data_manifest={"dataset": "cicids2017", "sha256": "abc123"},
        config_hash="cfg-hash-001",
        seed=42,
        environment={"python": "3.13", "device": "cpu"},
        metrics={"roc_auc": 0.965},
    )
    det_normal = DetectionResult(
        result_id="res-001",
        run_id="run-001",
        record_id="Monday.csv:1",
        bundle_id="bundle-1",
        score=0.001,
        threshold=0.034,
        decision="normal",
        decision_at=now,
        latency_ns=1500,
    )
    det_anom = DetectionResult(
        result_id="res-002",
        run_id="run-001",
        record_id="Tuesday.csv:99",
        bundle_id="bundle-1",
        score=0.085,
        threshold=0.034,
        decision="anomaly",
        decision_at=now,
        latency_ns=2500,
    )
    drift = DriftEvent(
        drift_id="drift-001",
        bundle_id="bundle-1",
        seq_start=0,
        seq_end=5000,
        detector_params={"delta": 0.0001},
        statistics={"mean": 0.012},
        detected_at=now,
    )
    update = UpdateEvent(
        update_id="upd-001",
        drift_id="drift-001",
        old_bundle_id="bundle-1",
        candidate_id="bundle-2",
        status="activated",
        validation_summary={"reason": "candidate_accepted", "post_drift_loss_ratio": 0.81},
        updated_at=now,
    )
    exp = Explanation(
        explanation_id="exp-001",
        result_id="res-002",
        model_id="model-1",
        method="integrated_gradients",
        reference_id="prep-1",
        contributions={"duration_us": 0.02, "fwd_packets": 0.06},
        status="completed",
        completed_at=now,
        duration_ns=850_000,
    )

    with SQLiteRepository(db_path) as repo:
        assert repo.journal_mode == "wal"
        assert repo.schema_version == SCHEMA_VERSION
        repo.save_run(run, bundle_id="bundle-1", created_at=now)
        assert repo.save_detections([det_normal, det_anom]) == 2
        repo.save_drift_event(drift, run_id="run-001")
        repo.save_update_event(update, run_id="run-001")
        repo.save_explanation(exp)

    # Reopen from disk to verify restart persistence (QA-05)
    with SQLiteRepository(db_path) as reopened:
        assert reopened.get_run("run-001") == run
        assert reopened.get_detection("res-002") == det_anom
        assert reopened.query_detections(run_id="run-001", decision="anomaly") == [det_anom]
        assert reopened.list_drift_events(run_id="run-001") == [drift]
        assert reopened.list_update_events(run_id="run-001", status="activated") == [update]
        assert reopened.get_explanation_by_result("res-002") == exp

        summary = reopened.run_summary("run-001")
        assert summary["total_detections"] == 2
        assert summary["anomaly_count"] == 1
        assert summary["normal_count"] == 1
        assert summary["anomaly_rate"] == pytest.approx(0.5)
        assert summary["drift_count"] == 1
        assert summary["updates_by_status"] == {"activated": 1}
        assert summary["explanation_count"] == 1


def test_repository_rejects_non_finite_scores_and_sanitizes_csv_exports(tmp_path):
    db_path = tmp_path / "export_test.sqlite3"
    now = datetime(2026, 12, 24, 16, 5, 0, tzinfo=timezone.utc)

    assert sanitize_csv_cell("=SUM(A1:A2)") == "'=SUM(A1:A2)"
    assert sanitize_csv_cell("+cmd|' /C calc'!A0") == "'+cmd|' /C calc'!A0"
    assert sanitize_csv_cell("@evil") == "'@evil"
    assert sanitize_csv_cell("normal_id") == "normal_id"
    assert sanitize_csv_cell(0.123) == 0.123

    with SQLiteRepository(db_path) as repo:
        bad = DetectionResult(
            result_id="res-nan",
            run_id="run-x",
            record_id="rec-1",
            bundle_id="b1",
            score=float("nan"),
            threshold=0.1,
            decision="normal",
            decision_at=now,
            latency_ns=10,
        )
        with pytest.raises(ValueError, match="non-finite"):
            repo.save_detection(bad)

        injected = DetectionResult(
            result_id="res-inj",
            run_id="run-x",
            record_id="=HYPERLINK(\"http://evil\")",
            bundle_id="b1",
            score=0.42,
            threshold=0.10,
            decision="anomaly",
            decision_at=now,
            latency_ns=500,
        )
        repo.save_detection(injected)
        repo.save_explanation(
            Explanation(
                explanation_id="exp-inj",
                result_id="res-inj",
                model_id="m1",
                method="integrated_gradients",
                reference_id="p1",
                contributions={"fwd_packets": 0.31},
                status="completed",
                completed_at=now,
                duration_ns=100_000,
            )
        )

        csv_path = tmp_path / "exports" / "detections.csv"
        count = export_detections_csv(repo, csv_path, run_id="run-x")
        assert count == 1
        with csv_path.open("r", encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert rows[0]["record_id"].startswith("'=")
        assert float(rows[0]["score"]) == pytest.approx(0.42)

        json_path = tmp_path / "exports" / "run.json"
        export_run_json(repo, json_path, run_id="run-x", anomalies_only=True)
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert payload["summary"]["anomaly_count"] == 1
        assert len(payload["detections"]) == 1
        assert len(payload["explanations"]) == 1
        assert payload["explanations"][0]["contributions"]["fwd_packets"] == pytest.approx(0.31)
