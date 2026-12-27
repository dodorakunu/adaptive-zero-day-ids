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
    py_compile.compile(str(Path("src/ui/charts.py")), doraise=True)


def test_streaming_snapshot_live_model_scoring_and_charts(tmp_path):
    from src.ui.charts import (
        build_adaptation_status_donut_chart,
        build_decision_donut_chart,
        build_drift_shift_bar_chart,
        build_model_comparison_bar_chart,
        build_model_share_donut_chart,
        build_risk_tier_donut_chart,
        build_sliding_bucket_bar_chart,
        build_sliding_flow_bar_chart,
        build_xai_diverging_bar_chart,
        render_circular_gauge_svg,
    )
    from src.ui.dashboard_service import classify_risk_tier

    # 3-tier vs single-threshold risk classification
    tiered = {"tau_low": 0.002, "tau_mid": 0.008, "tau_high": 0.03}
    assert classify_risk_tier(0.001, 0.03, "normal", tiered_thresholds=tiered) == "Güvenli"
    assert classify_risk_tier(0.005, 0.03, "normal", tiered_thresholds=tiered) == "Sarı · İzleme"
    assert classify_risk_tier(0.015, 0.03, "normal", tiered_thresholds=tiered) == "Turuncu · Yüksek"
    assert classify_risk_tier(0.050, 0.03, "anomaly", tiered_thresholds=tiered) == "Kırmızı · Anomali"
    assert classify_risk_tier(0.001, 0.03, "anomaly", tiered_thresholds=tiered) == "Kırmızı · Anomali"

    config = load_config()
    config["max_epochs"] = 10
    config["train_batch_size"] = 64
    config["threshold_quantile"] = 0.99

    artifacts_root = tmp_path / "artifacts"
    loaded = train_initial_bundle(
        _make_normal(160, seed=11, seq_start=1),
        _make_normal(50, seed=12, seq_start=1001),
        _make_normal(80, seed=13, seq_start=2001),
        config=config,
        artifacts_root=artifacts_root,
        bundle_id="bundle-stream-v1",
    )
    store = BundleStore(artifacts_root)
    db_path = tmp_path / "stream.sqlite3"
    run_id = "run-stream-001"
    with SQLiteRepository(db_path) as repo:
        unified = UnifiedIDSPipeline(
            bundle_store=store,
            repository=repo,
            config=config,
            run_id=run_id,
        )
        unified.process_records([*_make_normal(40, seed=21, seq_start=1), *_make_attacks(8, seq_start=100)])

    service = DashboardService(db_path=db_path, artifacts_root=artifacts_root)

    bundles = service.list_registered_bundles()
    assert len(bundles) == 1
    assert bundles[0]["bundle_id"] == "bundle-stream-v1"
    assert bundles[0]["is_active"] is True

    models = service.get_run_models(run_id)
    assert len(models) == 1
    assert models[0]["total_count"] == 48

    # Sliding window snapshot shifts forward as cursor advances
    snap_early = service.get_streaming_snapshot(
        run_id, up_to_index=24, window_records=16, num_buckets=8, tail_records=12
    )
    snap_late = service.get_streaming_snapshot(
        run_id, up_to_index=48, window_records=16, num_buckets=8, tail_records=12
    )
    assert snap_early["cursor"] == 24
    assert snap_late["cursor"] == 48
    assert snap_late["window_start"] > snap_early["window_start"]
    assert snap_late["sliding_buckets"][-1]["seq_end"] == 48
    assert snap_late["window_summary"]["anomaly_count"] >= snap_early["window_summary"]["anomaly_count"]
    assert len(snap_late["recent_flows"]) == 12
    assert sum(t["count"] for t in snap_late["risk_tiers_window"]) == snap_late["window_summary"]["record_count"]

    # Aggregate XAI summary
    xai_agg = service.get_model_xai_summary(run_id, bundle_id="bundle-stream-v1")
    assert xai_agg["explanation_count"] >= 8
    assert len(xai_agg["features"]) > 0

    # Live PyTorch model batch scoring & unified snapshot conversion
    live_batch = service.score_live_model_batch("bundle-stream-v1", offset=0, batch_size=30, attack_rate=0.2)
    assert len(live_batch["flows"]) == 30
    live_snap = service.build_snapshot_from_live_buffer(
        "bundle-stream-v1", live_batch["flows"], window_records=30, num_buckets=6, tail_records=15
    )
    assert live_snap["source"] == "live_model"
    assert live_snap["cumulative"]["total_detections"] == 30
    assert len(live_snap["sliding_buckets"]) == 6

    # Verify every Altair chart & SVG gauge builds valid specs without errors
    charts = [
        build_decision_donut_chart(
            snap_late["window_summary"]["normal_count"],
            snap_late["window_summary"]["anomaly_count"],
        ),
        build_risk_tier_donut_chart(snap_late["risk_tiers_window"]),
        build_model_share_donut_chart(snap_late["model_breakdown"]),
        build_adaptation_status_donut_chart([{"status": "activated"}, {"status": "rejected"}]),
        build_sliding_bucket_bar_chart(snap_late["sliding_buckets"], mode="anomaly_by_model"),
        build_sliding_bucket_bar_chart(snap_late["sliding_buckets"], mode="risk_stacked"),
        build_sliding_bucket_bar_chart(snap_late["sliding_buckets"], mode="score_vs_threshold"),
        build_sliding_flow_bar_chart(snap_late["recent_flows"], active_model=snap_late["active_model"]),
        build_model_comparison_bar_chart(snap_late["model_breakdown"]),
        build_xai_diverging_bar_chart([(f["feature"], f["mean_contribution"]) for f in xai_agg["features"]]),
        build_drift_shift_bar_chart([]),
    ]
    for ch in charts:
        spec = ch.to_dict()
        assert isinstance(spec, dict) and ("layer" in spec or "mark" in spec)

    svg_html = render_circular_gauge_svg(label="CPU", value_pct=42.0, value_text="%42", subtext="YÜK")
    assert "<svg" in svg_html and "%42" in svg_html


def test_model_benchmarks_and_latest_model_charts(tmp_path):
    from src.ui.charts import build_alarm_tier_donut_chart, build_attack_detection_donut_chart

    service = DashboardService(
        db_path=tmp_path / "unused.sqlite3",
        artifacts_root=Path("artifacts"),
        experiments_root=Path("experiments"),
    )
    bm = service.get_model_benchmarks()
    assert bm["has_benchmarks"] is True
    assert bm["latest_model"] is not None
    latest = bm["latest_model"]
    assert latest["key"] == "t4c_combo_all3"
    assert latest["total_anomalies_flagged"] == latest["tp"] + latest["fp"]
    assert latest["tp"] == 13500
    assert latest["fp"] == 1992
    assert len(bm["studies"]) >= 2

    c1 = build_alarm_tier_donut_chart(latest["tier_breakdown"], total_flagged=latest["total_anomalies_flagged"])
    c2 = build_attack_detection_donut_chart(
        latest["attack_types"],
        tp_total=latest["tp"],
        fn_total=latest["fn"],
        fp_total=latest["fp"],
        mode="attack_types",
    )
    c3 = build_attack_detection_donut_chart(
        latest["attack_types"],
        tp_total=latest["tp"],
        fn_total=latest["fn"],
        fp_total=latest["fp"],
        mode="tp_fp",
    )
    for ch in (c1, c2, c3):
        spec = ch.to_dict()
        assert isinstance(spec, dict) and "layer" in spec

    # Adaptive threshold history & color-zone evolution charts
    from src.ui.charts import build_adaptive_threshold_evolution_chart

    adapt = service.get_adaptive_threshold_profiles()
    assert adapt["has_data"] is True
    assert len(adapt["profiles"]) >= 5
    primary = adapt["profiles"][0]
    assert primary["key"] == "tam_adapt_median"
    ref_sp = primary["splits"]["reference_validation"]
    assert ref_sp["tiered_updates"] == 10
    assert ref_sp["burst_freezes"] == 37
    assert len(ref_sp["history"]) == 11

    for mode in ("relative_pct", "color_zones"):
        ev_chart = build_adaptive_threshold_evolution_chart(
            ref_sp["history"],
            total_records=ref_sp["total_records"],
            view_mode=mode,
        )
        ev_spec = ev_chart.to_dict()
        assert isinstance(ev_spec, dict) and "layer" in ev_spec
