from datetime import datetime, timezone

import numpy as np

from src.application.static_pipeline import analyze_records, train_initial_bundle
from src.config_loader import load_config
from src.ingestion.feature_mapper import map_flow_record
from src.registry.bundle_store import BundleStore


def _make_normal_records(count: int, seed: int, seq_start: int = 1):
    rng = np.random.default_rng(seed)
    records = []
    for offset in range(count):
        seq = seq_start + offset
        row = {
            "Protocol": "6" if offset % 4 else "17",
            "Flow Duration": float(1000.0 + rng.normal(0.0, 20.0)),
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
                seq=seq,
                event_time=None,
                received_at=datetime(2026, 12, 14, tzinfo=timezone.utc),
            )
        )
    return records


def _make_attack_records(count: int, seq_start: int = 10_000):
    records = []
    for offset in range(count):
        seq = seq_start + offset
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
                source_id="Friday.csv",
                seq=seq,
                event_time=None,
                received_at=datetime(2026, 12, 14, tzinfo=timezone.utc),
            )
        )
    return records


def test_end_to_end_static_prototype_train_reload_detect_and_isolate_errors(tmp_path):
    train_records = _make_normal_records(300, seed=101, seq_start=1)
    val_records = _make_normal_records(80, seed=102, seq_start=1001)
    cal_records = _make_normal_records(120, seed=103, seq_start=2001)

    config = load_config()
    config["max_epochs"] = 25
    config["train_batch_size"] = 64
    config["threshold_quantile"] = 0.99

    artifacts_root = tmp_path / "artifacts"
    trained_bundle = train_initial_bundle(
        train_records,
        val_records,
        cal_records,
        config=config,
        artifacts_root=artifacts_root,
        bundle_id="bundle-initial-001",
    )

    # Reload via a fresh BundleStore instance to verify disk persistence & integrity (FR-10, QA-05).
    reloaded = BundleStore(artifacts_root).load_active_bundle(device="cpu")
    assert reloaded.bundle == trained_bundle.bundle
    assert reloaded.decider.threshold == trained_bundle.decider.threshold

    normal_test = _make_normal_records(25, seed=204, seq_start=5000)
    attack_test = _make_attack_records(10, seq_start=10_000)
    invalid_record = map_flow_record(
        {
            "Protocol": "6",
            "Flow Duration": -10,
            "Total Fwd Packets": 1,
            "Total Backward Packets": 1,
            "Total Length of Fwd Packets": 10,
            "Total Length of Bwd Packets": 10,
            "Flow Packets/s": 1,
            "Flow Bytes/s": 10,
            "Packet Length Mean": 10,
            "Flow IAT Mean": 1,
        },
        source_id="Friday.csv",
        seq=99_999,
        event_time=None,
        received_at=datetime(2026, 12, 14, tzinfo=timezone.utc),
    )

    summary = analyze_records(
        [*normal_test, invalid_record, *attack_test],
        reloaded,
        run_id="run-static-001",
    )

    assert summary.processed_count == 36
    assert summary.error_count == 1
    assert summary.errors[0]["record_id"] == "Friday.csv:99999"
    assert summary.errors[0]["stage"] == "M02"
    assert len(summary.results) == 35

    by_id = {result.record_id: result for result in summary.results}
    attack_detections = sum(1 for rec in attack_test if by_id[rec.record_id].decision == "anomaly")
    normal_pass = sum(1 for rec in normal_test if by_id[rec.record_id].decision == "normal")
    assert attack_detections == len(attack_test)
    assert normal_pass >= len(normal_test) - 2
    assert all(res.bundle_id == "bundle-initial-001" and res.latency_ns > 0 for res in summary.results)
