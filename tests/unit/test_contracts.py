from datetime import datetime, UTC
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from src.contracts import (
    TrafficRecord,
    FeatureVector,
    ActiveBundle,
    DetectionResult,
    DriftEvent,
    UpdateEvent,
    Explanation,
    ExperimentRun,
)


def test_traffic_record():
    record = TrafficRecord(
        record_id="record-001",
        source_id="test-source",
        seq=1,
        event_time=None,
        received_at=datetime.now(UTC),
        raw_features={"duration_us": 1000},
        schema_version="1.0",
    )

    assert record.record_id == "record-001"
    assert record.seq == 1
    assert record.raw_features["duration_us"] == 1000


def test_feature_vector():
    vector = FeatureVector(
        record_id="record-001",
        preprocessing_id="prep-001",
        feature_names=("duration_us", "packet_rate"),
        feature_values=np.array(
            [0.5, 1.2], dtype=np.float32
        ),
    )

    assert vector.feature_values.dtype == np.float32
    assert len(vector.feature_names) == len(vector.feature_values)


def test_active_bundle_is_frozen():
    bundle = ActiveBundle(
        bundle_id="bundle-001",
        model_id="model-001",
        preprocessing_id="prep-001",
        threshold_id="threshold-001",
        valid_from_seq=0,
    )

    with pytest.raises(FrozenInstanceError):
        bundle.model_id = "model-002"


def test_detection_result():
    result = DetectionResult(
        result_id="result-001",
        run_id="run-001",
        record_id="record-001",
        bundle_id="bundle-001",
        score=0.85,
        threshold=0.50,
        decision="anomaly",
        decision_at=datetime.now(UTC),
        latency_ns=1000,
    )

    assert result.score > result.threshold
    assert result.decision == "anomaly"


def test_drift_event():
    event = DriftEvent(
        drift_id="drift-001",
        bundle_id="bundle-001",
        seq_start=100,
        seq_end=1124,
        detector_params={"delta": 0.002},
        statistics={"mean_before": 0.12, "mean_after": 0.34},
        detected_at=datetime.now(UTC),
    )

    assert event.seq_end > event.seq_start
    assert event.detector_params["delta"] == 0.002


def test_update_event():
    event = UpdateEvent(
        update_id="update-001",
        drift_id="drift-001",
        old_bundle_id="bundle-001",
        candidate_id="model-002",
        status="promoted",
        validation_summary={"val_loss": 0.04},
        updated_at=datetime.now(UTC),
    )

    assert event.status == "promoted"
    assert event.drift_id == "drift-001"


def test_explanation():
    explanation = Explanation(
        explanation_id="exp-001",
        result_id="result-001",
        model_id="model-001",
        method="integrated_gradients",
        reference_id="ref-001",
        contributions={"duration_us": 0.42, "packet_rate": -0.15},
        status="completed",
        completed_at=datetime.now(UTC),
        duration_ns=250_000,
    )

    assert explanation.method == "integrated_gradients"
    assert explanation.contributions["duration_us"] == pytest.approx(0.42)


def test_experiment_run():
    run = ExperimentRun(
        run_id="run-001",
        data_manifest={"dataset": "cicids2017"},
        config_hash="abc123",
        seed=42,
        environment={"python": "3.13"},
        metrics={"f1": 0.91},
    )

    assert run.seed == 42
    assert run.metrics["f1"] == pytest.approx(0.91)
    with pytest.raises(FrozenInstanceError):
        run.seed = 0