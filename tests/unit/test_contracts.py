from datetime import datetime, UTC
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from src.contracts import (
    TrafficRecord,
    FeatureVector,
    ActiveBundle,
    DetectionResult,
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