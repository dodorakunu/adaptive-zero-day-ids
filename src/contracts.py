"""Shared data contracts for the adaptive intrusion detection system."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray


# M01 - Traffic ingestion
@dataclass(frozen=True, slots=True)
class TrafficRecord:
    record_id: str
    source_id: str
    seq: int
    event_time: datetime | None
    received_at: datetime
    raw_features: dict[str, Any]
    schema_version: str


# M02 - Data preprocessing
@dataclass(frozen=True, slots=True)
class FeatureVector:
    record_id: str
    preprocessing_id: str
    feature_names: tuple[str, ...]
    feature_values: NDArray[np.float32]


# M10 - Version management
@dataclass(frozen=True, slots=True)
class ActiveBundle:
    bundle_id: str
    model_id: str
    preprocessing_id: str
    threshold_id: str
    valid_from_seq: int


# M03 / M06 - Anomaly detection
@dataclass(frozen=True, slots=True)
class DetectionResult:
    result_id: str
    run_id: str
    record_id: str
    bundle_id: str
    score: float
    threshold: float
    decision: Literal["normal", "anomaly"]
    decision_at: datetime
    latency_ns: int


# M04 - Concept drift detection
@dataclass(frozen=True, slots=True)
class DriftEvent:
    drift_id: str
    bundle_id: str
    seq_start: int
    seq_end: int
    detector_params: dict[str, Any]
    statistics: dict[str, Any]
    detected_at: datetime


# M05 - Adaptive model update
@dataclass(frozen=True, slots=True)
class UpdateEvent:
    update_id: str
    drift_id: str | None
    old_bundle_id: str
    candidate_id: str
    status: str
    validation_summary: dict[str, Any]
    updated_at: datetime


# M07 - Explainable AI
@dataclass(frozen=True, slots=True)
class Explanation:
    explanation_id: str
    result_id: str
    model_id: str
    method: str
    reference_id: str
    contributions: dict[str, float]
    status: str
    completed_at: datetime | None
    duration_ns: int | None


# M11 - Experimental evaluation
@dataclass(frozen=True, slots=True)
class ExperimentRun:
    run_id: str
    data_manifest: dict[str, Any]
    config_hash: str
    seed: int
    environment: dict[str, Any]
    metrics: dict[str, Any]