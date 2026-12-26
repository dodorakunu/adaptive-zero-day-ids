"""Static anomaly detection prototype orchestration connecting M02, M03, M06, and M10."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from typing import Any
from uuid import uuid4

from src.config_loader import validate_config
from src.contracts import DetectionResult, TrafficRecord
from src.detection.scorer import AnomalyScorer
from src.detection.trainer import train_autoencoder
from src.preprocessing.transformer import FeatureTransformer, fit_preprocessing_records
from src.registry.bundle_store import BundleStore, LoadedBundle
from src.threshold.calibrator import calibrate_initial_threshold


@dataclass(frozen=True, slots=True)
class AnalysisSummary:
    run_id: str
    bundle_id: str
    results: tuple[DetectionResult, ...]
    errors: tuple[dict[str, str], ...]
    processed_count: int
    normal_count: int
    anomaly_count: int
    error_count: int


def train_initial_bundle(
    train_records: Sequence[TrafficRecord],
    val_records: Sequence[TrafficRecord],
    cal_records: Sequence[TrafficRecord],
    *,
    config: Mapping[str, Any],
    artifacts_root: Path = Path("artifacts"),
    model_id: str | None = None,
    bundle_id: str | None = None,
    training_split: str = "normal_training",
    numeric_transform: str = "identity",
    feature_profile: str = "baseline",
    confidence_quantile: float = 0.95,
    tiered_quantiles: Mapping[str, float] | None = None,
) -> LoadedBundle:
    """Run SDD 7.2 end-to-end training: fit M02 -> train M03 -> calibrate M06 -> activate M10."""
    validate_config(dict(config))
    if not train_records or not val_records or not cal_records:
        raise ValueError("train_records, val_records, and cal_records must all be non-empty")

    prep_artifact, train_rejections = fit_preprocessing_records(
        train_records,
        numeric_transform=numeric_transform,
        feature_profile=feature_profile,
    )
    transformer = FeatureTransformer(prep_artifact)

    train_matrix, _, _ = transformer.transform_batch_matrix(train_records)
    val_matrix, _, _ = transformer.transform_batch_matrix(val_records)
    cal_matrix, _, _ = transformer.transform_batch_matrix(cal_records)
    if len(train_matrix) == 0 or len(val_matrix) == 0 or len(cal_matrix) == 0:
        raise ValueError("No valid records remained after M02 preprocessing for one or more splits")

    training = train_autoencoder(train_matrix, val_matrix, config)

    store = BundleStore(artifacts_root)
    prep_id, _, _ = store.save_preprocessing(prep_artifact)
    resolved_model_id, _, _, _ = store.save_model(
        training.model,
        preprocessing_id=prep_id,
        hyperparameters=training.hyperparameters,
        training_split=training_split,
        training_summary={
            "best_epoch": training.best_epoch,
            "epochs_ran": training.epochs_ran,
            "best_val_loss": training.best_val_loss,
            "final_train_loss": training.final_train_loss,
            "train_rows_used": int(len(train_matrix)),
            "train_rows_rejected": int(sum(train_rejections.values())),
            "val_rows_used": int(len(val_matrix)),
            "cal_rows_used": int(len(cal_matrix)),
        },
        model_id=model_id,
    )

    scorer = AnomalyScorer(training.model, device=str(config["device"]))
    cal_scores = scorer.score_batch(cal_matrix)
    threshold_artifact = calibrate_initial_threshold(
        cal_scores,
        model_id=resolved_model_id,
        quantile=float(config["threshold_quantile"]),
        confidence_quantile=confidence_quantile,
        valid_from_seq=0,
        tiered_quantiles=tiered_quantiles,
    )
    threshold_id, _, _ = store.save_threshold(threshold_artifact)

    created_bundle = store.create_bundle(
        model_id=resolved_model_id,
        preprocessing_id=prep_id,
        threshold_id=threshold_id,
        valid_from_seq=0,
        bundle_id=bundle_id,
    )
    return store.activate_bundle(created_bundle.bundle_id, device=str(config["device"]))


def analyze_records(
    records: Sequence[TrafficRecord],
    loaded_bundle: LoadedBundle,
    *,
    run_id: str | None = None,
) -> AnalysisSummary:
    """Analyze records with a consistent bundle snapshot while isolating single-record errors (SDD 7.3)."""
    resolved_run_id = run_id or f"run-{uuid4().hex[:12]}"
    bundle_id = loaded_bundle.bundle.bundle_id
    results: list[DetectionResult] = []
    errors: list[dict[str, str]] = []
    normal_count = 0
    anomaly_count = 0

    for record in records:
        started_ns = perf_counter_ns()
        try:
            vector = loaded_bundle.transformer.transform_record(record)
        except ValueError as error:
            errors.append({
                "run_id": resolved_run_id,
                "record_id": record.record_id,
                "stage": "M02",
                "error": str(error),
                "occurred_at": datetime.now(timezone.utc).isoformat(),
            })
            continue

        try:
            score = loaded_bundle.scorer.score_vector(vector)
        except ValueError as error:
            errors.append({
                "run_id": resolved_run_id,
                "record_id": record.record_id,
                "stage": "M03",
                "error": str(error),
                "occurred_at": datetime.now(timezone.utc).isoformat(),
            })
            continue

        try:
            latency_ns = perf_counter_ns() - started_ns
            result = loaded_bundle.decider.decide(
                score,
                run_id=resolved_run_id,
                record_id=record.record_id,
                bundle_id=bundle_id,
                latency_ns=latency_ns,
            )
        except ValueError as error:
            errors.append({
                "run_id": resolved_run_id,
                "record_id": record.record_id,
                "stage": "M06",
                "error": str(error),
                "occurred_at": datetime.now(timezone.utc).isoformat(),
            })
            continue

        results.append(result)
        if result.decision == "anomaly":
            anomaly_count += 1
        else:
            normal_count += 1

    return AnalysisSummary(
        run_id=resolved_run_id,
        bundle_id=bundle_id,
        results=tuple(results),
        errors=tuple(errors),
        processed_count=len(records),
        normal_count=normal_count,
        anomaly_count=anomaly_count,
        error_count=len(errors),
    )
