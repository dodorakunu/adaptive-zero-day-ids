
"""Compare fixed and adaptive thresholds on chronological scores."""

from collections import Counter
from time import perf_counter

import numpy as np

from src.application.adaptive_threshold_pipeline import (
    AdaptiveThresholdPipeline,
)
from src.evaluation.static_evaluator import (
    evaluate_static_predictions,
)
from src.threshold.decider import ThresholdDecider


def evaluate_adaptive_threshold(
    labels,
    scores,
    *,
    decider: ThresholdDecider,
    bundle_id: str,
    config: dict,
    drift_detector=None,
) -> dict:
    """Evaluate threshold adaptation without changing model weights."""

    scores = np.asarray(scores, dtype=np.float64)
    labels = np.char.upper(
        np.char.strip(np.asarray(labels, dtype=str))
    )

    # 1. Validate inputs
    if scores.ndim != 1 or labels.ndim != 1:
        raise ValueError(
            "Scores and labels must be one-dimensional"
        )

    if scores.size == 0:
        raise ValueError("Evaluation data cannot be empty")

    if len(scores) != len(labels):
        raise ValueError(
            "Scores and labels must have equal length"
        )

    if (
        not np.isfinite(scores).all()
        or np.any(scores < 0)
    ):
        raise ValueError("Invalid anomaly scores")

    if decider.valid_from_seq != 0:
        raise ValueError(
            "Evaluation requires an initial threshold"
        )

    # 2. Fixed threshold baseline
    fixed_threshold = decider.threshold

    fixed_metrics = evaluate_static_predictions(
        labels,
        scores,
        fixed_threshold,
    )

    # 3. Initialize adaptive pipeline
    pipeline = AdaptiveThresholdPipeline(
        decider=ThresholdDecider(decider.to_dict()),
        bundle_id=bundle_id,
        config=config,
        drift_detector=drift_detector,
    )

    count = len(scores)

    adaptive_thresholds = np.empty(
        count,
        dtype=np.float64,
    )

    adaptive_predictions = np.zeros(
        count,
        dtype=np.int8,
    )

    drift_flags = np.zeros(count, dtype=bool)
    update_flags = np.zeros(count, dtype=bool)

    threshold_ids = []
    sample_categories = []

    drift_events = []
    update_events = []

    # 4. Chronological processing
    started = perf_counter()

    for seq, score in enumerate(scores):

        result = pipeline.process(
            float(score),
            seq=seq,
        )

        adaptive_thresholds[seq] = (
            result["threshold_used"]
        )

        adaptive_predictions[seq] = int(
            result["decision"] == "anomaly"
        )

        threshold_ids.append(
            result["threshold_id_used"]
        )

        sample_categories.append(
            result["sample_category"]
        )

        drift_event = result["drift_event"]

        if drift_event is not None:

            drift_flags[seq] = True
            drift_events.append(drift_event)

        update_result = result["update_result"]

        if update_result is not None:

            update_events.append({
                "seq": seq,
                **update_result,
            })

            if update_result["status"] == "proposed":
                update_flags[seq] = True

    elapsed_seconds = perf_counter() - started

    # 5. Verify classification consistency
    expected_predictions = (
        scores > adaptive_thresholds
    ).astype(np.int8)

    if not np.array_equal(
        adaptive_predictions,
        expected_predictions,
    ):
        raise RuntimeError(
            "Adaptive prediction alignment mismatch"
        )

    # 6. Adaptive performance
    adaptive_metrics = evaluate_static_predictions(
        labels,
        scores,
        adaptive_thresholds,
    )

    fixed_predictions = (
        scores > fixed_threshold
    ).astype(np.int8)

    # 7. Compare confusion matrices
    fixed_cm = fixed_metrics["confusion_matrix"]
    adaptive_cm = adaptive_metrics["confusion_matrix"]

    fixed_fp = fixed_cm["fp"]
    adaptive_fp = adaptive_cm["fp"]

    fixed_fn = fixed_cm["fn"]
    adaptive_fn = adaptive_cm["fn"]

    comparison = {
        "false_positive_difference": (
            adaptive_fp - fixed_fp
        ),

        "false_negative_difference": (
            adaptive_fn - fixed_fn
        ),

        "false_positive_reduction_percent": (
            (fixed_fp - adaptive_fp)
            / fixed_fp * 100
            if fixed_fp > 0 else None
        ),

        "changed_predictions": int(
            np.sum(
                fixed_predictions
                != adaptive_predictions
            )
        ),
    }

    # Metric differences: adaptive minus fixed
    for metric in (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "false_negative_rate",
    ):

        fixed_value = fixed_metrics[metric]
        adaptive_value = adaptive_metrics[metric]

        comparison[f"{metric}_difference"] = (
            adaptive_value - fixed_value
            if (
                fixed_value is not None
                and adaptive_value is not None
            )
            else None
        )

    # 8. Adaptation statistics
    skipped_reasons = Counter(
        event["reason"]
        for event in update_events
        if event["status"] == "skipped"
    )

    adaptation_metrics = {
        "bundle_id": bundle_id,
        "total_records": count,

        "adaptation_enabled": (
            pipeline.manager.enabled
        ),

        "initial_threshold": fixed_threshold,

        "final_threshold": (
            pipeline.current_threshold
        ),

        "minimum_threshold_used": float(
            np.min(adaptive_thresholds)
        ),

        "maximum_threshold_used": float(
            np.max(adaptive_thresholds)
        ),

        "threshold_change_percent": (
            (
                pipeline.current_threshold
                - fixed_threshold
            )
            / fixed_threshold * 100
        ),

        "total_drift_events": (
            pipeline.total_drifts
        ),

        "total_update_attempts": len(update_events),

        "total_threshold_updates": (
            pipeline.total_updates
        ),

        "total_skipped_updates": (
            pipeline.total_skipped_updates
        ),

        "skipped_update_reasons": dict(
            skipped_reasons
        ),

        "adaptation_pending_at_end": (
            pipeline.pending_drift_seq is not None
        ),

        "pending_samples_at_end": (
            pipeline.raw_buffer.size
        ),

        "sample_category_counts": dict(
            Counter(sample_categories)
        ),

        "pipeline_elapsed_seconds": elapsed_seconds,

        "pipeline_ms_per_record": (
            elapsed_seconds * 1000 / count
        ),

        "pipeline_records_per_second": (
            count / elapsed_seconds
            if elapsed_seconds > 0 else None
        ),
    }

    # 9. Return evaluation results
    return {
        "fixed_metrics": fixed_metrics,
        "adaptive_metrics": adaptive_metrics,
        "comparison": comparison,
        "adaptation_metrics": adaptation_metrics,

        "scores": scores,
        "labels": labels,

        "fixed_threshold": fixed_threshold,
        "adaptive_thresholds": adaptive_thresholds,

        "fixed_predictions": fixed_predictions,
        "adaptive_predictions": adaptive_predictions,

        "threshold_ids": threshold_ids,
        "sample_categories": sample_categories,

        "drift_flags": drift_flags,
        "update_flags": update_flags,

        "drift_events": tuple(drift_events),
        "update_events": tuple(update_events),

        "final_threshold_artifact": (
            pipeline.active_decider.to_dict()
        ),
    }
