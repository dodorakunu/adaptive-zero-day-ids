
"""Evaluate ADWIN drift detection over chronological anomaly scores."""

from collections.abc import Sequence
from time import perf_counter

import numpy as np

from src.drift.adwin_detector import ADWINDetector


def evaluate_drift_scores(
    scores: Sequence[float],
    *,
    bundle_id: str,
    upper_bound: float,
    delta: float = 0.002,
    min_records: int = 1024,
) -> dict:

    """Evaluate drift events without changing the model or threshold."""

    raw_scores = np.asarray(scores, dtype=np.float64)

    if raw_scores.ndim != 1 or raw_scores.size == 0:
        raise ValueError(
            "Expected a non-empty one-dimensional score sequence"
        )

    if not np.isfinite(raw_scores).all():
        raise ValueError("Non-finite anomaly scores")

    if np.any(raw_scores < 0):
        raise ValueError("Negative anomaly scores")

    detector = ADWINDetector(
        bundle_id=bundle_id,
        upper_bound=upper_bound,
        delta=delta,
        min_records=min_records,
    )

    normalized_scores = (
        np.minimum(raw_scores, upper_bound) / upper_bound
    )

    drift_events = []

    started = perf_counter()

    for seq, score in enumerate(raw_scores):

        event = detector.update(
            float(score),
            seq=seq,
        )

        if event is not None:
            drift_events.append(event)

    elapsed_seconds = perf_counter() - started

    total_records = len(raw_scores)

    drift_positions = [
        event.seq_end
        for event in drift_events
    ]

    metrics = {
        "bundle_id": bundle_id,
        "total_records": total_records,
        "delta": delta,
        "min_records": min_records,
        "normalization_upper_bound": upper_bound,

        "total_drift_events": len(drift_events),

        "first_drift_seq": (
            drift_positions[0]
            if drift_positions else None
        ),

        "last_drift_seq": (
            drift_positions[-1]
            if drift_positions else None
        ),

        "drifts_per_10000_records": (
            len(drift_events) / total_records * 10000
        ),

        "mean_raw_score": float(np.mean(raw_scores)),
        "median_raw_score": float(np.median(raw_scores)),
        "max_raw_score": float(np.max(raw_scores)),

        "mean_normalized_score": float(
            np.mean(normalized_scores)
        ),

        "saturated_score_rate": float(
            np.mean(raw_scores >= upper_bound)
        ),

        "clipped_score_rate": float(
            np.mean(raw_scores > upper_bound)
        ),

        "adwin_elapsed_seconds": elapsed_seconds,

        "adwin_ms_per_record": (
            elapsed_seconds * 1000 / total_records
        ),

        "adwin_records_per_second": (
            total_records / elapsed_seconds
            if elapsed_seconds > 0 else None
        ),
    }

    return {
        "metrics": metrics,
        "events": tuple(drift_events),
        "normalized_scores": normalized_scores,
    }
