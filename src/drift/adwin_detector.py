
"""ADWIN-based concept drift detection (M04)."""

from datetime import datetime, timezone
from math import isfinite
from numbers import Real
from uuid import uuid4

from river.drift import ADWIN

from src.contracts import DriftEvent
from src.drift.score_scaler import normalize_score


class ADWINDetector:
    """Monitor normalized anomaly scores from a fixed bundle."""

    def __init__(
        self,
        *,
        bundle_id: str,
        upper_bound: float,
        delta: float = 0.002,
        min_records: int = 1024,
    ) -> None:

        if not isinstance(bundle_id, str) or not bundle_id.strip():
            raise ValueError("bundle_id must be non-empty")

        if (
            not isinstance(delta, Real)
            or isinstance(delta, bool)
            or not isfinite(delta)
            or not 0 < delta < 1
        ):
            raise ValueError("delta must be between 0 and 1")

        if type(min_records) is not int or min_records < 1:
            raise ValueError("min_records must be a positive integer")

        normalize_score(0.0, upper_bound)

        self.bundle_id = bundle_id
        self.upper_bound = float(upper_bound)
        self.delta = float(delta)
        self.min_records = min_records

        self.records_seen = 0
        self.drift_count = 0
        self.last_seq: int | None = None

        self._detector = self._create_detector()

    def _create_detector(self) -> ADWIN:
        return ADWIN(
            delta=self.delta,
            grace_period=self.min_records,
        )

    def update(
        self,
        score: float,
        *,
        seq: int,
    ) -> DriftEvent | None:

        if type(seq) is not int or seq < 0:
            raise ValueError("seq must be a non-negative integer")

        if self.last_seq is not None and seq != self.last_seq + 1:
            raise ValueError("seq must be consecutive")

        normalized_score = normalize_score(
            score,
            self.upper_bound,
        )

        width_before = int(self._detector.width)

        mean_before = (
            float(self._detector.estimation)
            if width_before > 0
            else None
        )

        self._detector.update(normalized_score)

        self.records_seen += 1
        self.last_seq = seq

        if not self._detector.drift_detected:
            return None

        self.drift_count += 1

        event = DriftEvent(
            drift_id=f"drift-{uuid4().hex[:12]}",
            bundle_id=self.bundle_id,
            seq_start=seq - width_before,
            seq_end=seq,
            detector_params={
                "algorithm": "ADWIN",
                "delta": self.delta,
                "min_records": self.min_records,
                "upper_bound": self.upper_bound,
            },
            statistics={
                "raw_score": float(score),
                "normalized_score": normalized_score,
                "window_width_before": width_before,
                "window_width_after": int(self._detector.width),
                "mean_before": mean_before,
                "mean_after": float(self._detector.estimation),
                "records_seen": self.records_seen,
                "drift_count": self.drift_count,
            },
            detected_at=datetime.now(timezone.utc),
        )

        self._detector = self._create_detector()

        return event
