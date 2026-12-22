
"""Confidence-based sample selection for adaptive threshold updating (M06)."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Literal


SampleCategory = Literal[
    "high_confidence_normal",
    "uncertain_normal",
    "anomaly",
]


@dataclass(frozen=True, slots=True)
class SampleSelectionResult:
    """Result of confidence-based sample selection."""

    score: float
    category: SampleCategory
    accepted: bool
    reason: str


class ConfidenceSampleSelector:
    """Select high-confidence normal reconstruction scores."""

    def __init__(
        self,
        *,
        confidence_threshold: float,
        anomaly_threshold: float,
    ) -> None:

        self._validate_value(
            confidence_threshold,
            "confidence_threshold",
        )

        self._validate_value(
            anomaly_threshold,
            "anomaly_threshold",
        )

        if anomaly_threshold <= 0:
            raise ValueError(
                "anomaly_threshold must be strictly positive"
            )

        self.confidence_threshold = float(
            confidence_threshold
        )

        self.anomaly_threshold = float(
            anomaly_threshold
        )

    @staticmethod
    def _validate_value(
        value: float,
        name: str,
    ) -> None:

        if (
            not isinstance(value, Real)
            or isinstance(value, bool)
            or not isfinite(value)
            or value < 0
        ):
            raise ValueError(
                f"{name} must be finite and non-negative"
            )

    @property
    def effective_confidence_threshold(self) -> float:
        """Keep the confidence boundary below the anomaly threshold."""

        return min(
            self.confidence_threshold,
            self.anomaly_threshold,
        )

    def select(
        self,
        score: float,
    ) -> SampleSelectionResult:

        self._validate_value(score, "score")

        score = float(score)

        # Anomalous sample
        if score > self.anomaly_threshold:
            return SampleSelectionResult(
                score=score,
                category="anomaly",
                accepted=False,
                reason="above_anomaly_threshold",
            )

        # High-confidence normal sample
        if score <= self.effective_confidence_threshold:
            return SampleSelectionResult(
                score=score,
                category="high_confidence_normal",
                accepted=True,
                reason="within_confidence_threshold",
            )

        # Uncertain normal sample
        return SampleSelectionResult(
            score=score,
            category="uncertain_normal",
            accepted=False,
            reason="above_confidence_threshold",
        )
