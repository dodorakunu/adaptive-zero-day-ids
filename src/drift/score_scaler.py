
"""Bounded anomaly score normalization for ADWIN (M04)."""

from math import isfinite
from numbers import Real


def normalize_score(
    score: float,
    upper_bound: float,
) -> float:
    """Map a non-negative anomaly score into [0, 1]."""

    if (
        not isinstance(score, Real)
        or isinstance(score, bool)
        or not isfinite(score)
        or score < 0
    ):
        raise ValueError(
            "Anomaly score must be finite and non-negative"
        )

    if (
        not isinstance(upper_bound, Real)
        or isinstance(upper_bound, bool)
        or not isfinite(upper_bound)
        or upper_bound <= 0
    ):
        raise ValueError(
            "Upper bound must be finite and strictly positive"
        )

    if score >= upper_bound:
        return 1.0

    return float(score / upper_bound)
