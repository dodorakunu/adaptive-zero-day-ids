
"""Bounded sliding window for adaptive threshold scores (M06)."""

from collections import deque
from math import isfinite
from numbers import Real

import numpy as np
from numpy.typing import NDArray


class ScoreBuffer:
    """Store recent reconstruction scores using a FIFO window."""

    def __init__(
        self,
        capacity: int,
    ) -> None:

        if type(capacity) is not int or capacity <= 0:
            raise ValueError(
                "capacity must be a positive integer"
            )

        self._capacity = capacity

        self._scores: deque[float] = deque(
            maxlen=capacity
        )

        self._total_added = 0
        self._total_evicted = 0

    @property
    def capacity(self) -> int:
        """Maximum number of stored scores."""

        return self._capacity

    @property
    def size(self) -> int:
        """Current number of stored scores."""

        return len(self._scores)

    @property
    def is_empty(self) -> bool:
        """Return whether the buffer is empty."""

        return self.size == 0

    @property
    def is_full(self) -> bool:
        """Return whether the buffer is full."""

        return self.size == self.capacity

    @property
    def fill_ratio(self) -> float:
        """Return the occupied fraction of the buffer."""

        return self.size / self.capacity

    @property
    def total_added(self) -> int:
        """Number of successfully added scores."""

        return self._total_added

    @property
    def total_evicted(self) -> int:
        """Number of automatically removed scores."""

        return self._total_evicted

    @staticmethod
    def _validate_score(score: float) -> None:

        if (
            not isinstance(score, Real)
            or isinstance(score, bool)
            or not isfinite(score)
            or score < 0
        ):
            raise ValueError(
                "score must be finite and non-negative"
            )

    def append(self, score: float) -> None:
        """Append a valid score and evict the oldest if full."""

        self._validate_score(score)

        if self.is_full:
            self._total_evicted += 1

        self._scores.append(float(score))
        self._total_added += 1

    def snapshot(self) -> NDArray[np.float64]:
        """Return an independent array in chronological order."""

        return np.asarray(
            list(self._scores),
            dtype=np.float64,
        )

    def is_ready(self, min_samples: int) -> bool:
        """Check whether enough scores are available."""

        if (
            type(min_samples) is not int
            or min_samples <= 0
            or min_samples > self.capacity
        ):
            raise ValueError(
                "min_samples must be between 1 and capacity"
            )

        return self.size >= min_samples

    def clear(self) -> None:
        """Remove stored scores while preserving counters."""

        self._scores.clear()

    def reset(self) -> None:
        """Remove stored scores and reset all counters."""

        self._scores.clear()
        self._total_added = 0
        self._total_evicted = 0

    def __len__(self) -> int:

        return self.size

    def statistics(self) -> dict:
        """Return descriptive buffer statistics."""

        scores = self.snapshot()

        return {
            "capacity": self.capacity,
            "size": self.size,
            "fill_ratio": self.fill_ratio,
            "is_full": self.is_full,
            "total_added": self.total_added,
            "total_evicted": self.total_evicted,
            "min_score": (
                float(np.min(scores))
                if scores.size else None
            ),
            "max_score": (
                float(np.max(scores))
                if scores.size else None
            ),
            "mean_score": (
                float(np.mean(scores))
                if scores.size else None
            ),
            "median_score": (
                float(np.median(scores))
                if scores.size else None
            ),
            "std_score": (
                float(np.std(scores))
                if scores.size else None
            ),
        }
