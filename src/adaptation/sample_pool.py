"""Post-drift selective normal-sample pool for safe model adaptation (M05)."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.threshold.sample_selector import ConfidenceSampleSelector, SampleSelectionResult


class AdaptationSamplePool:
    """Collect post-drift high-confidence normal vectors while tracking poisoning ratios."""

    def __init__(
        self,
        *,
        selector: ConfidenceSampleSelector,
        max_samples: int,
        input_dim: int,
        preprocessing_id: str,
    ) -> None:
        if not isinstance(selector, ConfidenceSampleSelector):
            raise ValueError("selector must be a ConfidenceSampleSelector instance")
        if type(max_samples) is not int or max_samples <= 0:
            raise ValueError("max_samples must be a positive integer")
        if type(input_dim) is not int or input_dim < 2:
            raise ValueError("input_dim must be an integer >= 2")
        if not isinstance(preprocessing_id, str) or not preprocessing_id.strip():
            raise ValueError("preprocessing_id must be a non-empty string")

        self.selector = selector
        self.max_samples = max_samples
        self.input_dim = input_dim
        self.preprocessing_id = preprocessing_id

        self._vectors: list[NDArray[np.float32]] = []
        self._scores: list[float] = []
        self.total_seen = 0
        self.accepted_count = 0
        self.uncertain_count = 0
        self.anomaly_count = 0

    @property
    def accepted_size(self) -> int:
        return len(self._vectors)

    @property
    def confidence_ratio(self) -> float:
        return self.accepted_count / self.total_seen if self.total_seen > 0 else 0.0

    @property
    def anomaly_ratio(self) -> float:
        return self.anomaly_count / self.total_seen if self.total_seen > 0 else 0.0

    def is_window_ready(self, min_samples: int) -> bool:
        if type(min_samples) is not int or min_samples <= 0:
            raise ValueError("min_samples must be a positive integer")
        return self.total_seen >= min_samples

    def observe(
        self,
        vector: NDArray[np.floating],
        score: float,
        *,
        preprocessing_id: str,
    ) -> SampleSelectionResult:
        """Evaluate one post-drift observation; store vector only if high-confidence normal."""
        if preprocessing_id != self.preprocessing_id:
            raise ValueError(
                f"Preprocessing version mismatch: expected {self.preprocessing_id!r}, got {preprocessing_id!r}"
            )
        arr = np.asarray(vector, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != self.input_dim:
            raise ValueError(f"Expected 1D feature vector of length {self.input_dim}, got shape {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Post-drift feature vector contains non-finite values")

        selection = self.selector.select(score)
        self.total_seen += 1
        self._scores.append(selection.score)
        if len(self._scores) > self.max_samples:
            self._scores.pop(0)

        if selection.category == "high_confidence_normal":
            self.accepted_count += 1
            self._vectors.append(arr.copy())
            if len(self._vectors) > self.max_samples:
                self._vectors.pop(0)
        elif selection.category == "anomaly":
            self.anomaly_count += 1
        else:
            self.uncertain_count += 1

        return selection

    def snapshot_vectors(self) -> NDArray[np.float32]:
        """Return accepted high-confidence normal vectors in chronological order."""
        if not self._vectors:
            return np.empty((0, self.input_dim), dtype=np.float32)
        return np.vstack(self._vectors).astype(np.float32, copy=False)

    def snapshot_scores(self) -> NDArray[np.float64]:
        """Return observed post-drift scores in chronological order."""
        return np.asarray(self._scores, dtype=np.float64)

    def stats(self) -> dict[str, Any]:
        return {
            "total_seen": self.total_seen,
            "accepted_count": self.accepted_count,
            "stored_vectors": self.accepted_size,
            "uncertain_count": self.uncertain_count,
            "anomaly_count": self.anomaly_count,
            "confidence_ratio": self.confidence_ratio,
            "anomaly_ratio": self.anomaly_ratio,
        }

    def clear(self) -> None:
        self._vectors.clear()
        self._scores.clear()
        self.total_seen = 0
        self.accepted_count = 0
        self.uncertain_count = 0
        self.anomaly_count = 0
