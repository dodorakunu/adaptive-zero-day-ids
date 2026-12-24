"""Bounded normal-traffic replay buffer for catastrophic-forgetting prevention (M05)."""

from math import isfinite
from typing import Any

import numpy as np
from numpy.typing import NDArray


class ReplayBuffer:
    """Store bounded high-confidence normal feature vectors with optional immutable anchors."""

    def __init__(
        self,
        *,
        capacity: int,
        input_dim: int,
        preprocessing_id: str,
        anchor_ratio: float = 0.25,
        seed: int = 42,
    ) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        if type(input_dim) is not int or input_dim < 2:
            raise ValueError("input_dim must be an integer >= 2")
        if not isinstance(preprocessing_id, str) or not preprocessing_id.strip():
            raise ValueError("preprocessing_id must be a non-empty string")
        if (
            not isinstance(anchor_ratio, (int, float))
            or isinstance(anchor_ratio, bool)
            or not isfinite(anchor_ratio)
            or not (0.0 <= anchor_ratio <= 1.0)
        ):
            raise ValueError("anchor_ratio must be between 0 and 1")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")

        self.capacity = capacity
        self.input_dim = input_dim
        self.preprocessing_id = preprocessing_id
        self.anchor_ratio = float(anchor_ratio)
        self.seed = seed

        self.anchor_capacity = int(round(capacity * self.anchor_ratio))
        if self.anchor_ratio > 0.0 and self.anchor_capacity == 0 and capacity > 1:
            self.anchor_capacity = 1
        self.dynamic_capacity = capacity - self.anchor_capacity

        self._anchor = np.empty((0, input_dim), dtype=np.float32)
        self._dynamic = np.empty((self.dynamic_capacity, input_dim), dtype=np.float32)
        self._dynamic_size = 0
        self._dynamic_cursor = 0
        self._total_added = 0
        self._rng = np.random.default_rng(seed)

    def _validate_preprocessing(self, preprocessing_id: str) -> None:
        if preprocessing_id != self.preprocessing_id:
            raise ValueError(
                f"Preprocessing version mismatch: expected {self.preprocessing_id!r}, got {preprocessing_id!r}"
            )

    def _validate_matrix(self, matrix: NDArray[np.floating]) -> NDArray[np.float32]:
        arr = np.asarray(matrix, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected feature matrix with width {self.input_dim}, got shape {arr.shape}"
            )
        if arr.shape[0] > 0 and not np.isfinite(arr).all():
            raise ValueError("ReplayBuffer cannot store non-finite feature values")
        return arr

    @property
    def anchor_size(self) -> int:
        return int(self._anchor.shape[0])

    @property
    def dynamic_size(self) -> int:
        return self._dynamic_size

    @property
    def size(self) -> int:
        return self.anchor_size + self.dynamic_size

    @property
    def is_empty(self) -> bool:
        return self.size == 0

    @property
    def total_added(self) -> int:
        return self._total_added

    def seed_anchor(
        self,
        matrix: NDArray[np.floating],
        *,
        preprocessing_id: str,
    ) -> int:
        """Populate protected initial-distribution anchor samples (deterministically subsampled)."""
        self._validate_preprocessing(preprocessing_id)
        arr = self._validate_matrix(matrix)
        if arr.shape[0] == 0 or self.anchor_capacity == 0:
            return 0

        if arr.shape[0] <= self.anchor_capacity:
            chosen = arr.copy()
        else:
            rng = np.random.default_rng(self.seed)
            indices = np.sort(rng.choice(arr.shape[0], size=self.anchor_capacity, replace=False))
            chosen = arr[indices].copy()

        self._anchor = chosen
        return self.anchor_size

    def add(
        self,
        vector: NDArray[np.floating],
        *,
        preprocessing_id: str,
    ) -> None:
        """Append one verified high-confidence normal feature vector to the dynamic ring."""
        self._validate_preprocessing(preprocessing_id)
        arr = self._validate_matrix(vector)
        if arr.shape[0] != 1:
            raise ValueError("add() expects a single 1D feature vector")
        if self.dynamic_capacity == 0:
            return

        self._dynamic[self._dynamic_cursor] = arr[0]
        self._dynamic_cursor = (self._dynamic_cursor + 1) % self.dynamic_capacity
        if self._dynamic_size < self.dynamic_capacity:
            self._dynamic_size += 1
        self._total_added += 1

    def add_batch(
        self,
        matrix: NDArray[np.floating],
        *,
        preprocessing_id: str,
    ) -> int:
        """Append a batch of high-confidence normal vectors to the dynamic ring."""
        self._validate_preprocessing(preprocessing_id)
        arr = self._validate_matrix(matrix)
        if arr.shape[0] == 0 or self.dynamic_capacity == 0:
            return 0

        count = int(arr.shape[0])
        if count >= self.dynamic_capacity:
            self._dynamic[:] = arr[-self.dynamic_capacity :]
            self._dynamic_size = self.dynamic_capacity
            self._dynamic_cursor = 0
        else:
            end = self._dynamic_cursor + count
            if end <= self.dynamic_capacity:
                self._dynamic[self._dynamic_cursor : end] = arr
            else:
                first_part = self.dynamic_capacity - self._dynamic_cursor
                self._dynamic[self._dynamic_cursor :] = arr[:first_part]
                self._dynamic[: count - first_part] = arr[first_part:]
            self._dynamic_cursor = end % self.dynamic_capacity
            self._dynamic_size = min(self.dynamic_capacity, self._dynamic_size + count)

        self._total_added += count
        return count

    def anchor_snapshot(self) -> NDArray[np.float32]:
        """Return an immutable copy of the anchor samples."""
        return self._anchor.copy()

    def dynamic_snapshot(self) -> NDArray[np.float32]:
        """Return dynamic samples in chronological insertion order."""
        if self._dynamic_size == 0:
            return np.empty((0, self.input_dim), dtype=np.float32)
        if self._dynamic_size < self.dynamic_capacity:
            return self._dynamic[: self._dynamic_size].copy()
        return np.vstack(
            [self._dynamic[self._dynamic_cursor :], self._dynamic[: self._dynamic_cursor]]
        ).astype(np.float32, copy=False)

    def snapshot(self) -> NDArray[np.float32]:
        """Return all stored samples (anchors followed by dynamic ring)."""
        dyn = self.dynamic_snapshot()
        if self.anchor_size == 0:
            return dyn
        if dyn.shape[0] == 0:
            return self._anchor.copy()
        return np.vstack([self._anchor, dyn]).astype(np.float32, copy=False)

    def sample(
        self,
        count: int,
        *,
        rng: np.random.Generator | None = None,
        include_anchors: bool = True,
    ) -> NDArray[np.float32]:
        """Draw up to `count` samples without replacement (capped at available size)."""
        if type(count) is not int or count <= 0:
            raise ValueError("count must be a positive integer")

        pool = self.snapshot() if include_anchors else self.dynamic_snapshot()
        if pool.shape[0] == 0:
            return np.empty((0, self.input_dim), dtype=np.float32)

        take = min(count, int(pool.shape[0]))
        generator = rng if rng is not None else self._rng
        indices = generator.choice(pool.shape[0], size=take, replace=False)
        return pool[indices].copy()

    def clear_dynamic(self) -> None:
        """Clear dynamic ring while preserving anchor samples."""
        self._dynamic_size = 0
        self._dynamic_cursor = 0

    def clear(self) -> None:
        """Clear both anchor and dynamic samples."""
        self._anchor = np.empty((0, self.input_dim), dtype=np.float32)
        self.clear_dynamic()

    def summary(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "anchor_capacity": self.anchor_capacity,
            "dynamic_capacity": self.dynamic_capacity,
            "anchor_size": self.anchor_size,
            "dynamic_size": self.dynamic_size,
            "size": self.size,
            "total_added": self._total_added,
            "preprocessing_id": self.preprocessing_id,
        }
