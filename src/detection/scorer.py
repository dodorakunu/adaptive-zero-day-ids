"""Inference-only anomaly scoring using reconstruction MSE (M03)."""

from math import isfinite

import numpy as np
from numpy.typing import NDArray
import torch

from src.contracts import FeatureVector
from src.detection.autoencoder import SymmetricAutoencoder


class AnomalyScorer:
    """Compute per-sample MSE anomaly scores in eval mode with gradients disabled (SDD 4.2.1)."""

    def __init__(self, model: SymmetricAutoencoder, device: str = "cpu") -> None:
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested for scoring, but CUDA is not available")
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()

    @property
    def input_dim(self) -> int:
        return self.model.input_dim

    def score_batch(self, matrix: NDArray[np.floating], *, batch_size: int = 1024) -> NDArray[np.float64]:
        """Compute per-row MSE scores for a 2D feature matrix."""
        array = np.asarray(matrix, dtype=np.float32)
        if not array.flags.writeable:
            array = np.array(array, dtype=np.float32, copy=True)
        if array.ndim != 2 or array.shape[1] != self.model.input_dim:
            raise ValueError(
                f"Expected 2D matrix with {self.model.input_dim} features, got shape {array.shape}"
            )
        if array.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if not np.isfinite(array).all():
            raise ValueError("Input feature matrix contains non-finite values")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        self.model.eval()
        scores = np.empty(array.shape[0], dtype=np.float64)
        with torch.no_grad():
            for start in range(0, array.shape[0], batch_size):
                stop = min(start + batch_size, array.shape[0])
                tensor = torch.from_numpy(array[start:stop]).to(self.device)
                batch_scores = self.model.reconstruction_error(tensor).cpu().numpy().astype(np.float64)
                if not np.isfinite(batch_scores).all():
                    raise ValueError("Non-finite anomaly score produced during batch inference")
                scores[start:stop] = batch_scores
        return scores

    def score_vector(self, vector: FeatureVector) -> float:
        """Compute scalar MSE anomaly score for a single FeatureVector (SDD 4.2.2)."""
        values = np.asarray(vector.feature_values, dtype=np.float32)
        if not values.flags.writeable:
            values = np.array(values, dtype=np.float32, copy=True)
        if values.ndim != 1 or values.shape[0] != self.model.input_dim:
            raise ValueError(
                f"{vector.record_id}: expected {self.model.input_dim} features, got shape {values.shape}"
            )
        if not np.isfinite(values).all():
            raise ValueError(f"{vector.record_id}: feature vector contains non-finite values")

        self.model.eval()
        with torch.no_grad():
            tensor = torch.from_numpy(values).unsqueeze(0).to(self.device)
            score = float(self.model.reconstruction_error(tensor).item())
        if not isfinite(score):
            raise ValueError(f"{vector.record_id}: non-finite anomaly score")
        return score
