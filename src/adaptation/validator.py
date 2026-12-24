"""Candidate model validation and acceptance policy per SDD Table 8 (M05)."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch

from src.detection.autoencoder import SymmetricAutoencoder


@dataclass(frozen=True, slots=True)
class ValidationPolicy:
    """Safety gates governing whether a post-drift candidate model is activated."""

    max_anomaly_ratio: float = 0.05
    min_confidence_ratio: float = 0.80
    min_accepted_samples: int = 64
    max_post_drift_loss_ratio: float = 0.90
    max_anchor_loss_ratio: float = 1.25
    max_anchor_fpr: float = 0.015

    def __post_init__(self) -> None:
        for name in ("max_anomaly_ratio", "min_confidence_ratio", "max_anchor_fpr"):
            val = getattr(self, name)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not (0.0 < val < 1.0):
                raise ValueError(f"{name} must be between 0 and 1")
        if type(self.min_accepted_samples) is not int or self.min_accepted_samples < 10:
            raise ValueError("min_accepted_samples must be an integer >= 10")
        for name in ("max_post_drift_loss_ratio", "max_anchor_loss_ratio"):
            val = getattr(self, name)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be a finite positive number")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ValidationPolicy":
        return cls(
            max_anomaly_ratio=float(config.get("threshold_max_anomaly_ratio", 0.05)),
            min_confidence_ratio=float(config.get("threshold_min_confidence_ratio", 0.80)),
        )


@dataclass(frozen=True, slots=True)
class ValidationDecision:
    """Outcome of M05 candidate validation suitable for UpdateEvent.validation_summary."""

    accepted: bool
    reason: str
    summary: dict[str, Any]


class CandidateValidator:
    """Enforce poisoning, stability, post-drift improvement, and anti-forgetting gates."""

    def __init__(self, policy: ValidationPolicy | None = None) -> None:
        self.policy = policy if policy is not None else ValidationPolicy()

    def validate_window(
        self,
        window_stats: Mapping[str, Any],
        *,
        accepted_vectors_count: int,
    ) -> ValidationDecision:
        """Verify that the post-drift window is safe to adapt on (not an attack burst)."""
        total_seen = int(window_stats.get("total_seen", accepted_vectors_count))
        anomaly_ratio = float(window_stats.get("anomaly_ratio", 0.0))
        confidence_ratio = float(window_stats.get("confidence_ratio", 1.0))

        summary: dict[str, Any] = {
            "stage": "window_check",
            "total_seen": total_seen,
            "accepted_vectors_count": int(accepted_vectors_count),
            "anomaly_ratio": anomaly_ratio,
            "confidence_ratio": confidence_ratio,
            "max_anomaly_ratio": self.policy.max_anomaly_ratio,
            "min_confidence_ratio": self.policy.min_confidence_ratio,
            "min_accepted_samples": self.policy.min_accepted_samples,
        }

        if not isfinite(anomaly_ratio) or anomaly_ratio > self.policy.max_anomaly_ratio:
            return ValidationDecision(False, "high_anomaly_ratio", summary)

        if not isfinite(confidence_ratio) or confidence_ratio < self.policy.min_confidence_ratio:
            return ValidationDecision(False, "low_confidence_ratio", summary)

        if accepted_vectors_count < self.policy.min_accepted_samples:
            return ValidationDecision(False, "insufficient_accepted_samples", summary)

        return ValidationDecision(True, "window_accepted", summary)

    @staticmethod
    def _has_finite_parameters(model: SymmetricAutoencoder) -> bool:
        return all(bool(torch.isfinite(param).all().item()) for param in model.parameters())

    def validate_candidate(
        self,
        *,
        candidate_model: SymmetricAutoencoder,
        active_post_drift_scores: NDArray[np.floating],
        candidate_post_drift_scores: NDArray[np.floating],
        candidate_threshold: float,
        active_anchor_scores: NDArray[np.floating] | None = None,
        candidate_anchor_scores: NDArray[np.floating] | None = None,
    ) -> ValidationDecision:
        """Validate candidate weights, post-drift loss, threshold sanity, and anchor retention."""
        weights_finite = self._has_finite_parameters(candidate_model)

        act_pd = np.asarray(active_post_drift_scores, dtype=np.float64)
        cand_pd = np.asarray(candidate_post_drift_scores, dtype=np.float64)
        if act_pd.ndim != 1 or act_pd.size == 0 or cand_pd.shape != act_pd.shape:
            raise ValueError("Post-drift validation score arrays must be non-empty and shape-matched")

        summary: dict[str, Any] = {
            "stage": "candidate_check",
            "weights_finite": weights_finite,
            "post_drift_val_samples": int(act_pd.size),
            "candidate_threshold": float(candidate_threshold) if isfinite(candidate_threshold) else None,
        }

        if not weights_finite:
            return ValidationDecision(False, "non_finite_weights", summary)

        if not np.isfinite(cand_pd).all() or np.any(cand_pd < 0):
            return ValidationDecision(False, "non_finite_candidate_scores", summary)

        if (
            not isinstance(candidate_threshold, (int, float))
            or isinstance(candidate_threshold, bool)
            or not isfinite(candidate_threshold)
            or candidate_threshold <= 0
        ):
            return ValidationDecision(False, "invalid_candidate_threshold", summary)

        active_pd_loss = float(np.mean(act_pd))
        candidate_pd_loss = float(np.mean(cand_pd))
        pd_ratio = (
            candidate_pd_loss / active_pd_loss
            if active_pd_loss > 0
            else (1.0 if candidate_pd_loss == 0 else float("inf"))
        )

        summary.update(
            {
                "active_post_drift_loss": active_pd_loss,
                "candidate_post_drift_loss": candidate_pd_loss,
                "post_drift_loss_ratio": pd_ratio if isfinite(pd_ratio) else None,
                "max_post_drift_loss_ratio": self.policy.max_post_drift_loss_ratio,
            }
        )

        if not isfinite(pd_ratio) or pd_ratio > self.policy.max_post_drift_loss_ratio:
            return ValidationDecision(False, "post_drift_loss_degraded", summary)

        # Catastrophic-forgetting check on anchor / previous-distribution samples (when available)
        if active_anchor_scores is not None and candidate_anchor_scores is not None:
            act_anc = np.asarray(active_anchor_scores, dtype=np.float64)
            cand_anc = np.asarray(candidate_anchor_scores, dtype=np.float64)
            if act_anc.size > 0:
                if cand_anc.shape != act_anc.shape:
                    raise ValueError("Anchor score arrays must be shape-matched")
                if not np.isfinite(cand_anc).all() or np.any(cand_anc < 0):
                    return ValidationDecision(False, "non_finite_anchor_scores", summary)

                active_anc_loss = float(np.mean(act_anc))
                candidate_anc_loss = float(np.mean(cand_anc))
                anc_ratio = (
                    candidate_anc_loss / active_anc_loss
                    if active_anc_loss > 0
                    else (1.0 if candidate_anc_loss == 0 else float("inf"))
                )
                candidate_anc_fpr = float(np.mean(cand_anc > candidate_threshold))

                summary.update(
                    {
                        "anchor_val_samples": int(act_anc.size),
                        "active_anchor_loss": active_anc_loss,
                        "candidate_anchor_loss": candidate_anc_loss,
                        "anchor_loss_ratio": anc_ratio if isfinite(anc_ratio) else None,
                        "max_anchor_loss_ratio": self.policy.max_anchor_loss_ratio,
                        "candidate_anchor_fpr": candidate_anc_fpr,
                        "max_anchor_fpr": self.policy.max_anchor_fpr,
                    }
                )

                if not isfinite(anc_ratio) or anc_ratio > self.policy.max_anchor_loss_ratio:
                    return ValidationDecision(False, "catastrophic_forgetting_loss", summary)

                if candidate_anc_fpr > self.policy.max_anchor_fpr:
                    return ValidationDecision(False, "catastrophic_forgetting_fpr", summary)

        return ValidationDecision(True, "candidate_accepted", summary)
