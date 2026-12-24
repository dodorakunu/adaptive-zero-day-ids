
"""Adaptive anomaly threshold management (M06)."""

from datetime import datetime, timezone
from hashlib import sha256
from math import isfinite, isclose
from typing import Any
import json

import numpy as np

from src.threshold.decider import ThresholdDecider
from src.threshold.calibrator import DEFAULT_EPSILON


class AdaptiveThresholdManager:
    """Evaluate and propose controlled threshold updates."""

    def __init__(
        self,
        *,
        smoothing_alpha: float = 0.2,
        min_samples: int = 1024,
        min_confidence_ratio: float = 0.80,
        max_anomaly_ratio: float = 0.05,
        enabled: bool = True,
    ) -> None:

        if (
            type(min_samples) is not int
            or min_samples <= 0
        ):
            raise ValueError(
                "min_samples must be positive"
            )

        for name, value in {
            "smoothing_alpha": smoothing_alpha,
            "min_confidence_ratio": min_confidence_ratio,
            "max_anomaly_ratio": max_anomaly_ratio,
        }.items():
            if (
                type(value) not in (int, float)
                or not 0 < value < 1
            ):
                raise ValueError(
                    f"{name} must be between 0 and 1"
                )

        if type(enabled) is not bool:
            raise ValueError("enabled must be boolean")

        self.smoothing_alpha = smoothing_alpha
        self.min_samples = min_samples
        self.min_confidence_ratio = min_confidence_ratio
        self.max_anomaly_ratio = max_anomaly_ratio
        self.enabled = enabled


    @classmethod
    def from_config(
        cls,
        config: dict,
    ) -> "AdaptiveThresholdManager":
        """Create the manager from centralized configuration."""

        return cls(
            smoothing_alpha=config[
                "threshold_smoothing_alpha"
            ],
            min_samples=config[
                "threshold_min_samples"
            ],
            min_confidence_ratio=config[
                "threshold_min_confidence_ratio"
            ],
            max_anomaly_ratio=config[
                "threshold_max_anomaly_ratio"
            ],
            enabled=config[
                "threshold_adaptation"
            ],
        )


    def propose_update(
        self,
        decider: ThresholdDecider,
        raw_scores,
        *,
        drift_detected: bool,
        valid_from_seq: int,
    ) -> dict[str, Any]:
        """Propose a new threshold without mutating the active one."""

        if type(drift_detected) is not bool:
            raise ValueError(
                "drift_detected must be boolean"
            )

        if (
            type(valid_from_seq) is not int
            or valid_from_seq <= decider.valid_from_seq
        ):
            raise ValueError(
                "valid_from_seq must follow the active threshold"
            )

        scores = np.asarray(
            raw_scores,
            dtype=np.float64,
        )

        if scores.ndim != 1:
            raise ValueError(
                "Expected a one-dimensional score array"
            )

        if (
            not np.isfinite(scores).all()
            or np.any(scores < 0)
        ):
            raise ValueError("Invalid reconstruction scores")

        old_threshold = decider.threshold

        result = {
            "status": "skipped",
            "reason": None,
            "old_threshold": old_threshold,
            "candidate_threshold": None,
            "new_threshold": old_threshold,
            "sample_count": int(scores.size),
            "confidence_ratio": None,
            "anomaly_ratio": None,
            "reference_median": None,
            "current_median": None,
            "scale_factor": None,
            "artifact": None,
        }

        # 1. Adaptation switch
        if not self.enabled:
            result["reason"] = "adaptation_disabled"
            return result

        # 2. Drift requirement
        if not drift_detected:
            result["reason"] = "no_drift"
            return result

        # 3. Minimum sample requirement
        if scores.size < self.min_samples:
            result["reason"] = "insufficient_samples"
            return result

        # 4. Confidence and anomaly checks
        confidence_boundary = min(
            decider.confidence_threshold_q95,
            old_threshold,
        )

        confidence_ratio = float(
            np.mean(scores <= confidence_boundary)
        )

        anomaly_ratio = float(
            np.mean(scores > old_threshold)
        )

        result["confidence_ratio"] = confidence_ratio
        result["anomaly_ratio"] = anomaly_ratio

        if anomaly_ratio > self.max_anomaly_ratio:
            result["reason"] = "high_anomaly_ratio"
            return result

        if confidence_ratio < self.min_confidence_ratio:
            result["reason"] = "low_confidence_ratio"
            return result

        # 5. Reference distribution
        metadata = decider.to_dict()

        reference_median = float(
            metadata["calibration_summary"]["median_score"]
        )

        epsilon = float(
            metadata.get("epsilon", DEFAULT_EPSILON)
        )

        if not isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Invalid epsilon")

        current_median = float(np.median(scores))

        result["reference_median"] = reference_median
        result["current_median"] = current_median

        if (
            not isfinite(reference_median)
            or reference_median <= epsilon
            or current_median <= epsilon
        ):
            result["reason"] = "unstable_median"
            return result

        # 6. Estimate the candidate threshold
        scale_factor = (
            current_median / reference_median
        )

        candidate = (
            decider.initial_threshold * scale_factor
        )

        if not isfinite(candidate):
            result["reason"] = "invalid_candidate"
            return result

        result["scale_factor"] = scale_factor
        result["candidate_threshold"] = candidate

        # 7. EMA smoothing
        smoothed = (
            (1 - self.smoothing_alpha) * old_threshold
            + self.smoothing_alpha * candidate
        )

        # 8. Restrict the allowed range
        lower, upper = metadata["allowed_range"]

        lower = max(float(lower), epsilon)
        upper = float(upper)

        if (
            not isfinite(lower)
            or not isfinite(upper)
            or lower > upper
        ):
            raise ValueError("Invalid threshold range")

        new_threshold = float(
            np.clip(smoothed, lower, upper)
        )

        if isclose(
            new_threshold,
            old_threshold,
            rel_tol=1e-9,
            abs_tol=0.0,
        ):
            result["reason"] = "threshold_unchanged"
            return result

        # 9. Create a separate threshold artifact
        previous_threshold_id = decider.threshold_id

        metadata.pop("threshold_id", None)
        metadata.pop("created_at", None)

        metadata.update({
            "method": "median_scaled_quantile_ema",
            "threshold": new_threshold,
            "valid_from_seq": valid_from_seq,
            "previous_threshold_id": previous_threshold_id,
            "adaptation_summary": {
                "sample_count": int(scores.size),
                "confidence_ratio": confidence_ratio,
                "anomaly_ratio": anomaly_ratio,
                "reference_median": reference_median,
                "current_median": current_median,
                "scale_factor": scale_factor,
                "candidate_threshold": candidate,
                "smoothed_threshold": smoothed,
                "smoothing_alpha": self.smoothing_alpha,
                "previous_threshold": old_threshold,
            },
        })

        digest = sha256(
            json.dumps(
                metadata,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()[:12]

        metadata["threshold_id"] = f"thr-{digest}"

        metadata["created_at"] = (
            datetime.now(timezone.utc).isoformat()
        )

        # Validate the new artifact
        ThresholdDecider(metadata)

        result.update({
            "status": "proposed",
            "reason": "update_accepted",
            "new_threshold": new_threshold,
            "artifact": metadata,
        })

        return result
