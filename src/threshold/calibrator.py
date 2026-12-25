"""Initial anomaly threshold calibration from normal calibration reconstruction scores (M06)."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from typing import Any

import numpy as np
from numpy.typing import NDArray

DEFAULT_EPSILON = 1e-8
RECOMMENDED_MIN_CALIBRATION_SAMPLES = 10_000


def _validate_scores(scores: NDArray[np.floating]) -> NDArray[np.float64]:
    array = np.asarray(scores, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("Calibration scores must be a non-empty 1D array")
    if not np.isfinite(array).all():
        raise ValueError("Calibration scores must all be finite")
    if (array < 0).any():
        raise ValueError("Reconstruction MSE scores must be non-negative")
    return array


def calibrate_initial_threshold(
    calibration_scores: NDArray[np.floating],
    *,
    model_id: str,
    quantile: float = 0.995,
    confidence_quantile: float = 0.95,
    epsilon: float = DEFAULT_EPSILON,
    valid_from_seq: int = 0,
) -> dict[str, Any]:
    """Compute initial threshold tau_0 = max(Q_q(s_normal), epsilon) per SDD 4.5 and Table 9."""
    if not model_id:
        raise ValueError("model_id is required for threshold calibration")
    if not (isinstance(quantile, (int, float)) and not isinstance(quantile, bool) and 0 < quantile < 1):
        raise ValueError("quantile must be between 0 and 1")
    if not (
        isinstance(confidence_quantile, (int, float))
        and not isinstance(confidence_quantile, bool)
        and 0 < confidence_quantile < 1
    ):
        raise ValueError("confidence_quantile must be between 0 and 1")
    if not (isinstance(epsilon, (int, float)) and not isinstance(epsilon, bool) and 0 < epsilon < float("inf")):
        raise ValueError("epsilon must be a finite positive number")
    if type(valid_from_seq) is not int or valid_from_seq < 0:
        raise ValueError("valid_from_seq must be a non-negative integer")

    scores = _validate_scores(calibration_scores)
    raw_quantile = float(np.quantile(scores, quantile))
    tau_0 = max(raw_quantile, float(epsilon))
    q_conf = float(np.quantile(scores, confidence_quantile))
    adwin_upper = max(float(np.quantile(scores, 0.999)), float(epsilon))
    sample_count = int(scores.size)
    reliability_warning = (
        None
        if sample_count >= RECOMMENDED_MIN_CALIBRATION_SAMPLES
        else (
            f"Calibration sample count ({sample_count}) is below the SDD Table 9 "
            f"recommended minimum ({RECOMMENDED_MIN_CALIBRATION_SAMPLES})."
        )
    )

    if not isfinite(tau_0):
        raise ValueError("Computed threshold is not finite")

    created_at = datetime.now(timezone.utc).isoformat()
    core = {
        "artifact_version": 1,
        "method": "empirical_quantile",
        "model_id": model_id,
        "quantile": float(quantile),
        "epsilon": float(epsilon),
        "threshold": tau_0,
        "initial_threshold": tau_0,
        "allowed_range": [0.5 * tau_0, 2.0 * tau_0],
        "confidence_threshold_q95": q_conf,
        "adwin_scale_upper_bound": adwin_upper,
        "valid_from_seq": valid_from_seq,
        "calibration_summary": {
            "sample_count": sample_count,
            "raw_quantile_score": raw_quantile,
            "mean_score": float(np.mean(scores)),
            "median_score": float(np.median(scores)),
            "max_score": float(np.max(scores)),
            "calibration_anomaly_rate": float(np.mean(scores > tau_0)),
            "reliability_warning": reliability_warning,
        },
    }
    if confidence_quantile != 0.95:
        core["confidence_quantile"] = float(confidence_quantile)
    digest = sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()[:12]
    return {
        "threshold_id": f"thr-{digest}",
        "created_at": created_at,
        **core,
    }


def create_fixed_carryover_threshold(
    previous_metadata: dict[str, Any],
    *,
    model_id: str,
    valid_from_seq: int = 0,
) -> dict[str, Any]:
    """Create a fixed_carryover threshold artifact bound to a newly adapted model_id (SDD E3)."""
    if not model_id or not isinstance(model_id, str):
        raise ValueError("model_id must be a non-empty string")
    if type(valid_from_seq) is not int or valid_from_seq < 0:
        raise ValueError("valid_from_seq must be a non-negative integer")

    previous_id = previous_metadata.get("threshold_id")
    core = {
        k: v
        for k, v in json.loads(json.dumps(previous_metadata, allow_nan=False)).items()
        if k not in ("threshold_id", "created_at")
    }
    core["method"] = "fixed_carryover"
    core["model_id"] = model_id
    core["valid_from_seq"] = valid_from_seq
    if previous_id:
        core["previous_threshold_id"] = str(previous_id)

    digest = sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()[:12]
    return {
        "threshold_id": f"thr-{digest}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        **core,
    }
