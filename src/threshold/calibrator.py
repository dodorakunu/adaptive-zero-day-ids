"""Initial anomaly threshold calibration from normal calibration reconstruction scores (M06)."""

from collections.abc import Mapping
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from typing import Any

import numpy as np
from numpy.typing import NDArray

DEFAULT_EPSILON = 1e-8
RECOMMENDED_MIN_CALIBRATION_SAMPLES = 10_000
DEFAULT_TIERED_BOUND_MULTIPLIERS: dict[str, tuple[float, float]] = {
    "high": (0.6, 1.8),
    "mid": (0.6, 1.6),
    "low": (0.7, 1.3),
}
TAM_ADAPTIF_TIERED_QUANTILES: dict[str, float] = {
    "high": 0.999,
    "mid": 0.975,
    "low": 0.880,
}
DENGELI_ADAPTIF_TIERED_QUANTILES: dict[str, float] = {
    "high": 0.9995,
    "mid": 0.980,
    "low": 0.890,
}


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
    tiered_quantiles: Mapping[str, float] | None = None,
    tiered_bound_multipliers: Mapping[str, tuple[float, float]] | None = None,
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
    core: dict[str, Any] = {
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
    if tiered_quantiles is not None:
        if not isinstance(tiered_quantiles, Mapping) or not all(
            k in tiered_quantiles for k in ("low", "mid", "high")
        ):
            raise ValueError("tiered_quantiles must be a mapping with keys 'low', 'mid', and 'high'")
        q_low = tiered_quantiles["low"]
        q_mid = tiered_quantiles["mid"]
        q_high = tiered_quantiles["high"]
        for name, q_val in (("low", q_low), ("mid", q_mid), ("high", q_high)):
            if (
                not isinstance(q_val, (int, float))
                or isinstance(q_val, bool)
                or not (0.0 < float(q_val) < 1.0)
            ):
                raise ValueError(f"tiered_quantiles[{name!r}] must be between 0 and 1")
        q_low_f, q_mid_f, q_high_f = float(q_low), float(q_mid), float(q_high)
        if not (q_low_f <= q_mid_f <= q_high_f):
            raise ValueError("tiered_quantiles must satisfy low <= mid <= high")
        bounds = dict(DEFAULT_TIERED_BOUND_MULTIPLIERS)
        if tiered_bound_multipliers is not None:
            for tier_key in ("low", "mid", "high"):
                if tier_key in tiered_bound_multipliers:
                    lo_m, hi_m = tiered_bound_multipliers[tier_key]
                    if (
                        not isinstance(lo_m, (int, float))
                        or not isinstance(hi_m, (int, float))
                        or isinstance(lo_m, bool)
                        or isinstance(hi_m, bool)
                        or not (0.0 < float(lo_m) <= 1.0 <= float(hi_m))
                    ):
                        raise ValueError(
                            f"Invalid tiered bound multipliers for {tier_key!r}: {(lo_m, hi_m)!r}"
                        )
                    bounds[tier_key] = (float(lo_m), float(hi_m))

        eps_f = float(epsilon)
        tau_low = max(float(np.quantile(scores, q_low_f)), eps_f)
        tau_mid = max(float(np.quantile(scores, q_mid_f)), tau_low)
        tau_high = max(float(np.quantile(scores, q_high_f)), tau_mid)
        core["tiered_thresholds"] = {
            "tau_high": tau_high,
            "tau_mid": tau_mid,
            "tau_low": tau_low,
            "initial_tau_high": tau_high,
            "initial_tau_mid": tau_mid,
            "initial_tau_low": tau_low,
            "initial_reference_median": float(np.median(scores)),
            "quantiles": {
                "high": q_high_f,
                "mid": q_mid_f,
                "low": q_low_f,
            },
            "allowed_ranges": {
                "high": [max(bounds["high"][0] * tau_high, eps_f), bounds["high"][1] * tau_high],
                "mid": [max(bounds["mid"][0] * tau_mid, eps_f), bounds["mid"][1] * tau_mid],
                "low": [max(bounds["low"][0] * tau_low, eps_f), bounds["low"][1] * tau_low],
            },
        }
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
