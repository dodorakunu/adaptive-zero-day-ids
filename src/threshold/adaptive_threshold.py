
"""Adaptive anomaly threshold management (M06)."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from math import ceil, isclose, isfinite
from typing import Any, Literal
import json

import numpy as np
from numpy.typing import NDArray

from src.threshold.decider import ThresholdDecider
from src.threshold.calibrator import DEFAULT_EPSILON, DEFAULT_TIERED_BOUND_MULTIPLIERS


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


TieredUpdateMode = Literal["hybrid", "median_scaled", "quantile"]


def _enforce_monotonic_tiers(
    tau_low: float,
    tau_mid: float,
    tau_high: float,
    epsilon: float = DEFAULT_EPSILON,
) -> tuple[float, float, float]:
    """Guarantee 0 < epsilon <= tau_low <= tau_mid <= tau_high without exceeding upper bounds."""
    eps = float(epsilon)
    h = max(float(tau_high), eps)
    m = max(min(float(tau_mid), h), eps)
    l = max(min(float(tau_low), m), eps)
    return l, m, h


def _min_quantile_samples(quantile: float) -> int:
    """Minimum clean samples needed for a stable empirical upper quantile estimate."""
    tail_prob = max(1.0 - float(quantile), 1e-6)
    return max(64, int(ceil(5.0 / tail_prob)))


@dataclass(frozen=True, slots=True)
class TieredAdaptationPolicy:
    """Per-tier asymmetric adaptation policy for Red (high), Orange (mid), and Yellow (low)."""

    alpha_high: float = 0.12
    alpha_mid: float = 0.18
    alpha_low: float = 0.12
    max_step_high: float = 0.10
    max_step_mid: float = 0.10
    max_step_low: float = 0.08
    bounds_high: tuple[float, float] = DEFAULT_TIERED_BOUND_MULTIPLIERS["high"]
    bounds_mid: tuple[float, float] = DEFAULT_TIERED_BOUND_MULTIPLIERS["mid"]
    bounds_low: tuple[float, float] = DEFAULT_TIERED_BOUND_MULTIPLIERS["low"]
    update_mode: TieredUpdateMode = "median_scaled"
    min_samples: int = 1024
    min_confidence_ratio: float = 0.70
    max_anomaly_ratio: float = 0.02
    freeze_on_confirmed_burst: bool = True
    min_burst_alarms_to_freeze: int = 1
    enabled: bool = True
    epsilon: float = DEFAULT_EPSILON

    def __post_init__(self) -> None:
        for name in (
            "alpha_high",
            "alpha_mid",
            "alpha_low",
            "max_step_high",
            "max_step_mid",
            "max_step_low",
            "min_confidence_ratio",
            "max_anomaly_ratio",
        ):
            val = getattr(self, name)
            if (
                not isinstance(val, (int, float))
                or isinstance(val, bool)
                or not isfinite(val)
                or not (0.0 < float(val) < 1.0)
            ):
                raise ValueError(f"{name} must be between 0 and 1, got {val!r}")
        for name in ("bounds_high", "bounds_mid", "bounds_low"):
            pair = getattr(self, name)
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(f"{name} must be a (lower_mult, upper_mult) tuple")
            lo, hi = pair
            if (
                not isinstance(lo, (int, float))
                or not isinstance(hi, (int, float))
                or isinstance(lo, bool)
                or isinstance(hi, bool)
                or not (isfinite(lo) and isfinite(hi))
                or not (0.0 < float(lo) <= 1.0 <= float(hi))
            ):
                raise ValueError(f"{name} must satisfy 0 < lower <= 1 <= upper, got {pair!r}")
        if self.update_mode not in ("hybrid", "median_scaled", "quantile"):
            raise ValueError(f"Unsupported update_mode: {self.update_mode!r}")
        if type(self.min_samples) is not int or self.min_samples <= 0:
            raise ValueError("min_samples must be a positive integer")
        if type(self.min_burst_alarms_to_freeze) is not int or self.min_burst_alarms_to_freeze <= 0:
            raise ValueError("min_burst_alarms_to_freeze must be a positive integer")
        for flag in ("freeze_on_confirmed_burst", "enabled"):
            if type(getattr(self, flag)) is not bool:
                raise ValueError(f"{flag} must be a boolean")
        if (
            not isinstance(self.epsilon, (int, float))
            or isinstance(self.epsilon, bool)
            or not isfinite(self.epsilon)
            or self.epsilon <= 0
        ):
            raise ValueError("epsilon must be a finite positive number")

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        **overrides: Any,
    ) -> "TieredAdaptationPolicy":
        """Build a per-tier adaptation policy seeded from centralized configuration."""
        base_alpha = float(config["threshold_smoothing_alpha"])
        alpha_mid = min(max(base_alpha, 1e-4), 0.99)
        alpha_high = min(max(round(base_alpha * 0.6, 6), 1e-4), 0.99)
        alpha_low = min(max(round(base_alpha * 0.6, 6), 1e-4), 0.99)
        params: dict[str, Any] = {
            "alpha_high": alpha_high,
            "alpha_mid": alpha_mid,
            "alpha_low": alpha_low,
            "min_samples": int(config["threshold_min_samples"]),
            "min_confidence_ratio": float(config["threshold_min_confidence_ratio"]),
            "max_anomaly_ratio": float(config["threshold_max_anomaly_ratio"]),
            "enabled": bool(config["threshold_adaptation"]),
        }
        params.update(overrides)
        return cls(**params)

    def alpha_for(self, tier: Literal["low", "mid", "high"]) -> float:
        return float(getattr(self, f"alpha_{tier}"))

    def max_step_for(self, tier: Literal["low", "mid", "high"]) -> float:
        return float(getattr(self, f"max_step_{tier}"))

    def bounds_for(self, tier: Literal["low", "mid", "high"]) -> tuple[float, float]:
        return getattr(self, f"bounds_{tier}")


class AdaptiveTieredThresholdManager:
    """Safe, anti-poisoning-gated adaptive manager for 3-tier (Red/Orange/Yellow) thresholds."""

    def __init__(self, policy: TieredAdaptationPolicy | None = None) -> None:
        self.policy = policy if policy is not None else TieredAdaptationPolicy()

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        **overrides: Any,
    ) -> "AdaptiveTieredThresholdManager":
        return cls(TieredAdaptationPolicy.from_config(config, **overrides))

    def build_initial_state(
        self,
        *,
        tau_high: float,
        tau_mid: float,
        tau_low: float,
        quantiles: Mapping[str, float] | None = None,
        initial_thresholds: Mapping[str, float] | None = None,
        allowed_ranges: Mapping[str, Any] | None = None,
        initial_reference_median: float | None = None,
    ) -> dict[str, Any]:
        """Construct a normalized tiered_thresholds state dictionary."""
        eps = float(self.policy.epsilon)
        tl, tm, th = _enforce_monotonic_tiers(tau_low, tau_mid, tau_high, eps)
        init_src = initial_thresholds or {}
        init_l = float(init_src.get("tau_low", tl))
        init_m = float(init_src.get("tau_mid", tm))
        init_h = float(init_src.get("tau_high", th))
        init_l, init_m, init_h = _enforce_monotonic_tiers(init_l, init_m, init_h, eps)

        ranges: dict[str, list[float]] = {}
        for key, init_val in (("low", init_l), ("mid", init_m), ("high", init_h)):
            if allowed_ranges is not None and key in allowed_ranges:
                lo_r, hi_r = allowed_ranges[key]
                lo_f = max(float(lo_r), eps)
                hi_f = max(float(hi_r), lo_f)
                ranges[key] = [lo_f, hi_f]
            else:
                lo_m, hi_m = self.policy.bounds_for(key)  # type: ignore[arg-type]
                ranges[key] = [max(lo_m * init_val, eps), hi_m * init_val]

        state: dict[str, Any] = {
            "tau_high": th,
            "tau_mid": tm,
            "tau_low": tl,
            "initial_tau_high": init_h,
            "initial_tau_mid": init_m,
            "initial_tau_low": init_l,
            "allowed_ranges": ranges,
        }
        if (
            initial_reference_median is not None
            and isfinite(float(initial_reference_median))
            and float(initial_reference_median) > 0
        ):
            state["initial_reference_median"] = float(initial_reference_median)
        if quantiles is not None and all(k in quantiles for k in ("low", "mid", "high")):
            state["quantiles"] = {
                "high": float(quantiles["high"]),
                "mid": float(quantiles["mid"]),
                "low": float(quantiles["low"]),
            }
        return state

    def _normalize_tiered_state(
        self,
        tiered_state: Mapping[str, Any],
        *,
        quantiles_override: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        quantiles = quantiles_override or tiered_state.get("quantiles")
        initial_src = {
            "tau_high": tiered_state.get("initial_tau_high", tiered_state["tau_high"]),
            "tau_mid": tiered_state.get("initial_tau_mid", tiered_state["tau_mid"]),
            "tau_low": tiered_state.get("initial_tau_low", tiered_state["tau_low"]),
        }
        ref_med = tiered_state.get("initial_reference_median")
        return self.build_initial_state(
            tau_high=float(tiered_state["tau_high"]),
            tau_mid=float(tiered_state["tau_mid"]),
            tau_low=float(tiered_state["tau_low"]),
            quantiles=quantiles if isinstance(quantiles, Mapping) else None,
            initial_thresholds=initial_src,
            allowed_ranges=(
                tiered_state.get("allowed_ranges")
                if isinstance(tiered_state.get("allowed_ranges"), Mapping)
                else None
            ),
            initial_reference_median=float(ref_med) if ref_med is not None else None,
        )

    def _estimate_candidates(
        self,
        scores: NDArray[np.float64],
        *,
        state: Mapping[str, Any],
        reference_median: float | None,
    ) -> tuple[dict[str, float], dict[str, str], float | None, float]:
        """Compute per-tier target thresholds according to policy.update_mode."""
        eps = float(self.policy.epsilon)
        current_median = float(np.median(scores))
        scale_factor: float | None = None
        if (
            reference_median is not None
            and isfinite(reference_median)
            and reference_median > eps
            and isfinite(current_median)
            and current_median > eps
        ):
            scale_factor = current_median / float(reference_median)

        quantiles = state.get("quantiles")
        has_quantiles = isinstance(quantiles, Mapping) and all(
            k in quantiles for k in ("low", "mid", "high")
        )
        mode = self.policy.update_mode
        if mode == "quantile" and not has_quantiles:
            raise ValueError("update_mode='quantile' requires tiered quantiles ('low', 'mid', 'high')")

        candidates: dict[str, float] = {}
        sources: dict[str, str] = {}
        n = int(scores.size)

        for key in ("low", "mid", "high"):
            init_val = float(state[f"initial_tau_{key}"])
            use_quantile = False
            if mode == "quantile":
                use_quantile = True
            elif mode == "hybrid" and has_quantiles:
                q_val = float(quantiles[key])
                if n >= _min_quantile_samples(q_val):
                    use_quantile = True

            if use_quantile and has_quantiles:
                q_val = float(quantiles[key])
                candidates[key] = max(float(np.quantile(scores, q_val)), eps)
                sources[key] = "empirical_quantile"
            elif scale_factor is not None:
                candidates[key] = max(init_val * scale_factor, eps)
                sources[key] = "median_scaled"
            elif has_quantiles:
                q_val = float(quantiles[key])
                candidates[key] = max(float(np.quantile(scores, q_val)), eps)
                sources[key] = "empirical_quantile_fallback"
            else:
                candidates[key] = init_val
                sources[key] = "unchanged_fallback"

        return candidates, sources, scale_factor, current_median

    def _apply_tiered_step(
        self,
        *,
        state: Mapping[str, Any],
        candidates: Mapping[str, float],
        candidate_sources: Mapping[str, str],
    ) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
        """Apply per-tier EMA, step-size cap, safety bounds, and monotonicity."""
        eps = float(self.policy.epsilon)
        bounded: dict[str, float] = {}
        details: dict[str, dict[str, Any]] = {}

        for key in ("low", "mid", "high"):
            old_val = float(state[f"tau_{key}"])
            cand_val = float(candidates[key])
            alpha = self.policy.alpha_for(key)  # type: ignore[arg-type]
            max_step = self.policy.max_step_for(key)  # type: ignore[arg-type]
            lo_bound, hi_bound = state["allowed_ranges"][key]
            lo_bound = max(float(lo_bound), eps)
            hi_bound = max(float(hi_bound), lo_bound)

            smoothed = (1.0 - alpha) * old_val + alpha * cand_val
            step_low = old_val * (1.0 - max_step)
            step_high = old_val * (1.0 + max_step)
            stepped = float(np.clip(smoothed, step_low, step_high))
            clamped = float(np.clip(stepped, lo_bound, hi_bound))

            bounded[key] = clamped
            details[key] = {
                "previous": old_val,
                "candidate": cand_val,
                "candidate_source": candidate_sources[key],
                "alpha": alpha,
                "max_step_ratio": max_step,
                "smoothed": smoothed,
                "stepped": stepped,
                "allowed_range": [lo_bound, hi_bound],
                "bounded_pre_monotonic": clamped,
            }

        new_l, new_m, new_h = _enforce_monotonic_tiers(
            bounded["low"], bounded["mid"], bounded["high"], eps
        )
        final_vals = {"low": new_l, "mid": new_m, "high": new_h}
        for key in ("low", "mid", "high"):
            details[key]["new"] = final_vals[key]
        return final_vals, details

    def propose_update(
        self,
        decider: ThresholdDecider,
        current_tiered: Mapping[str, Any],
        raw_scores: Any,
        *,
        drift_detected: bool,
        valid_from_seq: int,
        confirmed_burst_alarms: int = 0,
        quantiles: Mapping[str, float] | None = None,
        sync_primary_threshold: bool = False,
    ) -> dict[str, Any]:
        """Propose a safe, anti-poisoning-gated tiered threshold update without mutating state."""
        if type(drift_detected) is not bool:
            raise ValueError("drift_detected must be boolean")
        if type(valid_from_seq) is not int or valid_from_seq < decider.valid_from_seq:
            raise ValueError("valid_from_seq must not precede the active threshold")
        if type(confirmed_burst_alarms) is not int or confirmed_burst_alarms < 0:
            raise ValueError("confirmed_burst_alarms must be a non-negative integer")

        scores = np.asarray(raw_scores, dtype=np.float64)
        if scores.ndim != 1:
            raise ValueError("Expected a one-dimensional score array")
        if scores.size > 0 and (not np.isfinite(scores).all() or np.any(scores < 0)):
            raise ValueError("Invalid reconstruction scores")

        state = self._normalize_tiered_state(current_tiered, quantiles_override=quantiles)
        old_tiered = {
            "tau_high": float(state["tau_high"]),
            "tau_mid": float(state["tau_mid"]),
            "tau_low": float(state["tau_low"]),
        }

        result: dict[str, Any] = {
            "status": "skipped",
            "reason": None,
            "old_tiered_thresholds": dict(old_tiered),
            "new_tiered_thresholds": dict(old_tiered),
            "sample_count": int(scores.size),
            "confirmed_burst_alarms": confirmed_burst_alarms,
            "confidence_ratio": None,
            "anomaly_ratio": None,
            "reference_median": None,
            "current_median": None,
            "scale_factor": None,
            "tier_details": None,
            "tiered_state": state,
            "artifact": None,
        }

        if not self.policy.enabled:
            result["reason"] = "adaptation_disabled"
            return result

        if not drift_detected:
            result["reason"] = "no_drift"
            return result

        if (
            self.policy.freeze_on_confirmed_burst
            and confirmed_burst_alarms >= self.policy.min_burst_alarms_to_freeze
        ):
            result["reason"] = "confirmed_attack_burst_freeze"
            return result

        if scores.size < self.policy.min_samples:
            result["reason"] = "insufficient_samples"
            return result

        confidence_boundary = min(decider.confidence_threshold_q95, decider.threshold)
        confidence_ratio = float(np.mean(scores <= confidence_boundary))
        anomaly_boundary = max(decider.threshold, old_tiered["tau_high"])
        anomaly_ratio = float(np.mean(scores > anomaly_boundary))

        result["confidence_ratio"] = confidence_ratio
        result["anomaly_ratio"] = anomaly_ratio

        if anomaly_ratio > self.policy.max_anomaly_ratio:
            result["reason"] = "high_anomaly_ratio"
            return result

        if confidence_ratio < self.policy.min_confidence_ratio:
            result["reason"] = "low_confidence_ratio"
            return result

        metadata = decider.to_dict()
        cal_summary = metadata.get("calibration_summary") or {}
        ref_median_raw = state.get("initial_reference_median", cal_summary.get("median_score"))
        reference_median = float(ref_median_raw) if ref_median_raw is not None else None
        eps = float(metadata.get("epsilon", self.policy.epsilon))
        current_median = float(np.median(scores))

        result["reference_median"] = reference_median
        result["current_median"] = current_median

        if self.policy.update_mode == "median_scaled" and (
            reference_median is None
            or not isfinite(reference_median)
            or reference_median <= eps
            or not isfinite(current_median)
            or current_median <= eps
        ):
            result["reason"] = "unstable_median"
            return result

        candidates, sources, scale_factor, _ = self._estimate_candidates(
            scores,
            state=state,
            reference_median=reference_median,
        )
        result["scale_factor"] = scale_factor

        new_vals, details = self._apply_tiered_step(
            state=state,
            candidates=candidates,
            candidate_sources=sources,
        )
        result["tier_details"] = details

        new_tiered = {
            "tau_high": new_vals["high"],
            "tau_mid": new_vals["mid"],
            "tau_low": new_vals["low"],
        }

        unchanged = (
            isclose(new_tiered["tau_high"], old_tiered["tau_high"], rel_tol=1e-9, abs_tol=0.0)
            and isclose(new_tiered["tau_mid"], old_tiered["tau_mid"], rel_tol=1e-9, abs_tol=0.0)
            and isclose(new_tiered["tau_low"], old_tiered["tau_low"], rel_tol=1e-9, abs_tol=0.0)
        )
        if unchanged:
            result["reason"] = "thresholds_unchanged"
            return result

        updated_state = dict(state)
        updated_state.update(new_tiered)

        previous_threshold_id = decider.threshold_id
        metadata.pop("threshold_id", None)
        metadata.pop("created_at", None)
        if sync_primary_threshold:
            lower, upper = metadata.get(
                "allowed_range",
                [0.5 * decider.initial_threshold, 2.0 * decider.initial_threshold],
            )
            metadata["threshold"] = float(
                np.clip(new_tiered["tau_high"], max(float(lower), eps), float(upper))
            )

        metadata.update({
            "method": f"tiered_{self.policy.update_mode}_ema",
            "valid_from_seq": valid_from_seq,
            "previous_threshold_id": previous_threshold_id,
            "tiered_thresholds": updated_state,
            "tiered_adaptation_summary": {
                "update_mode": self.policy.update_mode,
                "sample_count": int(scores.size),
                "confirmed_burst_alarms": confirmed_burst_alarms,
                "confidence_ratio": confidence_ratio,
                "anomaly_ratio": anomaly_ratio,
                "reference_median": reference_median,
                "current_median": current_median,
                "scale_factor": scale_factor,
                "tier_details": details,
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
        metadata["created_at"] = datetime.now(timezone.utc).isoformat()

        ThresholdDecider(metadata)

        result.update({
            "status": "proposed",
            "reason": "update_accepted",
            "new_tiered_thresholds": new_tiered,
            "tiered_state": updated_state,
            "artifact": metadata,
        })
        return result

    def recalibrate_for_adapted_model(
        self,
        *,
        previous_metadata: Mapping[str, Any],
        current_tiered: Mapping[str, Any],
        candidate_post_drift_scores: NDArray[np.floating],
        candidate_anchor_scores: NDArray[np.floating] | None = None,
        active_anchor_scores: NDArray[np.floating] | None = None,
        active_post_drift_scores: NDArray[np.floating] | None = None,
        post_drift_raw_scores: NDArray[np.floating] | None = None,
        quantiles: Mapping[str, float] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Recalibrate tiered thresholds for a fine-tuned candidate model using an anti-forgetting envelope.

        - Uses untruncated `candidate_anchor_scores` to preserve coverage of historical normal traffic.
        - Projects untruncated `post_drift_raw_scores` onto the candidate model's scale via
          `median(cand_pd) / median(act_pd)` to avoid Q80 truncation bias.
        - Takes the per-tier envelope `max(anchor_candidate, post_drift_candidate)` when both are
          available so thresholds rise smoothly on genuine upward drift and tighten when global MSE
          drops, without collapsing on temporary quiet post-drift slices.
        """
        state = self._normalize_tiered_state(current_tiered, quantiles_override=quantiles)
        eps = float(previous_metadata.get("epsilon", self.policy.epsilon))

        cand_pd = np.asarray(candidate_post_drift_scores, dtype=np.float64)
        cand_anchor = (
            np.asarray(candidate_anchor_scores, dtype=np.float64)
            if candidate_anchor_scores is not None
            else None
        )
        act_pd = (
            np.asarray(active_post_drift_scores, dtype=np.float64)
            if active_post_drift_scores is not None
            else None
        )
        raw_pd = (
            np.asarray(post_drift_raw_scores, dtype=np.float64)
            if post_drift_raw_scores is not None
            else None
        )

        cal_summary = previous_metadata.get("calibration_summary") or {}
        ref_median_raw = state.get("initial_reference_median", cal_summary.get("median_score"))
        reference_median = float(ref_median_raw) if ref_median_raw is not None else None

        has_anchor = cand_anchor is not None and cand_anchor.size > 0
        projected_pd: NDArray[np.float64] | None = None
        model_shift: float | None = None
        if (
            raw_pd is not None
            and raw_pd.size > 0
            and act_pd is not None
            and act_pd.size > 0
            and cand_pd.size > 0
        ):
            act_med = float(np.median(act_pd))
            cand_med = float(np.median(cand_pd))
            if isfinite(act_med) and isfinite(cand_med) and act_med > eps and cand_med > eps:
                model_shift = float(np.clip(cand_med / act_med, 0.25, 4.0))
                projected_pd = np.maximum(raw_pd * model_shift, 0.0)

        if has_anchor and projected_pd is not None:
            projection_mode = "anchor_envelope_and_projected_raw"
            anchor_cands, anchor_srcs, anchor_scale, anchor_med = self._estimate_candidates(
                cand_anchor,
                state=state,
                reference_median=reference_median,
            )
            pd_cands, pd_srcs, pd_scale, pd_med = self._estimate_candidates(
                projected_pd,
                state=state,
                reference_median=reference_median,
            )
            candidates: dict[str, float] = {}
            sources: dict[str, str] = {}
            for key in ("low", "mid", "high"):
                if pd_cands[key] >= anchor_cands[key]:
                    candidates[key] = pd_cands[key]
                    sources[key] = f"envelope_post_drift:{pd_srcs[key]}"
                else:
                    candidates[key] = anchor_cands[key]
                    sources[key] = f"envelope_anchor:{anchor_srcs[key]}"
            scale_factor = (
                max(anchor_scale, pd_scale)
                if anchor_scale is not None and pd_scale is not None
                else (anchor_scale if anchor_scale is not None else pd_scale)
            )
            current_median = max(anchor_med, pd_med)
            cal_sample_count = int(cand_anchor.size + projected_pd.size)
        elif has_anchor:
            projection_mode = "candidate_anchor_only"
            candidates, sources, scale_factor, current_median = self._estimate_candidates(
                cand_anchor,
                state=state,
                reference_median=reference_median,
            )
            cal_sample_count = int(cand_anchor.size)
        elif projected_pd is not None:
            projection_mode = "projected_raw_only"
            candidates, sources, scale_factor, current_median = self._estimate_candidates(
                projected_pd,
                state=state,
                reference_median=reference_median,
            )
            cal_sample_count = int(projected_pd.size)
        else:
            projection_mode = "candidate_post_drift_only"
            candidates, sources, scale_factor, current_median = self._estimate_candidates(
                cand_pd,
                state=state,
                reference_median=reference_median,
            )
            cal_sample_count = int(cand_pd.size)

        new_vals, details = self._apply_tiered_step(
            state=state,
            candidates=candidates,
            candidate_sources=sources,
        )

        updated_state = dict(state)
        updated_state.update({
            "tau_high": new_vals["high"],
            "tau_mid": new_vals["mid"],
            "tau_low": new_vals["low"],
        })
        summary = {
            "update_mode": self.policy.update_mode,
            "projection_mode": projection_mode,
            "model_shift_ratio": model_shift,
            "calibration_sample_count": cal_sample_count,
            "reference_median": reference_median,
            "current_median": current_median,
            "scale_factor": scale_factor,
            "tier_details": details,
        }
        return updated_state, summary
