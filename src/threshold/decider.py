"""Threshold-based normal/anomaly decision engine producing DetectionResult contracts (M06)."""

from collections.abc import Mapping
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from src.contracts import DetectionResult


class ThresholdDecider:
    """Compare finite anomaly scores against an active threshold per SDD 4.2.2 and 4.5.1."""

    def __init__(self, metadata: Mapping[str, Any]) -> None:
        self._validate(metadata)
        self._metadata = json.loads(json.dumps(metadata, allow_nan=False))
        self.threshold_id: str = str(self._metadata["threshold_id"])
        self.model_id: str = str(self._metadata["model_id"])
        self.threshold: float = float(self._metadata["threshold"])
        self.initial_threshold: float = float(self._metadata["initial_threshold"])
        self.quantile: float = float(self._metadata["quantile"])
        self.valid_from_seq: int = int(self._metadata["valid_from_seq"])
        self.confidence_threshold_q95: float = float(self._metadata["confidence_threshold_q95"])
        self.adwin_scale_upper_bound: float = float(self._metadata["adwin_scale_upper_bound"])
        raw_tiered = self._metadata.get("tiered_thresholds")
        self.tiered_thresholds: dict[str, Any] | None = (
            json.loads(json.dumps(raw_tiered, allow_nan=False))
            if raw_tiered is not None
            else None
        )

    @staticmethod
    def _validate(metadata: Mapping[str, Any]) -> None:
        if metadata.get("artifact_version") != 1:
            raise ValueError("Unsupported threshold artifact version")
        for key in ("threshold_id", "model_id"):
            if not metadata.get(key):
                raise ValueError(f"Missing required threshold field: {key}")
        for key in ("threshold", "initial_threshold", "confidence_threshold_q95", "adwin_scale_upper_bound"):
            value = metadata.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value) or value < 0:
                raise ValueError(f"Invalid non-negative finite threshold field: {key}")
        if float(metadata["threshold"]) <= 0:
            raise ValueError("Active threshold must be strictly positive")
        quantile = metadata.get("quantile")
        if not isinstance(quantile, (int, float)) or isinstance(quantile, bool) or not (0 < quantile < 1):
            raise ValueError("Threshold quantile must be between 0 and 1")
        valid_from_seq = metadata.get("valid_from_seq")
        if type(valid_from_seq) is not int or valid_from_seq < 0:
            raise ValueError("valid_from_seq must be a non-negative integer")
        tiered = metadata.get("tiered_thresholds")
        if tiered is not None:
            if not isinstance(tiered, Mapping):
                raise ValueError("tiered_thresholds must be a mapping when provided")
            vals: dict[str, float] = {}
            for key in ("tau_low", "tau_mid", "tau_high"):
                val = tiered.get(key)
                if not isinstance(val, (int, float)) or isinstance(val, bool) or not isfinite(val) or val <= 0:
                    raise ValueError(f"tiered_thresholds.{key} must be a finite positive number")
                vals[key] = float(val)
            if not (vals["tau_low"] <= vals["tau_mid"] <= vals["tau_high"]):
                raise ValueError(
                    "tiered_thresholds must satisfy tau_low <= tau_mid <= tau_high"
                )

    @classmethod
    def from_file(cls, path: Path) -> "ThresholdDecider":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._metadata, allow_nan=False))

    def classify(self, score: float) -> Literal["normal", "anomaly"]:
        """Apply D(x) = anomaly if s(x) > tau else normal; reject non-finite scores (SDD 4.2.2)."""
        if not isinstance(score, (int, float)) or isinstance(score, bool) or not isfinite(score):
            raise ValueError(f"Cannot produce decision for non-finite anomaly score: {score!r}")
        return "anomaly" if score > self.threshold else "normal"

    def decide(
        self,
        score: float,
        *,
        run_id: str,
        record_id: str,
        bundle_id: str,
        latency_ns: int,
        result_id: str | None = None,
        decision_at: datetime | None = None,
    ) -> DetectionResult:
        decision = self.classify(score)
        if type(latency_ns) is not int or latency_ns < 0:
            raise ValueError("latency_ns must be a non-negative integer")
        return DetectionResult(
            result_id=result_id or f"res-{uuid4().hex[:12]}",
            run_id=run_id,
            record_id=record_id,
            bundle_id=bundle_id,
            score=float(score),
            threshold=self.threshold,
            decision=decision,
            decision_at=decision_at or datetime.now(timezone.utc),
            latency_ns=latency_ns,
        )
