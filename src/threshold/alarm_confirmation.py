"""Strictly causal 3-tier ("traffic-light") alarm confirmation engine (M06).

Combines three complementary, attack-agnostic tiers to detect both single-flow
zero-days and sustained burst attacks while suppressing isolated benign false alarms:

  1. RED   (tau_high, e.g. Q99.9):
       Single-flow immediate alarm -> catches extreme single/low-volume zero-days
       with zero delay.
  2. ORANGE (tau_mid, e.g. Q97.5):
       - Source channel: same `source_ip` has >= `mid_min_hits` flows above
         `tau_mid` AND >= `mid_min_ratio` (e.g. 40%) of its flows within the
         causal window `[t - W, t]` -> catches mixed-traffic compromised hosts,
         PortScan, Brute-Force, and single-source DoS.
       - Optional DDoS target channel (`orange_ddos`): same `(dst_ip, dst_port,
         protocol)` receives >= `ddos_min_hits` flows above `tau_mid` from >=
         `ddos_min_distinct_sources` unique `source_ip`s at >= `ddos_min_ratio`
         within `[t - W, t]` -> catches distributed multi-source DDoS.
  3. YELLOW (tau_low, e.g. Q88):
       Same `source_ip` has >= `low_min_hits` (e.g. 15) flows above `tau_low`
       AND >= `low_min_ratio` (e.g. 95%) of its flows within `[t - W, t]` ->
       recovers low-score concentrated attack bursts without exploding benign FP.

All decisions are strictly causal: flow `i` at timestamp `t_i` uses ONLY flows
with index `j <= i` and timestamp `t_j in [t_i - window_seconds, t_i]`.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isclose, isfinite
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

AlarmTier = Literal["normal", "red", "orange", "orange_ddos", "yellow"]


def _validate_positive_finite(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


def _validate_ratio(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value) or not (0.0 < value <= 1.0):
        raise ValueError(f"{name} must be in (0, 1], got {value!r}")
    return float(value)


def _validate_positive_int(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class TieredConfirmationConfig:
    """Configuration for strictly causal 3-tier alarm confirmation."""

    tau_high: float
    tau_mid: float
    tau_low: float
    window_seconds: int = 120
    enable_red: bool = True
    enable_orange: bool = True
    enable_ddos_channel: bool = True
    enable_yellow: bool = True
    mid_min_hits: int = 10
    mid_min_ratio: float = 0.40
    ddos_min_hits: int = 10
    ddos_min_distinct_sources: int = 3
    ddos_min_ratio: float = 0.40
    low_min_hits: int = 15
    low_min_ratio: float = 0.95
    prune_interval: int = 50_000
    q_high: float | None = None
    q_mid: float | None = None
    q_low: float | None = None

    def __post_init__(self) -> None:
        th = _validate_positive_finite(self.tau_high, "tau_high")
        tm = _validate_positive_finite(self.tau_mid, "tau_mid")
        tl = _validate_positive_finite(self.tau_low, "tau_low")
        if not (tl <= tm <= th):
            raise ValueError(
                f"Thresholds must satisfy tau_low <= tau_mid <= tau_high, got ({tl}, {tm}, {th})"
            )
        _validate_positive_int(self.window_seconds, "window_seconds")
        _validate_positive_int(self.mid_min_hits, "mid_min_hits")
        _validate_ratio(self.mid_min_ratio, "mid_min_ratio")
        _validate_positive_int(self.ddos_min_hits, "ddos_min_hits")
        _validate_positive_int(self.ddos_min_distinct_sources, "ddos_min_distinct_sources")
        _validate_ratio(self.ddos_min_ratio, "ddos_min_ratio")
        _validate_positive_int(self.low_min_hits, "low_min_hits")
        _validate_ratio(self.low_min_ratio, "low_min_ratio")
        _validate_positive_int(self.prune_interval, "prune_interval")
        for flag in ("enable_red", "enable_orange", "enable_ddos_channel", "enable_yellow"):
            if type(getattr(self, flag)) is not bool:
                raise ValueError(f"{flag} must be a boolean")
        quantiles = (self.q_low, self.q_mid, self.q_high)
        if any(q is not None for q in quantiles):
            if any(q is None for q in quantiles):
                raise ValueError("q_low, q_mid, and q_high must either all be set or all be None")
            for name, q in (("q_low", self.q_low), ("q_mid", self.q_mid), ("q_high", self.q_high)):
                if not isinstance(q, (int, float)) or isinstance(q, bool) or not (0.0 < q < 1.0):
                    raise ValueError(f"{name} must be in (0, 1), got {q!r}")
            if not (float(self.q_low) <= float(self.q_mid) <= float(self.q_high)):
                raise ValueError("Quantiles must satisfy 0 < q_low <= q_mid <= q_high < 1")

    @classmethod
    def from_calibration_scores(
        cls,
        calibration_scores: NDArray[np.floating],
        *,
        q_high: float = 0.999,
        q_mid: float = 0.975,
        q_low: float = 0.880,
        epsilon: float = 1e-8,
        **kwargs: Any,
    ) -> "TieredConfirmationConfig":
        """Derive attack-agnostic tier thresholds strictly from normal calibration scores."""
        arr = np.asarray(calibration_scores, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all() or (arr < 0).any():
            raise ValueError("calibration_scores must be a non-empty 1D array of finite non-negative floats")
        if not (0.0 < q_low <= q_mid <= q_high < 1.0):
            raise ValueError("Quantiles must satisfy 0 < q_low <= q_mid <= q_high < 1")
        tau_high = max(float(np.quantile(arr, q_high)), epsilon)
        tau_mid = max(float(np.quantile(arr, q_mid)), epsilon)
        tau_low = max(float(np.quantile(arr, q_low)), epsilon)
        return cls(
            tau_high=tau_high,
            tau_mid=tau_mid,
            tau_low=tau_low,
            q_high=float(q_high),
            q_mid=float(q_mid),
            q_low=float(q_low),
            **kwargs,
        )

    @classmethod
    def from_threshold_metadata(
        cls,
        metadata: Mapping[str, Any],
        **kwargs: Any,
    ) -> "TieredConfirmationConfig":
        """Build a TieredConfirmationConfig from a threshold artifact's tiered_thresholds section."""
        tiered = metadata.get("tiered_thresholds")
        if not isinstance(tiered, Mapping):
            raise ValueError("Threshold metadata does not contain a valid tiered_thresholds mapping")
        quantiles = tiered.get("quantiles")
        q_kwargs: dict[str, Any] = {}
        if isinstance(quantiles, Mapping) and all(k in quantiles for k in ("high", "mid", "low")):
            q_kwargs = {
                "q_high": float(quantiles["high"]),
                "q_mid": float(quantiles["mid"]),
                "q_low": float(quantiles["low"]),
            }
        return cls(
            tau_high=float(tiered["tau_high"]),
            tau_mid=float(tiered["tau_mid"]),
            tau_low=float(tiered["tau_low"]),
            **q_kwargs,
            **kwargs,
        )

    def to_tiered_dict(self) -> dict[str, Any]:
        """Serialize active tier thresholds and optional quantiles."""
        out: dict[str, Any] = {
            "tau_high": self.tau_high,
            "tau_mid": self.tau_mid,
            "tau_low": self.tau_low,
        }
        if self.q_high is not None and self.q_mid is not None and self.q_low is not None:
            out["quantiles"] = {
                "high": self.q_high,
                "mid": self.q_mid,
                "low": self.q_low,
            }
        return out


@dataclass(frozen=True, slots=True)
class TieredAlarmDecision:
    """Explainable decision returned for each flow evaluated by CausalTieredAlarmConfirmer."""

    is_anomaly: bool
    tier: AlarmTier
    is_burst_confirmed: bool
    score: float
    source_window_total: int
    source_hits_mid: int
    source_ratio_mid: float
    source_hits_low: int
    source_ratio_low: float
    ddos_hits: int = 0
    ddos_distinct_sources: int = 0
    ddos_ratio: float = 0.0


class _SourceWindowState:
    """Sliding causal window state for one source_ip."""

    __slots__ = ("entries", "hits_mid", "hits_low", "last_ts")

    def __init__(self) -> None:
        # entries store (timestamp_us, is_mid_hit, is_low_hit)
        self.entries: deque[tuple[int, bool, bool]] = deque()
        self.hits_mid: int = 0
        self.hits_low: int = 0
        self.last_ts: int = 0


class _DstServiceWindowState:
    """Sliding causal window state for one (dst_ip, dst_port, protocol) service."""

    __slots__ = ("entries", "hits_mid", "source_hit_counts", "last_ts")

    def __init__(self) -> None:
        # entries store (timestamp_us, is_mid_hit, source_ip)
        self.entries: deque[tuple[int, bool, str]] = deque()
        self.hits_mid: int = 0
        self.source_hit_counts: dict[str, int] = {}
        self.last_ts: int = 0


class CausalTieredAlarmConfirmer:
    """Strictly causal O(1)-amortized 3-tier ("traffic-light") alarm confirmation filter."""

    def __init__(self, config: TieredConfirmationConfig) -> None:
        self.config = config
        self._window_us: int = int(config.window_seconds) * 1_000_000
        self._sources: dict[str, _SourceWindowState] = {}
        self._dst_services: dict[tuple[str, int, int], _DstServiceWindowState] = {}
        self._seen: int = 0
        self._tier_counts: dict[AlarmTier, int] = {
            "normal": 0,
            "red": 0,
            "orange": 0,
            "orange_ddos": 0,
            "yellow": 0,
        }
        self._initial_thresholds: dict[str, float] = {
            "tau_high": config.tau_high,
            "tau_mid": config.tau_mid,
            "tau_low": config.tau_low,
        }
        self._threshold_updates: int = 0
        self._threshold_history: list[dict[str, Any]] = [
            {
                "seq": 0,
                "reason": "initial",
                "tau_high": config.tau_high,
                "tau_mid": config.tau_mid,
                "tau_low": config.tau_low,
            }
        ]

    @property
    def initial_thresholds(self) -> dict[str, float]:
        return dict(self._initial_thresholds)

    @property
    def threshold_updates(self) -> int:
        return self._threshold_updates

    @property
    def threshold_history(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._threshold_history]

    def reset(self) -> None:
        """Clear all sliding window state and counters."""
        self._sources.clear()
        self._dst_services.clear()
        self._seen = 0
        for key in self._tier_counts:
            self._tier_counts[key] = 0

    def update_thresholds(
        self,
        *,
        tau_high: float | None = None,
        tau_mid: float | None = None,
        tau_low: float | None = None,
        seq: int | None = None,
        reason: str = "manual",
    ) -> bool:
        """Update active tier thresholds while preserving sliding window history."""
        new_high = self.config.tau_high if tau_high is None else float(tau_high)
        new_mid = self.config.tau_mid if tau_mid is None else float(tau_mid)
        new_low = self.config.tau_low if tau_low is None else float(tau_low)
        new_cfg = TieredConfirmationConfig(
            tau_high=new_high,
            tau_mid=new_mid,
            tau_low=new_low,
            window_seconds=self.config.window_seconds,
            enable_red=self.config.enable_red,
            enable_orange=self.config.enable_orange,
            enable_ddos_channel=self.config.enable_ddos_channel,
            enable_yellow=self.config.enable_yellow,
            mid_min_hits=self.config.mid_min_hits,
            mid_min_ratio=self.config.mid_min_ratio,
            ddos_min_hits=self.config.ddos_min_hits,
            ddos_min_distinct_sources=self.config.ddos_min_distinct_sources,
            ddos_min_ratio=self.config.ddos_min_ratio,
            low_min_hits=self.config.low_min_hits,
            low_min_ratio=self.config.low_min_ratio,
            prune_interval=self.config.prune_interval,
            q_high=self.config.q_high,
            q_mid=self.config.q_mid,
            q_low=self.config.q_low,
        )
        changed = not (
            isclose(new_cfg.tau_high, self.config.tau_high, rel_tol=1e-9, abs_tol=0.0)
            and isclose(new_cfg.tau_mid, self.config.tau_mid, rel_tol=1e-9, abs_tol=0.0)
            and isclose(new_cfg.tau_low, self.config.tau_low, rel_tol=1e-9, abs_tol=0.0)
        )
        self.config = new_cfg
        if changed:
            self._threshold_updates += 1
            self._threshold_history.append(
                {
                    "seq": seq,
                    "reason": str(reason),
                    "tau_high": new_cfg.tau_high,
                    "tau_mid": new_cfg.tau_mid,
                    "tau_low": new_cfg.tau_low,
                }
            )
        return changed

    def _prune_stale(self, cutoff_us: int) -> None:
        stale_src = [k for k, st in self._sources.items() if st.last_ts < cutoff_us]
        for k in stale_src:
            del self._sources[k]
        stale_dst = [k for k, st in self._dst_services.items() if st.last_ts < cutoff_us]
        for k in stale_dst:
            del self._dst_services[k]

    def evaluate(
        self,
        score: float,
        *,
        timestamp_us: int,
        source_ip: str,
        dst_ip: str | None = None,
        dst_port: int | None = None,
        protocol: int | None = None,
    ) -> TieredAlarmDecision:
        """Evaluate one flow causally and return its tier and confirmation statistics."""
        if not isinstance(score, (int, float)) or isinstance(score, bool) or not isfinite(score):
            raise ValueError(f"score must be finite, got {score!r}")
        sc = float(score)
        ts = int(timestamp_us)
        src = str(source_ip)
        cfg = self.config
        cutoff = ts - self._window_us

        self._seen += 1
        if self._seen % cfg.prune_interval == 0:
            self._prune_stale(cutoff)

        hit_high = sc > cfg.tau_high
        hit_mid = sc > cfg.tau_mid
        hit_low = sc > cfg.tau_low

        # Update causal source_ip window
        st = self._sources.get(src)
        if st is None:
            st = _SourceWindowState()
            self._sources[src] = st
        entries = st.entries
        entries.append((ts, hit_mid, hit_low))
        if hit_mid:
            st.hits_mid += 1
        if hit_low:
            st.hits_low += 1
        st.last_ts = ts
        while entries and entries[0][0] < cutoff:
            _, old_m, old_l = entries.popleft()
            if old_m:
                st.hits_mid -= 1
            if old_l:
                st.hits_low -= 1

        src_tot = len(entries)
        src_ratio_mid = st.hits_mid / src_tot if src_tot else 0.0
        src_ratio_low = st.hits_low / src_tot if src_tot else 0.0

        # Update optional causal target-service (DDoS) window
        ddos_hits = 0
        ddos_distinct = 0
        ddos_ratio = 0.0
        ddos_triggered = False
        if cfg.enable_ddos_channel and dst_ip is not None and dst_port is not None and protocol is not None:
            dkey = (str(dst_ip), int(dst_port), int(protocol))
            dst_st = self._dst_services.get(dkey)
            if dst_st is None:
                dst_st = _DstServiceWindowState()
                self._dst_services[dkey] = dst_st
            d_entries = dst_st.entries
            d_entries.append((ts, hit_mid, src))
            if hit_mid:
                dst_st.hits_mid += 1
                dst_st.source_hit_counts[src] = dst_st.source_hit_counts.get(src, 0) + 1
            dst_st.last_ts = ts
            while d_entries and d_entries[0][0] < cutoff:
                _, old_m, old_src = d_entries.popleft()
                if old_m:
                    dst_st.hits_mid -= 1
                    rem = dst_st.source_hit_counts.get(old_src, 0) - 1
                    if rem <= 0:
                        dst_st.source_hit_counts.pop(old_src, None)
                    else:
                        dst_st.source_hit_counts[old_src] = rem

            d_tot = len(d_entries)
            ddos_hits = dst_st.hits_mid
            ddos_distinct = len(dst_st.source_hit_counts)
            ddos_ratio = ddos_hits / d_tot if d_tot else 0.0
            if (
                hit_mid
                and ddos_hits >= cfg.ddos_min_hits
                and ddos_distinct >= cfg.ddos_min_distinct_sources
                and ddos_ratio >= cfg.ddos_min_ratio
            ):
                ddos_triggered = True

        # Determine burst confirmation (independent of RED single-flow spike so M05 knows if a burst is active!)
        orange_src_triggered = (
            cfg.enable_orange
            and hit_mid
            and st.hits_mid >= cfg.mid_min_hits
            and src_ratio_mid >= cfg.mid_min_ratio
        )
        yellow_triggered = (
            cfg.enable_yellow
            and hit_low
            and st.hits_low >= cfg.low_min_hits
            and src_ratio_low >= cfg.low_min_ratio
        )
        is_burst = orange_src_triggered or ddos_triggered or yellow_triggered

        # Assign highest-severity triggered tier (Red > Orange > Orange-DDoS > Yellow > Normal)
        tier: AlarmTier = "normal"
        if cfg.enable_red and hit_high:
            tier = "red"
        elif orange_src_triggered:
            tier = "orange"
        elif ddos_triggered:
            tier = "orange_ddos"
        elif yellow_triggered:
            tier = "yellow"

        self._tier_counts[tier] += 1
        return TieredAlarmDecision(
            is_anomaly=(tier != "normal"),
            tier=tier,
            is_burst_confirmed=is_burst,
            score=sc,
            source_window_total=src_tot,
            source_hits_mid=st.hits_mid,
            source_ratio_mid=src_ratio_mid,
            source_hits_low=st.hits_low,
            source_ratio_low=src_ratio_low,
            ddos_hits=ddos_hits,
            ddos_distinct_sources=ddos_distinct,
            ddos_ratio=ddos_ratio,
        )

    def evaluate_batch(
        self,
        scores: NDArray[np.floating],
        *,
        timestamps_us: NDArray[np.integer] | Sequence[int],
        source_ips: Sequence[str] | NDArray[np.str_],
        dst_ips: Sequence[str] | NDArray[np.str_] | None = None,
        dst_ports: Sequence[int] | NDArray[np.integer] | None = None,
        protocols: Sequence[int] | NDArray[np.integer] | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate a chronological stream sequentially and return boolean decisions & tier codes."""
        sc_arr = np.asarray(scores, dtype=np.float64)
        ts_arr = np.asarray(timestamps_us, dtype=np.int64)
        n = int(sc_arr.size)
        if ts_arr.size != n or len(source_ips) != n:
            raise ValueError("scores, timestamps_us, and source_ips must have identical length")

        decisions = np.zeros(n, dtype=np.bool_)
        burst_flags = np.zeros(n, dtype=np.bool_)
        tiers = np.empty(n, dtype="<U12")
        has_dst = dst_ips is not None and dst_ports is not None and protocols is not None

        for i in range(n):
            res = self.evaluate(
                float(sc_arr[i]),
                timestamp_us=int(ts_arr[i]),
                source_ip=str(source_ips[i]),
                dst_ip=str(dst_ips[i]) if has_dst else None,
                dst_port=int(dst_ports[i]) if has_dst else None,
                protocol=int(protocols[i]) if has_dst else None,
            )
            decisions[i] = res.is_anomaly
            burst_flags[i] = res.is_burst_confirmed
            tiers[i] = res.tier

        return {
            "decisions": decisions,
            "burst_confirmed": burst_flags,
            "tiers": tiers,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "seen": self._seen,
            "tier_counts": dict(self._tier_counts),
            "active_sources": len(self._sources),
            "active_dst_services": len(self._dst_services),
            "threshold_updates": self._threshold_updates,
            "initial_thresholds": dict(self._initial_thresholds),
            "thresholds": {
                "tau_high": self.config.tau_high,
                "tau_mid": self.config.tau_mid,
                "tau_low": self.config.tau_low,
            },
        }
