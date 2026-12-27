"""Alternative (Method 2) FPR-reduction engine: Floor-Protected Per-Protocol Tiered + EVT (SPOT/DSPOT) + Latent Mahalanobis-MSE.

Designed as a standalone, strictly causal, attack-agnostic second detection/thresholding
method alongside the primary global adaptive 3-tier system (`Tam — Adaptif Median`):

  1. Latent Space Density + Reconstruction Composite Score (Mahalanobis + MSE):
     Combines Autoencoder reconstruction MSE with regularized Mahalanobis distance in
     the k-dimensional encoder latent space (calibrated purely on normal Monday data).
  2. Extreme Value Theory Peaks-Over-Threshold (SPOT / DSPOT — Siffer et al., KDD 2017):
     Models tail excesses with a Generalized Pareto Distribution (GPD) to derive a
     risk-controlled Red tier threshold `z_q` (e.g. q = 1e-4), optionally tracking
     local moving-average drift online (DSPOT).
  3. Floor-Protected Per-Protocol Causal 3-Tier Confirmation:
     Assigns dedicated `(tau_low, tau_mid, tau_high)` per protocol group (`TCP`, `UDP`,
     `OTHER`) while enforcing a global floor (`max(global, proto)`) so quiet protocols
     like `UDP` never drop into the noise floor, while noisy/rare protocols (`TCP`,
     `OTHER`) stop generating massive false-alarm spikes.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import genpareto
import torch

from src.threshold.alarm_confirmation import AlarmTier, TieredAlarmDecision

PROTO_TCP = 0
PROTO_UDP = 1
PROTO_OTHER = 2
PROTO_NAMES: dict[int, str] = {
    PROTO_TCP: "TCP",
    PROTO_UDP: "UDP",
    PROTO_OTHER: "OTHER",
}


def extract_protocol_groups_from_matrix(
    matrix: NDArray[np.floating],
    *,
    tcp_col: int = 15,
    udp_col: int = 16,
) -> NDArray[np.int8]:
    """Extract protocol groups (0=TCP, 1=UDP, 2=OTHER) from one-hot feature matrix columns."""
    arr = np.asarray(matrix)
    if arr.ndim != 2 or arr.shape[1] <= max(tcp_col, udp_col):
        raise ValueError(f"Expected 2D matrix with protocol one-hot columns at ({tcp_col}, {udp_col})")
    grp = np.full(arr.shape[0], PROTO_OTHER, dtype=np.int8)
    grp[arr[:, tcp_col] > 0.5] = PROTO_TCP
    grp[arr[:, udp_col] > 0.5] = PROTO_UDP
    return grp


def extract_protocol_groups_from_numbers(
    protocols: Sequence[int] | NDArray[np.integer],
) -> NDArray[np.int8]:
    """Map IANA IP protocol numbers (6=TCP, 17=UDP, else=OTHER) to protocol group IDs."""
    arr = np.asarray(protocols, dtype=np.int64)
    grp = np.full(arr.shape[0], PROTO_OTHER, dtype=np.int8)
    grp[arr == 6] = PROTO_TCP
    grp[arr == 17] = PROTO_UDP
    return grp


def protocol_number_to_group(protocol: int | None) -> int:
    if protocol == 6:
        return PROTO_TCP
    if protocol == 17:
        return PROTO_UDP
    return PROTO_OTHER


# ---------------------------------------------------------------------------
# 1. Extreme Value Theory: SPOT / DSPOT (Siffer et al., ACM SIGKDD 2017)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class POTCalibrationResult:
    """Generalized Pareto Distribution (GPD) Peaks-Over-Threshold calibration summary."""

    threshold: float
    init_threshold: float
    gamma: float
    sigma: float
    n_samples: int
    n_excesses: int
    risk_q: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "init_threshold": self.init_threshold,
            "gamma": self.gamma,
            "sigma": self.sigma,
            "n_samples": self.n_samples,
            "n_excesses": self.n_excesses,
            "risk_q": self.risk_q,
        }


def fit_pot_gpd_threshold(
    init_scores: NDArray[np.floating],
    *,
    q: float = 1e-4,
    init_level: float = 0.98,
    min_excesses: int = 20,
    max_cap_multiplier: float = 2.5,
) -> POTCalibrationResult:
    """Fit GPD Peaks-Over-Threshold on normal tail excesses strictly above `init_level` quantile."""
    arr = np.asarray(init_scores, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError("init_scores must be a non-empty 1D array of finite non-negative floats")
    if not (0.0 < q < 1.0):
        raise ValueError(f"risk level q must be in (0, 1), got {q!r}")
    if not (0.5 < init_level < 1.0):
        raise ValueError(f"init_level must be in (0.5, 1), got {init_level!r}")

    n = int(arr.size)
    t0 = float(np.quantile(arr, init_level))
    excesses = arr[arr > t0] - t0
    nt = int(excesses.size)
    if nt < min_excesses:
        z_fallback = float(np.quantile(arr, min(0.9999, 1.0 - q)))
        return POTCalibrationResult(
            threshold=max(z_fallback, t0, 1e-8),
            init_threshold=t0,
            gamma=0.0,
            sigma=max(float(np.std(arr)), 1e-8),
            n_samples=n,
            n_excesses=nt,
            risk_q=float(q),
        )

    gamma, _, sigma = genpareto.fit(excesses, floc=0.0)
    gamma = float(np.clip(gamma, -0.5, 0.8))
    sigma = max(float(sigma), 1e-10)

    ratio = (float(q) * n) / max(nt, 1)
    if abs(gamma) < 1e-6:
        z_q = t0 - sigma * float(np.log(max(ratio, 1e-12)))
    else:
        z_q = t0 + (sigma / gamma) * (float(ratio) ** (-gamma) - 1.0)

    max_cap = max(float(np.max(arr)) * float(max_cap_multiplier), t0)
    z_q = float(np.clip(z_q, max(t0, 1e-8), max_cap))
    return POTCalibrationResult(
        threshold=z_q,
        init_threshold=t0,
        gamma=gamma,
        sigma=sigma,
        n_samples=n,
        n_excesses=nt,
        risk_q=float(q),
    )


def run_dspot_stream_thresholds(
    init_scores: NDArray[np.floating],
    stream_scores: NDArray[np.floating],
    *,
    q: float = 1e-4,
    init_level: float = 0.98,
    drift_window: int = 512,
    refit_every: int = 2000,
    max_excess_buf: int = 4096,
) -> NDArray[np.float64]:
    """Strictly causal DSPOT (Siffer et al., KDD 2017): tracks local drift and updates GPD tail online."""
    init_arr = np.asarray(init_scores, dtype=np.float64)
    stream_arr = np.asarray(stream_scores, dtype=np.float64)
    if stream_arr.ndim != 1:
        raise ValueError("stream_scores must be a 1D array")
    if stream_arr.size == 0:
        return np.empty(0, dtype=np.float64)

    if init_arr.size <= drift_window + 50:
        pot = fit_pot_gpd_threshold(init_arr, q=q, init_level=init_level)
        return np.full(stream_arr.size, pot.threshold, dtype=np.float64)

    csum = np.concatenate([[0.0], np.cumsum(init_arr)])
    local_means = (csum[drift_window:-1] - csum[: -drift_window - 1]) / drift_window
    rel_init = init_arr[drift_window:] - local_means
    pot_rel = fit_pot_gpd_threshold(np.maximum(rel_init, 0.0), q=q, init_level=init_level)

    z_rel = pot_rel.threshold
    t0_rel = pot_rel.init_threshold
    z_low_bound = 0.6 * z_rel
    z_high_bound = 2.0 * z_rel

    excess_buf: deque[float] = deque(
        (float(x - t0_rel) for x in rel_init if x > t0_rel),
        maxlen=max_excess_buf,
    )
    n_seen = int(rel_init.size)
    nt = len(excess_buf)

    w_buf: deque[float] = deque(init_arr[-drift_window:].tolist(), maxlen=drift_window)
    w_sum = float(sum(w_buf))

    n = int(stream_arr.size)
    tau_high_arr = np.empty(n, dtype=np.float64)
    new_excesses_since_fit = 0

    for i in range(n):
        sc = float(stream_arr[i])
        m_local = w_sum / len(w_buf)
        z_i = max(m_local + z_rel, 1e-8)
        tau_high_arr[i] = z_i

        # Anti-poisoning: extreme anomalies never enter the local baseline or tail excess buffer
        if sc > z_i:
            continue

        rel = sc - m_local
        if len(w_buf) == drift_window:
            w_sum -= w_buf[0]
        w_buf.append(sc)
        w_sum += sc
        n_seen += 1

        if rel > t0_rel:
            excess_buf.append(float(rel - t0_rel))
            nt += 1
            new_excesses_since_fit += 1
            if new_excesses_since_fit >= refit_every and len(excess_buf) >= 30:
                ex_arr = np.asarray(excess_buf, dtype=np.float64)
                try:
                    g_new, _, s_new = genpareto.fit(ex_arr, floc=0.0)
                    g_new = float(np.clip(g_new, -0.5, 0.8))
                    s_new = max(float(s_new), 1e-10)
                    ratio = (float(q) * n_seen) / max(nt, 1)
                    if abs(g_new) < 1e-6:
                        cand = t0_rel - s_new * float(np.log(max(ratio, 1e-12)))
                    else:
                        cand = t0_rel + (s_new / g_new) * (float(ratio) ** (-g_new) - 1.0)
                    cand = float(np.clip(cand, z_low_bound, z_high_bound))
                    z_rel = 0.85 * z_rel + 0.15 * cand
                except Exception:
                    pass
                new_excesses_since_fit = 0

    return tau_high_arr


# ---------------------------------------------------------------------------
# 2. Latent Mahalanobis + Reconstruction MSE Composite Scorer
# ---------------------------------------------------------------------------


def extract_latent_and_recon(
    model: torch.nn.Module,
    matrix: NDArray[np.floating],
    *,
    batch_size: int = 4096,
    device: str = "cpu",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Extract (latent_z [N, k], mse [N], cosine_distance [N]) in eval mode with no gradients."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("matrix must be a non-empty 2D float array")

    dev = torch.device(device)
    model.eval()
    z_parts: list[np.ndarray] = []
    mse_parts: list[np.ndarray] = []
    cos_parts: list[np.ndarray] = []
    eps = 1e-8

    with torch.no_grad():
        for start in range(0, int(arr.shape[0]), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(arr[start : start + batch_size])).to(dev)
            zb = model.encode(xb)
            xh = model.decode(zb)
            diff = xb - xh
            mse = torch.mean(diff * diff, dim=-1)
            dot = torch.sum(xb * xh, dim=-1)
            denom = torch.norm(xb, dim=-1) * torch.norm(xh, dim=-1) + eps
            cos_dist = 1.0 - torch.clamp(dot / denom, -1.0, 1.0)
            z_parts.append(zb.cpu().numpy())
            mse_parts.append(mse.cpu().numpy())
            cos_parts.append(cos_dist.cpu().numpy())

    return (
        np.vstack(z_parts).astype(np.float64, copy=False),
        np.concatenate(mse_parts).astype(np.float64, copy=False),
        np.concatenate(cos_parts).astype(np.float64, copy=False),
    )


class LatentMahalanobisCompositeScorer:
    """Blend reconstruction MSE with regularized latent-space Mahalanobis distance (unsupervised)."""

    def __init__(
        self,
        *,
        mean: NDArray[np.floating],
        inv_cov: NDArray[np.floating],
        mse_scale: float,
        mahal_scale: float,
        latent_weight: float = 0.25,
        reg_eps: float = 1e-4,
    ) -> None:
        mu = np.asarray(mean, dtype=np.float64)
        ic = np.asarray(inv_cov, dtype=np.float64)
        if mu.ndim != 1 or ic.ndim != 2 or ic.shape != (mu.shape[0], mu.shape[0]):
            raise ValueError("mean (k,) and inv_cov (k, k) shapes must match")
        if not (np.isfinite(mu).all() and np.isfinite(ic).all()):
            raise ValueError("mean and inv_cov must be finite")
        if not (0.0 <= float(latent_weight) <= 1.0):
            raise ValueError("latent_weight must be in [0, 1]")
        if not (isfinite(mse_scale) and mse_scale > 0 and isfinite(mahal_scale) and mahal_scale > 0):
            raise ValueError("mse_scale and mahal_scale must be finite positive numbers")

        self.mean = mu
        self.inv_cov = ic
        self.mse_scale = float(mse_scale)
        self.mahal_scale = float(mahal_scale)
        self.latent_weight = float(latent_weight)
        self.reg_eps = float(reg_eps)

    @classmethod
    def fit(
        cls,
        model: torch.nn.Module,
        train_matrix: NDArray[np.floating],
        cal_matrix: NDArray[np.floating],
        *,
        latent_weight: float = 0.25,
        reg_eps: float = 1e-4,
        scale_quantile: float = 0.95,
        batch_size: int = 4096,
        device: str = "cpu",
    ) -> "LatentMahalanobisCompositeScorer":
        """Fit latent distribution parameters strictly on normal training and calibration splits."""
        train_z, _, _ = extract_latent_and_recon(model, train_matrix, batch_size=batch_size, device=device)
        cal_z, cal_mse, _ = extract_latent_and_recon(model, cal_matrix, batch_size=batch_size, device=device)
        return cls.fit_from_embeddings(
            train_z,
            cal_z,
            cal_mse,
            latent_weight=latent_weight,
            reg_eps=reg_eps,
            scale_quantile=scale_quantile,
        )

    @classmethod
    def fit_from_embeddings(
        cls,
        train_z: NDArray[np.floating],
        cal_z: NDArray[np.floating],
        cal_mse: NDArray[np.floating],
        *,
        latent_weight: float = 0.25,
        reg_eps: float = 1e-4,
        scale_quantile: float = 0.95,
    ) -> "LatentMahalanobisCompositeScorer":
        tz = np.asarray(train_z, dtype=np.float64)
        cz = np.asarray(cal_z, dtype=np.float64)
        cm = np.asarray(cal_mse, dtype=np.float64)
        if tz.ndim != 2 or tz.shape[0] < 2:
            raise ValueError("train_z must be a 2D array with at least 2 rows")
        mu = np.mean(tz, axis=0)
        cov = np.cov(tz - mu, rowvar=False) + np.eye(tz.shape[1], dtype=np.float64) * float(reg_eps)
        inv_cov = np.linalg.inv(cov)

        centered_cal = cz - mu
        cal_d2 = np.einsum("ij,jk,ik->i", centered_cal, inv_cov, centered_cal)
        cal_mahal = np.sqrt(np.maximum(cal_d2, 0.0))

        mse_scale = max(float(np.quantile(cm, scale_quantile)), 1e-8)
        mahal_scale = max(float(np.quantile(cal_mahal, scale_quantile)), 1e-8)
        return cls(
            mean=mu,
            inv_cov=inv_cov,
            mse_scale=mse_scale,
            mahal_scale=mahal_scale,
            latent_weight=latent_weight,
            reg_eps=reg_eps,
        )

    def mahalanobis_distance(self, latent_z: NDArray[np.floating]) -> NDArray[np.float64]:
        z = np.asarray(latent_z, dtype=np.float64)
        centered = z - self.mean
        d2 = np.einsum("ij,jk,ik->i", centered, self.inv_cov, centered)
        return np.sqrt(np.maximum(d2, 0.0))

    def score_from_latent_and_mse(
        self,
        latent_z: NDArray[np.floating],
        mse: NDArray[np.floating],
    ) -> NDArray[np.float64]:
        m_dist = self.mahalanobis_distance(latent_z)
        mse_arr = np.asarray(mse, dtype=np.float64)
        w = self.latent_weight
        return (1.0 - w) * (mse_arr / self.mse_scale) + w * (m_dist / self.mahal_scale)

    def score_matrix(
        self,
        model: torch.nn.Module,
        matrix: NDArray[np.floating],
        *,
        batch_size: int = 4096,
        device: str = "cpu",
    ) -> NDArray[np.float64]:
        z, mse, _ = extract_latent_and_recon(model, matrix, batch_size=batch_size, device=device)
        return self.score_from_latent_and_mse(z, mse)

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_version": 1,
            "method": "latent_mahalanobis_mse_composite",
            "latent_dim": int(self.mean.shape[0]),
            "latent_weight": self.latent_weight,
            "reg_eps": self.reg_eps,
            "mse_scale": self.mse_scale,
            "mahal_scale": self.mahal_scale,
            "mean": self.mean.tolist(),
            "inv_cov": self.inv_cov.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "LatentMahalanobisCompositeScorer":
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float64),
            inv_cov=np.asarray(payload["inv_cov"], dtype=np.float64),
            mse_scale=float(payload["mse_scale"]),
            mahal_scale=float(payload["mahal_scale"]),
            latent_weight=float(payload["latent_weight"]),
            reg_eps=float(payload.get("reg_eps", 1e-4)),
        )


# ---------------------------------------------------------------------------
# 3. Floor-Protected Per-Protocol Causal 3-Tier Alarm Confirmer
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProtocolTierThresholds:
    """Validated monotonic (tau_low <= tau_mid <= tau_high) thresholds for one protocol group."""

    tau_low: float
    tau_mid: float
    tau_high: float

    def __post_init__(self) -> None:
        for name in ("tau_low", "tau_mid", "tau_high"):
            val = getattr(self, name)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be finite and positive, got {val!r}")
        if not (float(self.tau_low) <= float(self.tau_mid) <= float(self.tau_high)):
            raise ValueError(
                f"Thresholds must satisfy tau_low <= tau_mid <= tau_high, "
                f"got ({self.tau_low}, {self.tau_mid}, {self.tau_high})"
            )

    def to_dict(self) -> dict[str, float]:
        return {
            "tau_low": float(self.tau_low),
            "tau_mid": float(self.tau_mid),
            "tau_high": float(self.tau_high),
        }


@dataclass(frozen=True, slots=True)
class PerProtocolTieredConfig:
    """Configuration for Floor-Protected Per-Protocol 3-Tier Causal Alarm Confirmation."""

    tcp: ProtocolTierThresholds
    udp: ProtocolTierThresholds
    other: ProtocolTierThresholds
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
    floor_with_global: bool = True
    spot_risk_q: float | None = None

    def for_group(self, proto_group: int) -> ProtocolTierThresholds:
        if proto_group == PROTO_TCP:
            return self.tcp
        if proto_group == PROTO_UDP:
            return self.udp
        return self.other

    @classmethod
    def from_calibration_scores(
        cls,
        calibration_scores: NDArray[np.floating],
        calibration_proto_groups: NDArray[np.integer],
        *,
        q_high: float = 0.999,
        q_mid: float = 0.975,
        q_low_tcp: float = 0.800,
        q_low_udp: float = 0.880,
        q_low_global: float = 0.880,
        floor_with_global: bool = True,
        use_spot_q_for_high: float | None = 1e-4,
        spot_init_level: float = 0.98,
        min_group_samples: int = 50,
        epsilon: float = 1e-8,
        **kwargs: Any,
    ) -> "PerProtocolTieredConfig":
        """Calibrate per-protocol 3-tier thresholds strictly from normal calibration scores."""
        scores = np.asarray(calibration_scores, dtype=np.float64)
        groups = np.asarray(calibration_proto_groups, dtype=np.int8)
        if scores.ndim != 1 or scores.size == 0 or scores.size != groups.size:
            raise ValueError("calibration_scores and calibration_proto_groups must be non-empty 1D arrays of equal length")

        g_tl = max(float(np.quantile(scores, q_low_global)), epsilon)
        g_tm = max(float(np.quantile(scores, q_mid)), g_tl)
        if use_spot_q_for_high is not None:
            g_th = max(
                fit_pot_gpd_threshold(scores, q=use_spot_q_for_high, init_level=spot_init_level).threshold,
                g_tm,
            )
        else:
            g_th = max(float(np.quantile(scores, q_high)), g_tm)

        built: dict[int, ProtocolTierThresholds] = {}
        for g in (PROTO_TCP, PROTO_UDP, PROTO_OTHER):
            sub = scores[groups == g]
            if sub.size == 0:
                built[g] = ProtocolTierThresholds(tau_low=g_tl, tau_mid=g_tm, tau_high=g_th)
            elif sub.size < min_group_samples:
                med = float(np.median(sub))
                mad = float(np.median(np.abs(sub - med)))
                mx = float(np.max(sub))
                tl = max(mx * 1.10, med + 3.0 * mad, g_tl if floor_with_global else epsilon)
                tm = max(mx * 1.25, med + 5.0 * mad, tl, g_tm if floor_with_global else tl)
                th = max(mx * 1.50, med + 8.0 * mad, tm, g_th if floor_with_global else tm)
                built[g] = ProtocolTierThresholds(tau_low=tl, tau_mid=tm, tau_high=th)
            else:
                q_l = q_low_tcp if g == PROTO_TCP else q_low_udp
                tl = max(float(np.quantile(sub, q_l)), epsilon)
                tm = max(float(np.quantile(sub, q_mid)), tl)
                if use_spot_q_for_high is not None:
                    th = max(
                        fit_pot_gpd_threshold(sub, q=use_spot_q_for_high, init_level=spot_init_level).threshold,
                        tm,
                    )
                else:
                    th = max(float(np.quantile(sub, q_high)), tm)
                if floor_with_global:
                    tl = max(tl, g_tl)
                    tm = max(tm, g_tm, tl)
                    th = max(th, g_th, tm)
                built[g] = ProtocolTierThresholds(tau_low=tl, tau_mid=tm, tau_high=th)

        return cls(
            tcp=built[PROTO_TCP],
            udp=built[PROTO_UDP],
            other=built[PROTO_OTHER],
            floor_with_global=bool(floor_with_global),
            spot_risk_q=float(use_spot_q_for_high) if use_spot_q_for_high is not None else None,
            **kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "TCP": self.tcp.to_dict(),
            "UDP": self.udp.to_dict(),
            "OTHER": self.other.to_dict(),
            "window_seconds": self.window_seconds,
            "floor_with_global": self.floor_with_global,
            "spot_risk_q": self.spot_risk_q,
        }


class PerProtocolCausalTieredConfirmer:
    """Strictly causal O(1)-amortized 3-tier confirmer with floor-protected per-protocol thresholds."""

    def __init__(self, config: PerProtocolTieredConfig) -> None:
        self.config = config
        self._window_us = int(config.window_seconds) * 1_000_000
        self._sources: dict[str, list[Any]] = {}
        self._dst_services: dict[tuple[str, int, int], list[Any]] = {}
        self._seen = 0
        self._tier_counts: dict[AlarmTier, int] = {
            "normal": 0,
            "red": 0,
            "orange": 0,
            "orange_ddos": 0,
            "yellow": 0,
        }

    def reset(self) -> None:
        self._sources.clear()
        self._dst_services.clear()
        self._seen = 0
        for key in self._tier_counts:
            self._tier_counts[key] = 0

    def _prune_stale(self, cutoff_us: int) -> None:
        for k in [k for k, st in self._sources.items() if st[3] < cutoff_us]:
            del self._sources[k]
        for k in [k for k, st in self._dst_services.items() if st[3] < cutoff_us]:
            del self._dst_services[k]

    def evaluate(
        self,
        score: float,
        *,
        proto_group: int,
        timestamp_us: int,
        source_ip: str,
        dst_ip: str | None = None,
        dst_port: int | None = None,
        protocol: int | None = None,
        tau_high_override: float | None = None,
    ) -> TieredAlarmDecision:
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

        thr = cfg.for_group(int(proto_group))
        tl, tm, th = thr.tau_low, thr.tau_mid, thr.tau_high
        if tau_high_override is not None:
            th = max(float(tau_high_override), tm)

        hit_high = sc > th
        hit_mid = sc > tm
        hit_low = sc > tl

        st = self._sources.get(src)
        if st is None:
            st = [deque(), 0, 0, ts]
            self._sources[src] = st
        entries = st[0]
        entries.append((ts, hit_mid, hit_low))
        if hit_mid:
            st[1] += 1
        if hit_low:
            st[2] += 1
        st[3] = ts
        while entries and entries[0][0] < cutoff:
            _, om, ol = entries.popleft()
            if om:
                st[1] -= 1
            if ol:
                st[2] -= 1
        src_tot = len(entries)
        src_rm = st[1] / src_tot if src_tot else 0.0
        src_rl = st[2] / src_tot if src_tot else 0.0

        ddos_hits = 0
        ddos_distinct = 0
        ddos_ratio = 0.0
        ddos_trig = False
        if cfg.enable_ddos_channel and dst_ip is not None and dst_port is not None and protocol is not None:
            dkey = (str(dst_ip), int(dst_port), int(protocol))
            dst_st = self._dst_services.get(dkey)
            if dst_st is None:
                dst_st = [deque(), 0, {}, ts]
                self._dst_services[dkey] = dst_st
            d_ent = dst_st[0]
            d_ent.append((ts, hit_mid, src))
            if hit_mid:
                dst_st[1] += 1
                dst_st[2][src] = dst_st[2].get(src, 0) + 1
            dst_st[3] = ts
            while d_ent and d_ent[0][0] < cutoff:
                _, om, osrc = d_ent.popleft()
                if om:
                    dst_st[1] -= 1
                    rem = dst_st[2].get(osrc, 0) - 1
                    if rem <= 0:
                        dst_st[2].pop(osrc, None)
                    else:
                        dst_st[2][osrc] = rem
            d_tot = len(d_ent)
            ddos_hits = dst_st[1]
            ddos_distinct = len(dst_st[2])
            ddos_ratio = ddos_hits / d_tot if d_tot else 0.0
            ddos_trig = (
                hit_mid
                and ddos_hits >= cfg.ddos_min_hits
                and ddos_distinct >= cfg.ddos_min_distinct_sources
                and ddos_ratio >= cfg.ddos_min_ratio
            )

        orange_trig = cfg.enable_orange and hit_mid and st[1] >= cfg.mid_min_hits and src_rm >= cfg.mid_min_ratio
        yellow_trig = cfg.enable_yellow and hit_low and st[2] >= cfg.low_min_hits and src_rl >= cfg.low_min_ratio
        is_burst = orange_trig or ddos_trig or yellow_trig

        tier: AlarmTier = "normal"
        if cfg.enable_red and hit_high:
            tier = "red"
        elif orange_trig:
            tier = "orange"
        elif ddos_trig:
            tier = "orange_ddos"
        elif yellow_trig:
            tier = "yellow"

        self._tier_counts[tier] += 1
        return TieredAlarmDecision(
            is_anomaly=(tier != "normal"),
            tier=tier,
            is_burst_confirmed=is_burst,
            score=sc,
            source_window_total=src_tot,
            source_hits_mid=st[1],
            source_ratio_mid=src_rm,
            source_hits_low=st[2],
            source_ratio_low=src_rl,
            ddos_hits=ddos_hits,
            ddos_distinct_sources=ddos_distinct,
            ddos_ratio=ddos_ratio,
        )

    def evaluate_batch(
        self,
        scores: NDArray[np.floating],
        *,
        proto_groups: NDArray[np.integer] | Sequence[int],
        timestamps_us: NDArray[np.integer] | Sequence[int],
        source_ips: Sequence[str] | NDArray[np.str_],
        dst_ips: Sequence[str] | NDArray[np.str_] | None = None,
        dst_ports: Sequence[int] | NDArray[np.integer] | None = None,
        protocols: Sequence[int] | NDArray[np.integer] | None = None,
        dynamic_tau_high: NDArray[np.floating] | None = None,
    ) -> dict[str, np.ndarray]:
        sc_arr = np.asarray(scores, dtype=np.float64)
        pg_arr = np.asarray(proto_groups, dtype=np.int8)
        ts_arr = np.asarray(timestamps_us, dtype=np.int64)
        n = int(sc_arr.size)
        if pg_arr.size != n or ts_arr.size != n or len(source_ips) != n:
            raise ValueError("scores, proto_groups, timestamps_us, and source_ips must have identical length")
        if dynamic_tau_high is not None and len(dynamic_tau_high) != n:
            raise ValueError("dynamic_tau_high must match scores length")

        decisions = np.zeros(n, dtype=np.bool_)
        burst_flags = np.zeros(n, dtype=np.bool_)
        tiers = np.empty(n, dtype="<U12")
        has_dst = dst_ips is not None and dst_ports is not None and protocols is not None

        for i in range(n):
            res = self.evaluate(
                float(sc_arr[i]),
                proto_group=int(pg_arr[i]),
                timestamp_us=int(ts_arr[i]),
                source_ip=str(source_ips[i]),
                dst_ip=str(dst_ips[i]) if has_dst else None,
                dst_port=int(dst_ports[i]) if has_dst else None,
                protocol=int(protocols[i]) if has_dst else None,
                tau_high_override=float(dynamic_tau_high[i]) if dynamic_tau_high is not None else None,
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
            "thresholds_by_protocol": self.config.to_dict(),
        }
