"""E1 empirical and E2/E3 EVT threshold comparison using unsealed E6 splits."""
from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import genpareto

from experiments.runners.evaluate_tiered_m05 import ensure_eval_metadata
from experiments.runners.evaluate_model_adaptation import _clone_store_dir, compute_stream_metrics
from src.adaptation.validator import ValidationPolicy
from src.application.adaptive_model_pipeline import AdaptiveModelPipeline
from src.config_loader import DEFAULT_CONFIG_PATH, load_config
from src.registry.bundle_store import BundleStore
from src.threshold.adaptive_threshold import TieredAdaptationPolicy
from src.threshold.alarm_confirmation import CausalTieredAlarmConfirmer, TieredConfirmationConfig
from src.threshold.calibrator import calibrate_initial_threshold

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "experiments/fpr_reduction/05_evt_thresholds/evt_thresholds_experiment.json"
TIERS = ("low", "mid", "high")


def empirical_thresholds(scores: np.ndarray, risks: dict[str, float]) -> dict:
    s = np.asarray(scores, dtype=np.float64)
    return {k: float(np.quantile(s, 1.0 - float(risks[k]), method="higher")) for k in TIERS}


def pot_thresholds(scores: np.ndarray, pot_q: float, risks: dict[str, float], min_tail: int) -> dict:
    """Fit GPD to excesses over u; all fallback thresholds are empirical normal quantiles."""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or not s.size or not np.isfinite(s).all() or (s < 0).any():
        raise ValueError("POT input must contain finite non-negative normal scores")
    fallback = empirical_thresholds(s, risks)
    u = float(np.quantile(s, pot_q, method="higher"))
    excess = s[s > u] - u
    result = {"thresholds": fallback, "u": u, "tail_count": int(excess.size), "p_u": float(excess.size / len(s)),
              "shape": None, "scale": None, "fallback": True, "fallback_reason": None}
    if excess.size < min_tail:
        result["fallback_reason"] = f"tail_count<{min_tail}"
        return result
    try:
        shape, _, scale = genpareto.fit(excess, floc=0)
        if not np.isfinite([shape, scale]).all() or scale <= 0 or abs(shape) > 1.0:
            raise ValueError("unstable GPD parameters")
        fitted = {}
        for tier in TIERS:
            risk = float(risks[tier])
            if risk <= 0 or risk >= result["p_u"]:
                raise ValueError("requested risk is outside fitted tail probability")
            fitted[tier] = float(u + scale * np.log(result["p_u"] / risk) if abs(shape) < 1e-8
                                  else u + (scale / shape) * ((result["p_u"] / risk) ** shape - 1.0))
        if not all(np.isfinite(list(fitted.values()))) or not (fitted["low"] <= fitted["mid"] <= fitted["high"]):
            raise ValueError("non-finite or unordered GPD thresholds")
        result.update(thresholds=fitted, shape=float(shape), scale=float(scale), fallback=False)
    except (ValueError, FloatingPointError, OverflowError) as exc:
        result["fallback_reason"] = str(exc)
    return result


class OnlineEVTConfirmer(CausalTieredAlarmConfirmer):
    """Causal threshold learner: decisions use current thresholds, updates affect later rows."""
    def __init__(self, config: TieredConfirmationConfig, risks: dict, pot_q: float, min_tail: int,
                 buffer_size: int, min_rows: int, update_every: int):
        super().__init__(config)
        self.risks, self.pot_q, self.min_tail = risks, pot_q, min_tail
        self.buffer = deque(maxlen=buffer_size)
        self.min_rows, self.update_every = min_rows, update_every
        self.online_rows = self.fallbacks = self.rejected_updates = 0
        self.bound_model_id = None

    def bind_model(self, model_id: str, calibration_scores: np.ndarray, seq: int) -> None:
        # New encoder => fresh normal-calibration score distribution and empty online buffer.
        fitted = pot_thresholds(calibration_scores, self.pot_q, self.risks, self.min_tail)
        self.buffer.clear()
        self.bound_model_id = model_id
        self.update_thresholds(tau_low=fitted["thresholds"]["low"], tau_mid=fitted["thresholds"]["mid"],
                               tau_high=fitted["thresholds"]["high"], seq=seq, reason="model_rebind_normal_calibration")

    def evaluate(self, score: float, **kwargs):
        current = super().evaluate(score, **kwargs)
        self.online_rows += 1
        # Trusted normal candidates only; no labels enter the update path.
        if current.tier == "normal" and float(score) <= self.config.tau_low:
            self.buffer.append(float(score))
        if self.online_rows % self.update_every == 0 and len(self.buffer) >= self.min_rows:
            fit = pot_thresholds(np.asarray(self.buffer), self.pot_q, self.risks, self.min_tail)
            if fit["fallback"]:
                self.fallbacks += 1
            else:
                t = fit["thresholds"]
                self.update_thresholds(tau_low=t["low"], tau_mid=t["mid"], tau_high=t["high"],
                                       seq=self.online_rows, reason="causal_reliable_normal_evt")
        return current


class RebindingPipeline(AdaptiveModelPipeline):
    """Refresh threshold statistics whenever M05 activates a new encoder."""
    def __init__(self, *args, calibration_matrix: np.ndarray, **kwargs):
        self._calibration_matrix = calibration_matrix
        super().__init__(*args, **kwargs)

    def _process_scored_vector(self, *args, **kwargs):
        before = self.active_loaded.bundle.model_id
        result = super()._process_scored_vector(*args, **kwargs)
        after = self.active_loaded.bundle.model_id
        if after != before and hasattr(self.alarm_confirmer, "bind_model"):
            scores = self.active_loaded.scorer.score_batch(self._calibration_matrix, batch_size=1024)
            self.alarm_confirmer.bind_model(after, scores, int(kwargs["seq"]) + 1)
        return result


class RecalibratingStaticConfirmer(CausalTieredAlarmConfirmer):
    """Keep E1/E2 static within a model epoch and recalibrate after encoder changes."""
    def __init__(self, config: TieredConfirmationConfig, risks: dict, method: str,
                 pot_q: float, min_tail: int):
        super().__init__(config)
        self.risks, self.method, self.pot_q, self.min_tail = risks, method, pot_q, min_tail
        self.bound_model_id = None
        self.fit_history = []

    def bind_model(self, model_id: str, calibration_scores: np.ndarray, seq: int) -> None:
        fit = (pot_thresholds(calibration_scores, self.pot_q, self.risks, self.min_tail)
               if self.method == "pot" else
               {"thresholds": empirical_thresholds(calibration_scores, self.risks), "fallback": False,
                "method": "empirical"})
        t = fit["thresholds"]
        self.update_thresholds(tau_low=t["low"], tau_mid=t["mid"], tau_high=t["high"],
                               seq=seq, reason="model_rebind_normal_calibration")
        self.bound_model_id = model_id
        self.fit_history.append({"model_id": model_id, "seq": seq, "fit": fit})


def tier_report(tiers: np.ndarray, labels: np.ndarray) -> dict:
    truth = labels != "BENIGN"
    return {tier: {"count": int(np.count_nonzero(tiers == tier)),
                   "tp": int(np.count_nonzero((tiers == tier) & truth)),
                   "fp": int(np.count_nonzero((tiers == tier) & ~truth))}
            for tier in ("red", "orange", "orange_ddos", "yellow", "normal")}


def run_one(name: str, method: str, risk_name: str, fit: dict, split: str, *, spec: dict,
            base_config: dict, base_store: Path, cal: np.ndarray, matrix: np.ndarray, labels: np.ndarray,
            meta: dict, adaptive: bool = False) -> dict:
    p = spec["c0_profile"]
    cfg = dict(base_config, model_adaptation=True, threshold_quantile=.999,
               threshold_min_confidence_ratio=p["min_confidence_ratio"], threshold_max_anomaly_ratio=p["max_anomaly_ratio"],
               adapt_lr=p["adapt_lr"], adapt_max_epochs=p["adapt_max_epochs"])
    short = "prev" if split == "previous_distribution_test" else "ref"
    risk = spec["risk_profiles"][risk_name]
    with TemporaryDirectory(prefix=f"evt_{name}_{short}_") as td:
        store = _clone_store_dir(base_store, Path(td) / "store")
        loaded = store.load_bundle(spec["base_bundle_id"], device=str(cfg["device"]))
        if loaded.bundle.model_id != spec["base_model_id"]:
            raise RuntimeError("Base bundle model_id differs from the pinned experiment config")
        cal_scores = loaded.scorer.score_batch(cal, batch_size=1024)
        qs = {"high": p["q_high"], "mid": p["q_mid"], "low": p["q_low"]}
        thr_meta = calibrate_initial_threshold(cal_scores, model_id=loaded.bundle.model_id, quantile=.999,
                    confidence_quantile=p["confidence_quantile"], valid_from_seq=0, tiered_quantiles=qs)
        tid, _, _ = store.save_threshold(thr_meta)
        bid = f"{spec['base_bundle_id']}-evt-{name}-{short}"
        store.create_bundle(model_id=loaded.bundle.model_id, preprocessing_id=loaded.bundle.preprocessing_id,
                            threshold_id=tid, valid_from_seq=0, bundle_id=bid)
        loaded = store.activate_bundle(bid, device=str(cfg["device"]))
        t = fit["thresholds"]
        tc = TieredConfirmationConfig(tau_low=t["low"], tau_mid=t["mid"], tau_high=t["high"],
            q_low=1-risk["low"], q_mid=1-risk["mid"], q_high=1-risk["high"],
            enable_red=True, enable_orange=True, enable_ddos_channel=True, enable_yellow=True,
            mid_min_hits=10, mid_min_ratio=.4, ddos_min_hits=10, ddos_min_distinct_sources=3,
            ddos_min_ratio=.4, low_min_hits=15, low_min_ratio=.95)
        if adaptive:
            ac = spec["adaptive"]
            confirmer = OnlineEVTConfirmer(tc, risk, ac["pot_quantile"], spec["min_tail_count"],
                ac["buffer_size"], ac["min_update_rows"], ac["update_every"])
            confirmer.bind_model(loaded.bundle.model_id, cal_scores, 0)
        else:
            confirmer = RecalibratingStaticConfirmer(tc, risk, method,
                float(fit.get("pot_quantile", .95)), spec["min_tail_count"])
            confirmer.bind_model(loaded.bundle.model_id, cal_scores, 0)
        policy = ValidationPolicy(max_anomaly_ratio=p["max_anomaly_ratio"], min_confidence_ratio=p["min_confidence_ratio"])
        tier_policy = TieredAdaptationPolicy.from_config(cfg, update_mode="median_scaled", freeze_on_confirmed_burst=True, enabled=False)
        pipe = RebindingPipeline(loaded_bundle=loaded, bundle_store=store, config=cfg, run_id=f"evt-{name}-{short}",
            policy=policy, threshold_mode="recalibrated", confidence_quantile=p["confidence_quantile"],
            replay_mix_ratio=p["replay_mix_ratio"], alarm_confirmer=confirmer, freeze_adaptation_on_confirmed_burst=True,
            min_burst_alarms_to_freeze=1, adaptive_tiered_thresholds=False, tiered_policy=tier_policy,
            calibration_matrix=cal)
        pipe.seed_replay_anchors(cal)
        start = time.perf_counter()
        stream = pipe.process_matrix(matrix, start_seq=0, batch_size=128, keep_detections=False,
            timestamps_us=meta[short]["avail_us"], source_ips=meta[short]["src_ip"], dst_ips=meta[short]["dst_ip"],
            dst_ports=meta[short]["dst_port"], protocols=meta[short]["proto"])
        seconds = time.perf_counter() - start
        pred, scores, tiers = stream["decisions"], stream["scores"], np.asarray(stream["alarm_tiers"], dtype=str)
        metrics = compute_stream_metrics(labels, scores, pred)
        metrics.update({"alarm_layers": tier_report(tiers, labels), "inference_ms_per_record": seconds*1000/len(labels),
            "adaptation": {"drift_events": len(stream["drift_events"]), "model_activations": pipe.total_activations,
                "model_rejections": pipe.total_rejections, "cooldown_skips": pipe.total_cooldown_skips,
                "burst_freezes": pipe.total_burst_freezes}, "thresholds": confirmer.summary()["thresholds"],
            "threshold_history": confirmer.threshold_history, "gpd_fit": fit,
            "online_buffer_rows": len(confirmer.buffer) if adaptive else None,
            "online_fallbacks": confirmer.fallbacks if adaptive else 0,
            "threshold_model_ids": ([x["model_id"] for x in confirmer.fit_history] if not adaptive
                                    else [confirmer.bound_model_id]),
            "model_id_after": pipe.active_loaded.bundle.model_id})
        return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--output-dir", type=Path)
    args = ap.parse_args()
    spec = json.loads(args.config.read_text(encoding="utf-8"))
    if set(spec["sealed_splits"]) != {"adaptation_stream", "final_test"}:
        raise ValueError("Sealed split policy mismatch")
    out = args.output_dir or ROOT / spec["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    final = out / "metrics.json"
    if final.exists():
        raise FileExistsError(f"Refusing to overwrite {final}")
    z = np.load(ROOT / spec["matrices"], allow_pickle=False)
    labels = {"previous_distribution_test": np.full(len(z["prev"]), "BENIGN", dtype="<U32"),
              "reference_validation": z["ref_labels"].astype(str)}
    meta = ensure_eval_metadata(metadata_path=ROOT/spec["metadata"], dataset=ROOT/"data/raw/cicids2017/GeneratedLabelledFlows.zip",
        splits_dir=ROOT/"data/manifests/cicids2017", expected_ref_labels=labels["reference_validation"], expected_prev_len=len(labels["previous_distribution_test"]))
    base_store = ROOT / spec["base_store"]
    base_config = load_config(DEFAULT_CONFIG_PATH)
    base_loaded = BundleStore(base_store).load_bundle(spec["base_bundle_id"], device=str(base_config["device"]))
    if base_loaded.bundle.model_id != spec["base_model_id"]:
        raise RuntimeError("Pinned C0 bundle/model identity changed")
    cal = z["cal"]
    cal_scores = base_loaded.scorer.score_batch(cal, batch_size=1024)
    baseline = empirical_thresholds(cal_scores, {"low": .11, "mid": .02, "high": .0005})
    c0_expected = json.loads((out / "c0_reproduction.json").read_text(encoding="utf-8"))
    if not c0_expected.get("c0_match"):
        raise RuntimeError("C0 reproduction did not match; stopping before EVT evaluation")
    results = {"c0_reproduction": c0_expected, "candidates": {}, "sealed_splits_opened": []}
    for split, key in (("previous_distribution_test", "prev"), ("reference_validation", "ref")):
        for risk_name, risks in spec["risk_profiles"].items():
            e1 = {"thresholds": empirical_thresholds(cal_scores, risks), "fallback": False, "method": "empirical"}
            name = f"E1_empirical_{risk_name}_{split}"
            results["candidates"][name] = run_one(name, "empirical", risk_name, e1, split, spec=spec,
                base_config=base_config, base_store=base_store, cal=cal, matrix=z[key], labels=labels[split], meta=meta)
            for q in spec["pot_quantiles"]:
                fit = pot_thresholds(cal_scores, q, risks, spec["min_tail_count"])
                fit["pot_quantile"] = q
                name = f"E2_static_pot{q}_{risk_name}_{split}"
                results["candidates"][name] = run_one(name, "pot", risk_name, fit, split, spec=spec,
                    base_config=base_config, base_store=base_store, cal=cal, matrix=z[key], labels=labels[split], meta=meta)
        ac = spec["adaptive"]
        risk_name = ac["risk_profile"]
        fit = pot_thresholds(cal_scores, ac["pot_quantile"], spec["risk_profiles"][risk_name], spec["min_tail_count"])
        name = f"E3_causal_adaptive_{split}"
        results["candidates"][name] = run_one(name, "pot_adaptive", risk_name, fit, split, spec=spec,
            base_config=base_config, base_store=base_store, cal=cal, matrix=z[key], labels=labels[split], meta=meta, adaptive=True)
        print(f"Finished {split}", flush=True)
    temp = out / "metrics.json.tmp"
    temp.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(final)
    rows = []
    for name, m in results["candidates"].items():
        rows.append({"candidate": name, "fpr": m.get("false_positive_rate"), "recall": m.get("recall"), "precision": m.get("precision"),
                     "f1": m.get("f1_score"), "inference_ms_per_record": m.get("inference_ms_per_record")})
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
    print(f"Wrote metrics to {final}")


if __name__ == "__main__":
    main()
