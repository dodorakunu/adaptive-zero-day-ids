"""Evaluate latent second-stage alarm validation on independent C0 adaptive replays."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.mixture import GaussianMixture

from experiments.runners.evaluate_tiered_m05 import ensure_eval_metadata, ensure_unsealed_matrices
from experiments.runners.evaluate_model_adaptation import _clone_store_dir
from src.adaptation.validator import ValidationPolicy
from src.application.adaptive_model_pipeline import AdaptiveModelPipeline
from src.config_loader import DEFAULT_CONFIG_PATH, load_config
from src.registry.bundle_store import BundleStore
from src.threshold.adaptive_threshold import TieredAdaptationPolicy
from src.threshold.alarm_confirmation import CausalTieredAlarmConfirmer, TieredConfirmationConfig
from src.threshold.calibrator import calibrate_initial_threshold

_latent_base = import_module("experiments.fpr_reduction.03_latent_distance.evaluate_latent_distance")
extract = _latent_base.extract
binary_metrics = _latent_base.binary_metrics

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "experiments/fpr_reduction/04_latent_alarm_confirmation/latent_distance_l5.json"


def fit_latent_detector(method: str, model, train: np.ndarray, cal: np.ndarray, model_id: str, spec: dict):
    """Fit a detector against normal_training and bind its cutoff to this model ID."""
    ztrain, _ = extract(model, train)
    zcal, _ = extract(model, cal)
    if method == "mahalanobis":
        estimator = LedoitWolf().fit(ztrain)
        cal_scores = estimator.mahalanobis(zcal)
        scorer = lambda matrix: estimator.mahalanobis(extract(model, matrix)[0])
    elif method == "gmm":
        estimator = GaussianMixture(n_components=int(spec["gmm_components"]), covariance_type="full",
                                    reg_covar=1e-6, random_state=42, n_init=2).fit(ztrain)
        cal_scores = -estimator.score_samples(zcal)
        scorer = lambda matrix: -estimator.score_samples(extract(model, matrix)[0])
    elif method == "kmeans":
        estimator = KMeans(n_clusters=int(spec["kmeans_clusters"]), n_init=5, random_state=42).fit(ztrain)
        cal_scores = estimator.transform(zcal).min(axis=1)
        scorer = lambda matrix: estimator.transform(extract(model, matrix)[0]).min(axis=1)
    else:
        raise ValueError(f"Unknown latent method: {method}")
    q = float(spec["latent_threshold_quantile"])
    cutoff = float(np.quantile(cal_scores, q, method="higher"))
    return {"model_id": model_id, "method": method, "cutoff": cutoff, "quantile": q,
            "calibration_rows": int(len(zcal)), "training_rows": int(len(ztrain)),
            "score": scorer, "calibration_scores": cal_scores}


def tier_counts(tiers: np.ndarray, truth: np.ndarray, final_pred: np.ndarray, gate: np.ndarray) -> dict:
    out = {}
    for tier in ("red", "orange", "orange_ddos", "yellow"):
        m = tiers == tier
        out[tier] = {"base_alarm_count": int(m.sum()), "final_alarm_count": int((m & final_pred).sum()),
                     "suppressed_count": int((m & ~final_pred).sum()),
                     "suppressed_fp": int((m & ~final_pred & ~truth).sum()),
                     "suppressed_tp": int((m & ~final_pred & truth).sum()),
                     "base_fp": int((m & ~truth).sum()), "base_tp": int((m & truth).sum()),
                     "latent_pass_count": int((m & gate).sum())}
    return out


def second_stage_decisions(base_pred: np.ndarray, tiers: np.ndarray, latent_pass: np.ndarray,
                           filtered_tiers: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Keep every C0 decision except selected tiers that fail latent confirmation."""
    suppress = np.isin(tiers, filtered_tiers) & ~np.asarray(latent_pass, dtype=bool)
    return np.asarray(base_pred, dtype=bool) & ~suppress, suppress


def preserved_red_min_fpr(tiers: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels)
    benign = labels == "BENIGN"
    if not benign.any():
        return 0.0
    return float(np.count_nonzero((np.asarray(tiers) == "red") & benign) / benign.sum())


def run_c0(method: str, split: str, *, spec: dict, base_cfg: dict, matrices: dict,
           eval_meta: dict, store_root: Path, caches: dict) -> dict:
    matrix = matrices[split][0]
    labels = matrices[split][1]
    short = "prev" if split == "previous_distribution_test" else "ref"
    config = dict(base_cfg)
    profile = {"confidence_quantile": .80, "min_confidence_ratio": .70, "max_anomaly_ratio": .02,
               "adapt_lr": 5e-5, "adapt_max_epochs": 3, "replay_mix_ratio": 1.5}
    config.update({"model_adaptation": True, "threshold_quantile": .999,
                   "threshold_min_confidence_ratio": profile["min_confidence_ratio"],
                   "threshold_max_anomaly_ratio": profile["max_anomaly_ratio"], "adapt_lr": profile["adapt_lr"],
                   "adapt_max_epochs": profile["adapt_max_epochs"]})
    with TemporaryDirectory(prefix=f"l5_{method}_{short}_") as td:
        store = _clone_store_dir(store_root, Path(td) / "store")
        loaded = store.load_bundle(spec["base_bundle_id"], device=str(config["device"]))
        cal = matrices["cal"]
        cal_scores = loaded.scorer.score_batch(cal, batch_size=1024)
        tier_kwargs = {"q_high": .9995, "q_mid": .980, "q_low": .890,
                       "enable_red": True, "enable_orange": True, "enable_ddos_channel": True, "enable_yellow": True,
                       "mid_min_hits": 10, "mid_min_ratio": .40, "ddos_min_hits": 10,
                       "ddos_min_distinct_sources": 3, "ddos_min_ratio": .40, "low_min_hits": 15,
                       "low_min_ratio": .95}
        tier_q = {"high": tier_kwargs["q_high"], "mid": tier_kwargs["q_mid"], "low": tier_kwargs["q_low"]}
        threshold_meta = calibrate_initial_threshold(cal_scores, model_id=loaded.bundle.model_id,
            quantile=.999, confidence_quantile=.80, valid_from_seq=0, tiered_quantiles=tier_q)
        tid, _, _ = store.save_threshold(threshold_meta)
        bid = f"{spec['base_bundle_id']}-latent-l5-{method}-{short}"
        store.create_bundle(model_id=loaded.bundle.model_id, preprocessing_id=loaded.bundle.preprocessing_id,
                            threshold_id=tid, valid_from_seq=0, bundle_id=bid)
        loaded = store.activate_bundle(bid, device=str(config["device"]))
        confirmer = CausalTieredAlarmConfirmer(TieredConfirmationConfig.from_calibration_scores(cal_scores, **tier_kwargs))
        policy = ValidationPolicy(max_anomaly_ratio=.02, min_confidence_ratio=.70)
        tier_policy = TieredAdaptationPolicy.from_config(config, update_mode="median_scaled",
                                                         freeze_on_confirmed_burst=True, enabled=True)
        pipe = AdaptiveModelPipeline(loaded_bundle=loaded, bundle_store=store, config=config,
            run_id=f"latent-l5-{method}-{short}", policy=policy, threshold_mode="recalibrated",
            confidence_quantile=.80, replay_mix_ratio=1.5, alarm_confirmer=confirmer,
            freeze_adaptation_on_confirmed_burst=True, min_burst_alarms_to_freeze=1,
            adaptive_tiered_thresholds=True, tiered_policy=tier_policy)
        pipe.seed_replay_anchors(cal)
        started = time.perf_counter()
        stream = pipe.process_matrix(matrix, start_seq=0, batch_size=128, keep_detections=False,
            timestamps_us=eval_meta[short]["avail_us"], source_ips=eval_meta[short]["src_ip"],
            dst_ips=eval_meta[short]["dst_ip"], dst_ports=eval_meta[short]["dst_port"],
            protocols=eval_meta[short]["proto"])
        inference_seconds = time.perf_counter() - started
        tiers = np.asarray(stream["alarm_tiers"], dtype=str)
        base_pred = np.asarray(stream["decisions"], dtype=bool)
        # Re-encode normal reference records with each activated model and bind each detector to model_id.
        latent_scores = np.full(len(matrix), np.nan, dtype=np.float64)
        transitions = stream["bundle_transitions"]
        transitions = sorted((int(i), str(b)) for i, b in transitions)
        for i, (start, bundle_id) in enumerate(transitions):
            end = transitions[i + 1][0] if i + 1 < len(transitions) else len(matrix)
            active = store.load_bundle(bundle_id, device=str(config["device"]))
            model_id = active.bundle.model_id
            key = (method, model_id)
            if key not in caches:
                caches[key] = fit_latent_detector(method, active.model, matrices["train"], cal, model_id, spec)
            record = caches[key]
            if record["model_id"] != model_id:
                raise RuntimeError("Latent statistic/model identity mismatch")
            latent_scores[start:end] = record["score"](matrix[start:end])
        if not np.isfinite(latent_scores).all():
            raise RuntimeError("Every stream row must receive a model-matched latent score")
        cal_cache = caches[(method, loaded.bundle.model_id)]
        # The gate threshold is per active model and comes only from normal_calibration.
        gate = np.zeros(len(matrix), dtype=bool)
        for i, (start, bundle_id) in enumerate(transitions):
            end = transitions[i + 1][0] if i + 1 < len(transitions) else len(matrix)
            active = store.load_bundle(bundle_id, device=str(config["device"]))
            cutoff = caches[(method, active.bundle.model_id)]["cutoff"]
            gate[start:end] = latent_scores[start:end] > cutoff
        truth = np.asarray(labels) != "BENIGN"
        scenarios = {}
        for scenario, filtered_tiers in spec["scenarios"].items():
            final_pred, suppress = second_stage_decisions(base_pred, tiers, gate, filtered_tiers)
            met = binary_metrics(np.asarray(labels), final_pred, np.asarray(stream["scores"], dtype=float))
            met.update({"blocked_fp": int(np.count_nonzero(suppress & ~truth)),
                        "lost_tp": int(np.count_nonzero(suppress & truth)),
                        "base_fp": int(np.count_nonzero(base_pred & ~truth)),
                        "base_tp": int(np.count_nonzero(base_pred & truth)),
                        "alarm_layers": tier_counts(tiers, truth, final_pred, gate),
                        "inference_ms_per_record": float((inference_seconds + (time.perf_counter()-started-inference_seconds))*1000/len(labels)),
                        "base_stream_ms_per_record": float(stream["total_seconds"]*1000/len(labels)),
                        "adaptation":{"drift_events":len(stream["drift_events"]),"model_activations":pipe.total_activations,
                                       "model_rejections":pipe.total_rejections,"cooldown_skips":pipe.total_cooldown_skips,
                                       "burst_freezes":pipe.total_burst_freezes,"tier_threshold_updates":pipe.total_tiered_updates},
                        "latent_stat_model_ids":sorted({caches[(method, store.load_bundle(b,device=str(config["device"])).bundle.model_id)]["model_id"] for _,b in transitions}),
                        "latent_threshold_quantile":spec["latent_threshold_quantile"],
                        "latent_calibration_target_fpr":spec["latent_calibration_target_fpr"]})
            scenarios[scenario] = met
        return {"base":binary_metrics(np.asarray(labels),base_pred,np.asarray(stream["scores"])),
                "scenarios":scenarios,"transitions":transitions,"pipeline_summary":pipe.summary(),
                "c0_alarm_tiers":tier_counts(tiers,truth,base_pred,np.ones(len(gate),dtype=bool))}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,default=CONFIG); ap.add_argument("--output-dir",type=Path)
    ap.add_argument("--replace-partial-output",action="store_true")
    args=ap.parse_args(); spec=json.loads(args.config.read_text(encoding="utf-8"))
    if set(spec["sealed_splits"])!={"adaptation_stream","final_test"}: raise ValueError("SDD 9.1 split policy violation")
    out=args.output_dir or ROOT/spec["output_dir"]
    if not args.replace_partial_output and out.exists() and any(out.iterdir()): raise FileExistsError(f"Refusing to overwrite outputs: {out}")
    out.mkdir(parents=True,exist_ok=True)
    loaded_matrices=np.load(ROOT/spec["matrices"],allow_pickle=False)
    labels_prev=np.full(len(loaded_matrices["prev"]),"BENIGN",dtype="<U32")
    labels_ref=loaded_matrices["ref_labels"].astype(str)
    mats={"train":loaded_matrices["train"],"cal":loaded_matrices["cal"],
          "previous_distribution_test":(loaded_matrices["prev"],labels_prev),
          "reference_validation":(loaded_matrices["ref"],labels_ref)}
    base_store=ROOT/spec["base_store"]
    eval_meta=ensure_eval_metadata(metadata_path=ROOT/spec["metadata"],dataset=ROOT/"data/raw/cicids2017/GeneratedLabelledFlows.zip",
        splits_dir=ROOT/"data/manifests/cicids2017",expected_ref_labels=labels_ref,expected_prev_len=len(labels_prev))
    base_cfg=load_config(DEFAULT_CONFIG_PATH); method_results={}; caches={}
    for method in spec["methods"]:
        method_results[method]={}
        for split in ("previous_distribution_test","reference_validation"):
            print(f"Running independent C0 replay: {method}/{split}",flush=True)
            method_results[method][split]=run_c0(method,split,spec=spec,base_cfg=base_cfg,matrices=mats,
                                                  eval_meta=eval_meta,store_root=base_store,caches=caches)
    rows=[]
    for method,splits in method_results.items():
        for split,data in splits.items():
            base=data["base"]
            for scenario,m in data["scenarios"].items():
                rows.append({"method":method,"scenario":scenario,"split":split,"C0_fpr":base["fpr"],
                             "C0_recall":base["recall"],"C0_precision":base["precision"],"C0_f1":base["f1_score"],**m})
    frame=pd.DataFrame(rows); frame.to_csv(out/"comparison.csv",index=False)
    pd.DataFrame([{**{"method":method,"split":split},"tiers":data["scenarios"][scenario]["alarm_layers"]}
                  for method,splits in method_results.items() for split,data in splits.items()
                  for scenario in spec["scenarios"]]).to_csv(out/"tier_metrics.csv",index=False)
    # Minimum Tuesday FPR when red alarms are retained: all red-tier benign alarms are irreducible.
    truthn=int(np.count_nonzero(labels_ref=="BENIGN"))
    red_fp=max(v["reference_validation"]["c0_alarm_tiers"]["red"]["base_fp"] for v in method_results.values())
    summary={"base_model_id":spec["base_model_id"],"methods":method_results,
             "latent_detector_cache":[{"method":v["method"],"model_id":v["model_id"],"cutoff":v["cutoff"],
                                      "quantile":v["quantile"],"training_rows":v["training_rows"],"calibration_rows":v["calibration_rows"]}
                                     for v in caches.values()],
             "theoretical_minimum_fpr_preserving_red":{"reference_validation":red_fp/truthn,
                 "reference_red_fp":red_fp,"reference_benign_rows":truthn,
                 "previous_distribution_test":52/len(labels_prev),"previous_red_fp":52,"previous_benign_rows":len(labels_prev)},
             "data_policy":"Only normal_training, normal_calibration, previous_distribution_test, and reference_validation arrays were used. adaptation_stream and final_test were never opened.",
             "second_stage_policy":"C0 scores, tiers, adaptation decisions, model updates and tier updates are computed unchanged. Latent validation is applied only to final alarm outputs.",
             "output_files":["comparison.csv","tier_metrics.csv","metrics.json"]}
    (out/"metrics.json").write_text(json.dumps(summary,indent=2,default=lambda x:float(x) if isinstance(x,np.generic) else str(x)),encoding="utf-8")
    print(f"L5 output: {out}",flush=True)

if __name__=="__main__": main()
