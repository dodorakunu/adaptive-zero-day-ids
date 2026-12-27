"""Frozen E6 latent-distance and reconstruction-score fusion experiment (SDD 9.1 safe)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.mixture import GaussianMixture
from sklearn.covariance import LedoitWolf

from src.registry.bundle_store import BundleStore

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "experiments/fpr_reduction/03_latent_distance/latent_distance_experiment.json"
MATRICES = ROOT / "artifacts/experiments/m05_e6_conn_hist_log1p_matrices.npz"
BASELINE = ROOT / "artifacts/experiments/latent_distance_experiment/c0_replay_utf8/tiered_m05_metrics.json"


def empirical_percentile(calibration: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Map scores to a [0,1] normal-calibration empirical CDF, preserving ties safely."""
    ref = np.sort(np.asarray(calibration, dtype=np.float64))
    x = np.asarray(values, dtype=np.float64)
    if ref.ndim != 1 or len(ref) == 0 or not np.isfinite(ref).all() or not np.isfinite(x).all():
        raise ValueError("Scores must be nonempty and finite")
    return np.searchsorted(ref, x, side="right").astype(np.float64) / len(ref)


def binary_metrics(labels: np.ndarray, pred: np.ndarray, scores: np.ndarray) -> dict:
    truth = np.asarray(labels) != "BENIGN"
    pred = np.asarray(pred, dtype=bool)
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[False, True]).ravel()
    benign = ~truth
    out = {"accuracy": float(accuracy_score(truth, pred)),
           "precision": float(precision_score(truth, pred, zero_division=0)),
           "recall": float(recall_score(truth, pred, zero_division=0)),
           "f1_score": float(f1_score(truth, pred, zero_division=0)),
           "roc_auc": float(roc_auc_score(truth, scores)) if truth.any() and benign.any() else None,
           "pr_auc": float(average_precision_score(truth, scores)) if truth.any() and benign.any() else None,
           "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
           "fpr": float(fp / max(1, benign.sum()))}
    for attack in ("FTP-PATATOR", "SSH-PATATOR"):
        mask = np.asarray(labels) == attack
        out[attack.lower().replace("-", "_") + "_recall"] = float(pred[mask].mean()) if mask.any() else None
    return out


def target_threshold(calibrated: np.ndarray, target_fpr: float) -> float:
    # Strict score > threshold: use the (1-FPR) empirical calibration quantile.
    return float(np.quantile(calibrated, 1.0 - target_fpr, method="higher"))


def extract(model, matrix: np.ndarray, batch: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    import torch
    model.eval()
    latents, errors = [], []
    with torch.no_grad():
        for start in range(0, len(matrix), batch):
            x = torch.as_tensor(matrix[start:start + batch], dtype=torch.float32)
            z = model.encoder(x)
            rec = model.decoder(z)
            latents.append(z.cpu().numpy().astype(np.float64))
            errors.append(((rec - x) ** 2).mean(dim=1).cpu().numpy().astype(np.float64))
    return np.vstack(latents), np.concatenate(errors)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--replace-partial-output", action="store_true",
                        help="Replace files left by an interrupted run of this experiment.")
    args = parser.parse_args()
    spec = json.loads(args.config.read_text(encoding="utf-8"))
    allowed = set(spec["allowed_splits"])
    if allowed & set(spec["sealed_splits"]) or set(spec["sealed_splits"]) != {"adaptation_stream", "final_test"}:
        raise ValueError("SDD 9.1 split policy violation")
    out = args.output_dir or ROOT / spec["output_dir"]
    expected_outputs = {"metrics.json", "comparison.csv", "tier_metrics.csv", "attack_specific_metrics.csv",
                        "score_distributions.png", "latent_pca.png", "fpr_recall_tradeoff.png", "confusion_matrices.png"}
    if not args.replace_partial_output and out.exists() and any((out / name).exists() for name in expected_outputs):
        raise FileExistsError(f"Refusing to overwrite existing experiment outputs in: {out}")
    if not MATRICES.is_file():
        raise FileNotFoundError(f"Expected existing unsealed matrices: {MATRICES}")
    out.mkdir(parents=True, exist_ok=True)
    mz = np.load(MATRICES, allow_pickle=False)
    # Matrices cache contains only SDD-allowed partitions; no sealed data is opened.
    labels = {"previous_distribution_test": np.full(len(mz["prev"]), "BENIGN", dtype=str),
              "reference_validation": mz["ref_labels"].astype(str)}
    store = BundleStore(ROOT / spec["base_store"])
    loaded = store.load_bundle(spec["base_bundle_id"], device="cpu")
    if loaded.bundle.model_id != spec["base_model_id"] or loaded.model.input_dim != 18 or loaded.model.latent_dim != 8:
        raise ValueError("Base model identity or dimensions do not match the experiment config")

    started = time.perf_counter()
    z_train, _ = extract(loaded.model, mz["train"])
    z_val, _ = extract(loaded.model, mz["val"])
    z_cal, e_cal = extract(loaded.model, mz["cal"])
    _, e_prev = extract(loaded.model, mz["prev"])
    z_prev, _ = extract(loaded.model, mz["prev"])
    z_ref, e_ref = extract(loaded.model, mz["ref"])
    # Normal-only statistical fits. Labels are not in scope until metric reporting below.
    lw = LedoitWolf().fit(z_train)
    mahal_train = lw.mahalanobis(z_train)
    mahal_cal = lw.mahalanobis(z_cal)
    mahal_prev = lw.mahalanobis(z_prev)
    mahal_ref = lw.mahalanobis(z_ref)
    selected = {}
    gmm_models = {}
    for k in spec["latent_methods"]["gmm_components"]:
        gm = GaussianMixture(n_components=k, covariance_type="full", reg_covar=1e-6,
                             random_state=42, n_init=2).fit(z_train)
        selected[f"gmm_{k}"] = {"validation_mean_nll": float(-gm.score(z_val)), "fit_rows": len(z_train)}
        gmm_models[k] = gm
    best_gmm = min(gmm_models, key=lambda k: selected[f"gmm_{k}"]["validation_mean_nll"])
    gmm_cal = -gmm_models[best_gmm].score_samples(z_cal)
    gmm_prev = -gmm_models[best_gmm].score_samples(z_prev)
    gmm_ref = -gmm_models[best_gmm].score_samples(z_ref)
    km_models = {}
    for k in spec["latent_methods"]["kmeans_clusters"]:
        km = KMeans(n_clusters=k, n_init=5, random_state=42).fit(z_train)
        selected[f"kmeans_{k}"] = {"validation_mean_nearest_distance": float(km.transform(z_val).min(axis=1).mean()), "fit_rows": len(z_train)}
        km_models[k] = km
    best_km = min(km_models, key=lambda k: selected[f"kmeans_{k}"]["validation_mean_nearest_distance"])
    km_cal = km_models[best_km].transform(z_cal).min(axis=1)
    km_prev = km_models[best_km].transform(z_prev).min(axis=1)
    km_ref = km_models[best_km].transform(z_ref).min(axis=1)
    methods = {
        "L1_mahalanobis": (mahal_cal, mahal_prev, mahal_ref),
        "L2_gmm": (gmm_cal, gmm_prev, gmm_ref),
        "L3_kmeans": (km_cal, km_prev, km_ref),
    }
    # Calibration ECDFs are fitted only to normal_calibration. All predeclared alphas retained.
    ecp, epr, erf = empirical_percentile(e_cal, e_cal), empirical_percentile(e_cal, e_prev), empirical_percentile(e_cal, e_ref)
    for name, (sc, sp, sr) in list(methods.items()):
        nc, npv, nr = empirical_percentile(sc, sc), empirical_percentile(sc, sp), empirical_percentile(sc, sr)
        methods[name] = (nc, npv, nr)
        for alpha in spec["latent_methods"]["alpha_candidates"]:
            methods[f"L4_{name[3:]}_alpha_{alpha:.2f}"] = (
                alpha * ecp + (1-alpha) * nc,
                alpha * epr + (1-alpha) * npv,
                alpha * erf + (1-alpha) * nr,
            )
    # Score threshold list precomputed from normal_calibration for every target and scenario.
    rows, metrics = [], {}
    matrices = {"previous_distribution_test": (mz["prev"], e_prev, labels["previous_distribution_test"]),
                "reference_validation": (mz["ref"], e_ref, labels["reference_validation"])}
    for name, (cal_score, prev_score, ref_score) in methods.items():
        for target in spec["target_calibration_fpr"]:
            threshold = target_threshold(cal_score, target)
            metrics.setdefault(name, {})[str(target)] = {"threshold": threshold, "calibration_target_fpr": target, "splits": {}}
            for split, (_, _, lab) in matrices.items():
                score = prev_score if split == "previous_distribution_test" else ref_score
                m = binary_metrics(lab, score > threshold, score)
                metrics[name][str(target)]["splits"][split] = m
                rows.append({"scenario": name, "target_calibration_fpr": target, "threshold": threshold,
                             "split": split, **m})
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
    # L0 values from a fresh C0 replay are retained as a separately sourced baseline.
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    baseprof = baseline["profiles"]["dengeli_adaptif_median"]
    metrics["L0_C0_replay"] = baseprof
    pd.DataFrame([{"scenario": "L0_C0_replay", "split": split, **baseprof[split]} for split in baseprof]).to_csv(out / "tier_metrics.csv", index=False)
    attack_rows = []
    for name in methods:
        entry = metrics[name][str(spec["primary_target_fpr"])]["splits"]["reference_validation"]
        for attack, key in (("FTP-PATATOR", "ftp_patator_recall"), ("SSH-PATATOR", "ssh_patator_recall")):
            attack_rows.append({"scenario": name, "attack": attack, "recall": entry[key]})
    pd.DataFrame(attack_rows).to_csv(out / "attack_specific_metrics.csv", index=False)

    # Figures: raw score distributions and PCA latent view; no label-based model selection.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, vals in (("normal_calibration", e_cal), ("previous_distribution_test", e_prev), ("reference_validation benign", e_ref[labels["reference_validation"]=="BENIGN"])):
        ax.hist(np.log10(np.maximum(vals,1e-12)), bins=80, density=True, histtype="step", label=name)
    ax.set(xlabel="log10 reconstruction MSE", ylabel="density", title="Reconstruction score distributions"); ax.legend(); fig.tight_layout(); fig.savefig(out/"score_distributions.png", dpi=160); plt.close(fig)
    pca = PCA(n_components=2, random_state=42).fit(z_train)
    proj = pca.transform(z_ref)
    ref_lab = labels["reference_validation"]
    fig, ax = plt.subplots(figsize=(7, 6))
    for group in ("BENIGN", "FTP-PATATOR", "SSH-PATATOR"):
        ix = np.flatnonzero(ref_lab == group)
        if len(ix)>5000: ix = np.random.default_rng(42).choice(ix,5000,replace=False)
        ax.scatter(proj[ix,0],proj[ix,1],s=3,alpha=.25,label=group)
    ax.set(title="E6 latent PCA (visualization only)",xlabel="PC1",ylabel="PC2"); ax.legend(markerscale=3); fig.tight_layout(); fig.savefig(out/"latent_pca.png",dpi=160); plt.close(fig)
    # FPR/recall tradeoff over predeclared calibration targets.
    fig, ax = plt.subplots(figsize=(8,5))
    for name in ("L1_mahalanobis","L2_gmm","L3_kmeans","L4_mahalanobis_alpha_0.50","L4_gmm_alpha_0.50","L4_kmeans_alpha_0.50"):
        points=[(metrics[name][str(t)]["splits"]["reference_validation"]["fpr"],
                 metrics[name][str(t)]["splits"]["reference_validation"]["recall"])
                for t in spec["target_calibration_fpr"]]
        ax.plot([p[0] for p in points],[p[1] for p in points],marker="o",label=name)
    ax.set(xlabel="realized reference_validation FPR",ylabel="recall",title="Calibration target vs evaluation tradeoff"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out/"fpr_recall_tradeoff.png",dpi=160); plt.close(fig)
    fig, axes=plt.subplots(1,2,figsize=(8,3.5))
    target=str(spec["primary_target_fpr"])
    for ax,split in zip(axes,("previous_distribution_test","reference_validation")):
        # Reference matrices use actual scenario predictions; show L1 at the primary target.
        score=methods["L1_mahalanobis"][1 if split.startswith("previous") else 2]
        lab=labels[split]; threshold=metrics["L1_mahalanobis"][target]["threshold"]
        mat=confusion_matrix(lab!="BENIGN",score>threshold,labels=[False,True]); ax.imshow(mat,cmap="Blues"); ax.set_title(split)
        ax.set_xticks([0,1],labels=["normal","attack"]); ax.set_yticks([0,1],labels=["normal","attack"])
        for (i,j),v in np.ndenumerate(mat): ax.text(j,i,str(v),ha="center",va="center")
    fig.tight_layout(); fig.savefig(out/"confusion_matrices.png",dpi=160); plt.close(fig)
    primary_score = methods["L2_gmm"][2]
    primary_pred = primary_score > metrics["L2_gmm"][target]["threshold"]
    truth = ref_lab != "BENIGN"
    group_masks = {"Benign": ~truth, "True Positive": truth & primary_pred,
                   "False Positive": ~truth & primary_pred, "True Negative": ~truth & ~primary_pred,
                   "False Negative": truth & ~primary_pred, "FTP-PATATOR": ref_lab == "FTP-PATATOR",
                   "SSH-PATATOR": ref_lab == "SSH-PATATOR"}
    latent_groups = {}
    for group, mask in group_masks.items():
        block = z_ref[mask]
        latent_groups[group] = {"count": int(mask.sum()),
                                "mean": block.mean(axis=0).tolist() if len(block) else [],
                                "std": block.std(axis=0).tolist() if len(block) else [],
                                "score_rule_for_outcomes": "L2 selected GMM, target_calibration_fpr=0.001"}
    summary={"base_model_id":loaded.bundle.model_id,"normal_fit_rows":int(len(z_train)),"normal_validation_rows":int(len(z_val)),
             "normal_calibration_rows":int(len(z_cal)),"selected_hyperparameters":{"gmm_components":best_gmm,"kmeans_clusters":best_km},
             "candidate_validation_diagnostics":selected,"latent_group_distributions":latent_groups,"scenarios":metrics,
             "data_policy":"Only cached normal_training, normal_validation, normal_calibration, previous_distribution_test, and reference_validation arrays were opened. adaptation_stream and final_test were not opened.",
             "latency_seconds":{"total_frozen_analysis":time.perf_counter()-started},
             "limitations":{"adaptive_pipeline":"This run evaluates frozen E6 score separation. C0 replay is reported separately; latent signal was not inserted into the live adaptive alarm pipeline."}}
    (out/"metrics.json").write_text(json.dumps(summary,indent=2,default=lambda x:float(x) if isinstance(x,np.generic) else str(x)),encoding="utf-8")
    print(f"Wrote latent distance results: {out}")


if __name__ == "__main__":
    main()
