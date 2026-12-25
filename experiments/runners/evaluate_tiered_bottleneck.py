"""E7: controlled k=4 vs k=8 comparison of the balanced tiered M05 detector.

Read existing unsealed matrix/metadata caches and the verified tracked bundle.
Train both architectures with the same preprocessing, configuration and seed.
All new models and reports are isolated under new timestamped directories.
No existing source files, caches, bundles, or sealed splits are changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.runners.evaluate_model_adaptation import _train_temp_bundle
from experiments.runners.evaluate_tiered_m05 import (
    DEFAULT_BASE_STORE, DEFAULT_BASE_BUNDLE_ID, DEFAULT_MATRICES,
    DEFAULT_PREP_JSON, DEFAULT_METADATA, run_profile,
)
from src.config_loader import DEFAULT_CONFIG_PATH, load_config
from src.registry.bundle_store import BundleStore

COUNTS = {"train": 253634, "val": 83554, "cal": 84216,
          "prev": 105734, "ref": 445892}
BALANCED = {
    "confidence_quantile": 0.80,
    "min_confidence_ratio": 0.70,
    "max_anomaly_ratio": 0.02,
    "adapt_lr": 5e-5,
    "adapt_max_epochs": 3,
    "replay_mix_ratio": 1.5,
    "tiered_kwargs": {
        "q_high": 0.9995, "q_mid": 0.980, "q_low": 0.890,
        "enable_red": True, "enable_orange": True,
        "enable_ddos_channel": True, "enable_yellow": True,
        "mid_min_hits": 10, "mid_min_ratio": 0.40,
        "low_min_hits": 15, "low_min_ratio": 0.95,
    },
    "freeze_on_burst": True,
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_inputs(matrix_path, meta_path):
    # Read only: intentionally do not regenerate or overwrite shared caches.
    with np.load(matrix_path, allow_pickle=False) as z:
        data = {k: z[k] for k in (*COUNTS, "ref_labels")}
    for key, count in COUNTS.items():
        mat = data[key]
        if mat.shape != (count, 18) or not np.isfinite(mat).all():
            raise ValueError(f"Unexpected matrix {key}: {mat.shape}")
        if mat.dtype != np.float32:
            raise ValueError(f"Unexpected dtype for {key}: {mat.dtype}")
    labels = data["ref_labels"]
    if labels.shape != (COUNTS["ref"],):
        raise ValueError("Unexpected reference label shape")
    classes, counts = np.unique(labels, return_counts=True)
    distribution = dict(zip(classes.tolist(), counts.tolist()))
    if distribution != {"BENIGN": 432057, "FTP-PATATOR": 7938, "SSH-PATATOR": 5897}:
        raise ValueError(f"Unexpected label distribution: {distribution}")

    keys = ("avail_us", "src_ip", "dst_ip", "dst_port", "proto", "label")
    with np.load(meta_path, allow_pickle=False) as z:
        meta = {sp: {k: z[f"{sp}_{k}"] for k in keys} for sp in ("prev", "ref")}
    for sp, fields in meta.items():
        if any(v.shape != (COUNTS[sp],) for v in fields.values()):
            raise ValueError(f"Metadata shape mismatch: {sp}")
        times = fields["avail_us"]
        if np.any(times[1:] < times[:-1]):
            raise ValueError(f"Nonchronological metadata: {sp}")
    if not np.array_equal(meta["ref"]["label"], labels):
        raise ValueError("Reference labels and metadata are misaligned")
    if not np.all(meta["prev"]["label"] == "BENIGN"):
        raise ValueError("Previous-distribution split is not benign-only")
    return data, meta


def summary(result):
    prev, ref = result["previous_distribution_test"], result["reference_validation"]
    cm = ref["confusion_matrix"]
    attack = ref["attack_type_results"]
    return {
        "recall_pct": 100 * ref["recall"],
        "precision_pct": 100 * ref["precision"],
        "accuracy_pct": 100 * ref["accuracy"],
        "f1": ref["f1_score"],
        "roc_auc": ref["roc_auc"],
        "pr_auc": ref["pr_auc"],
        "average_precision": ref["average_precision"],
        "previous_fpr_pct": 100 * prev["false_positive_rate"],
        "reference_fpr_pct": 100 * ref["false_positive_rate"],
        "previous_fp": prev["confusion_matrix"]["fp"],
        "reference_fp": cm["fp"], "tp": cm["tp"], "fn": cm["fn"],
        "ftp_recall_pct": 100 * attack["FTP-PATATOR"]["detection_rate"],
        "ssh_recall_pct": 100 * attack["SSH-PATATOR"]["detection_rate"],
        "activations": ref["activations"],
        "rejections": ref["rejections"],
        "burst_freezes": ref["burst_freezes"],
        "stream_ms_per_record": ref["stream_ms_per_record"],
    }


def plot_comparison(rows, path):
    names = list(rows)
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, fields, title, ylabel in (
        (axes[0], [("recall_pct", "Recall"), ("precision_pct", "Precision"),
                   ("ftp_recall_pct", "FTP recall"), ("ssh_recall_pct", "SSH recall")],
         "Detection quality", "%"),
        (axes[1], [("previous_fpr_pct", "Monday FPR"), ("reference_fpr_pct", "Tuesday FPR")],
         "False positive rate", "%"),
        (axes[2], [("f1", "F1"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")],
         "Separation and classification", "Score"),
    ):
        width = 0.8 / len(fields)
        for i, (key, label) in enumerate(fields):
            bars = ax.bar(x + (i - (len(fields)-1)/2)*width,
                          [rows[n][key] for n in names], width, label=label)
            ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
        ax.set_xticks(x, names)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylim(0, 115)
    axes[1].axhline(0.1, linestyle="--", color="red", label="PR-05 target")
    axes[1].legend(fontsize=8)
    axes[1].set_ylim(0, max(0.15, max(max(r["previous_fpr_pct"], r["reference_fpr_pct"]) for r in rows.values()) * 1.35))
    axes[2].set_ylim(0, 1.15)
    fig.suptitle("E7 — Balanced tiered M05: k=4 vs k=8 (development splits)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_report(rows, path, reuse_k8):
    labels = list(rows)
    lines = [
        "# E7 — Balanced tiered M05 bottleneck comparison", "",
        "Only unsealed development splits were evaluated. Adaptation stream and final test remain sealed.",
        "All tiered alarm and anti-poisoning parameters are identical. Each model uses its own normal calibration scores.",
        ("k=8 uses the verified tracked bundle; k=4 is newly trained. This is a comparison against the existing model, not a paired retraining."
         if reuse_k8 else "Both architectures were trained afresh using the same preprocessing, training matrices, configuration and seed."),
        "A single seed is not evidence of robustness across random initializations.", "",
        "| Metric | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(labels),
    ]
    for key in next(iter(rows.values())):
        lines.append("| " + key + " | " + " | ".join(
            f"{rows[n][key]:.6f}" if isinstance(rows[n][key], float)
            else str(rows[n][key]) for n in labels) + " |")
    lines += ["", "PR-05 development target (Monday): FPR <= 0.10%.",
              "A lower FPR does not imply a better detector if recall or detection delay degrades.",
              "The stream processing time excludes feature preparation and is not a live-network latency measurement.",
              "No architecture is selected automatically; compare the trade-offs and repeat with additional seeds before making a final claim."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, default=DEFAULT_MATRICES)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--prep-json", type=Path, default=DEFAULT_PREP_JSON)
    parser.add_argument("--base-store", type=Path, default=DEFAULT_BASE_STORE)
    parser.add_argument("--base-bundle-id", default=DEFAULT_BASE_BUNDLE_ID)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--reuse-k8", action="store_true",
                        help="Reuse tracked k=8 instead of training both widths afresh.")
    args = parser.parse_args()
    started = perf_counter()
    for path in (args.matrices, args.metadata):
        if not path.is_file():
            raise FileNotFoundError(f"{path}; run evaluate_tiered_m05 first")

    cfg = dict(load_config(args.config))
    cfg["threshold_quantile"] = 0.999
    tracked = BundleStore(args.base_store).load_bundle(args.base_bundle_id, device=str(cfg["device"]))
    if tracked.model.input_dim != 18 or tracked.model.latent_dim != 8:
        raise ValueError("Tracked baseline is not E6 k=8")
    if tracked.transformer.feature_profile != "connection_history_v1" or tracked.transformer.numeric_transform != "log1p":
        raise ValueError("Unexpected tracked preprocessing profile")
    prep = tracked.transformer.to_dict()
    if args.prep_json.is_file():
        cached_prep = json.loads(args.prep_json.read_text(encoding="utf-8"))
        if cached_prep != prep:
            raise ValueError("Cached preprocessing differs from tracked model preprocessing")
    else:
        raise FileNotFoundError(f"{args.prep_json}; cannot verify cached preprocessing")

    data, meta = load_inputs(args.matrices, args.metadata)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    model_root = Path("artifacts/experiments/e7_tiered_bottleneck") / stamp
    output = Path("experiments/reports/e7_tiered_bottleneck") / stamp
    model_root.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    profiles, rows, bundles = {}, {}, {}

    for k in (8, 4):
        name = f"k{k}"
        if k == 8 and args.reuse_k8:
            store, bid, loaded = args.base_store, args.base_bundle_id, tracked
            training_seconds = None
        else:
            store, bid = model_root / name, f"bundle-e7-e6-k{k}"
            print(f"Training 18 -> 64-32 -> {k}, seed={cfg['seed']}...", flush=True)
            ts = perf_counter()
            _, loaded = _train_temp_bundle(
                store, prep_artifact=prep, train_mat=data["train"], val_mat=data["val"],
                cal_mat=data["cal"], config=dict(cfg), hidden_dims=(64, 32),
                latent_dim=k, bundle_id=bid,
            )
            training_seconds = perf_counter() - ts
        if loaded.model.input_dim != 18 or loaded.model.latent_dim != k:
            raise ValueError(f"Unexpected architecture for {name}")
        bundles[name] = {
            "store": str(store), "bundle_id": bid, "model_id": loaded.bundle.model_id,
            "preprocessing_id": loaded.bundle.preprocessing_id,
            "initial_threshold": float(loaded.decider.threshold),
            "training_seconds": training_seconds,
        }
        print(f"Evaluating balanced M05 {name}...", flush=True)
        profiles[name] = run_profile(
            name, base_store_root=store, base_bundle_id=bid, base_config=dict(cfg),
            cal_mat=data["cal"], prev_mat=data["prev"], prev_labels=meta["prev"]["label"].tolist(),
            ref_mat=data["ref"], ref_labels=data["ref_labels"].tolist(),
            meta=meta, **BALANCED,
        )
        rows[name] = summary(profiles[name])
        print(json.dumps(rows[name], indent=2), flush=True)
        # Save each completed profile immediately in our new directory.
        (output / f"{name}_metrics.json").write_text(
            json.dumps(profiles[name], indent=2, allow_nan=False), encoding="utf-8")

    metrics = {
        "experiment_id": "e7_tiered_bottleneck",
        "created_at": stamp, "training_config": cfg, "balanced_profile": BALANCED,
        "architecture": {"input_dim": 18, "hidden_dims": [64, 32], "latent_dims": [8, 4]},
        "reuse_tracked_k8": args.reuse_k8,
        "input_sha256": {str(p): sha256(p) for p in (args.matrices, args.metadata, args.prep_json, args.config)},
        "bundles": bundles, "summary": rows, "profiles": profiles,
        "sealed_splits": ["adaptation_stream", "final_test"],
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    plot_comparison(rows, output / "comparison.png")
    write_report(rows, output / "report.md", args.reuse_k8)
    print(f"Completed in {perf_counter()-started:.1f}s -> {output}", flush=True)
    print(f"Isolated models -> {model_root}", flush=True)


if __name__ == "__main__":
    main()
