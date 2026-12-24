"""Run controlled autoencoder bottleneck width ablations on verified pre-adaptation splits."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from src.config_loader import DEFAULT_CONFIG_PATH, load_config
from src.detection.scorer import AnomalyScorer
from src.detection.trainer import train_autoencoder
from src.evaluation.static_evaluator import evaluate_static_predictions
from src.ingestion.temporal_loader import load_temporal_splits
from src.preprocessing.derived_features import SUPPORTED_FEATURE_PROFILES
from src.preprocessing.transformer import FeatureTransformer, fit_preprocessing_records
from src.threshold.calibrator import calibrate_initial_threshold

# SDD 9.1: strictly exclude adaptation_stream and final_test.
ALLOWED_SPLITS = (
    "normal_training",
    "normal_validation",
    "normal_calibration",
    "previous_distribution_test",
    "reference_validation",
)

DEFAULT_ARCHITECTURES: tuple[tuple[str, tuple[int, ...], int], ...] = (
    ("64-32 -> k=8", (64, 32), 8),
    ("64-32 -> k=4", (64, 32), 4),
    ("64-32 -> k=3", (64, 32), 3),
    ("64-32 -> k=2", (64, 32), 2),
    ("32-16 -> k=4", (32, 16), 4),
    ("32-16 -> k=3", (32, 16), 3),
    ("32-16 -> k=2", (32, 16), 2),
)


def _transform_in_chunks(transformer: FeatureTransformer, records: list, chunk_size: int = 50_000) -> np.ndarray:
    parts = []
    for start in range(0, len(records), chunk_size):
        batch = records[start : start + chunk_size]
        mat, valid, errors = transformer.transform_batch_matrix(batch)
        if errors or len(valid) != len(batch):
            raise ValueError(f"Unexpected preprocessing errors: {errors[:3]}")
        parts.append(mat)
    return np.vstack(parts).astype(np.float32, copy=False)


def _load_or_build_matrices(
    dataset: Path,
    splits_dir: Path,
    *,
    feature_profile: str,
    numeric_transform: str,
    cache_path: Path | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if cache_path is not None and cache_path.is_file():
        data = np.load(cache_path, allow_pickle=False)
        return (
            data["train"],
            data["val"],
            data["cal"],
            data["prev"],
            data["ref"],
            data["ref_labels"].tolist(),
        )

    splits = load_temporal_splits(
        dataset,
        splits_dir,
        ALLOWED_SPLITS,
        feature_profile=feature_profile,
        enrich_temporal=(feature_profile == "temporal_v1"),
    )
    prep_artifact, rejected = fit_preprocessing_records(
        splits["normal_training"]["records"],
        numeric_transform=numeric_transform,
        feature_profile=feature_profile,
    )
    if rejected:
        raise ValueError(f"Training preprocessing rejected records: {rejected}")
    transformer = FeatureTransformer(prep_artifact)

    train_mat = _transform_in_chunks(transformer, splits["normal_training"]["records"])
    val_mat = _transform_in_chunks(transformer, splits["normal_validation"]["records"])
    cal_mat = _transform_in_chunks(transformer, splits["normal_calibration"]["records"])
    prev_mat = _transform_in_chunks(transformer, splits["previous_distribution_test"]["records"])
    ref_mat = _transform_in_chunks(transformer, splits["reference_validation"]["records"])
    ref_labels = splits["reference_validation"]["labels"]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            train=train_mat,
            val=val_mat,
            cal=cal_mat,
            prev=prev_mat,
            ref=ref_mat,
            ref_labels=np.asarray(ref_labels, dtype="<U32"),
        )
    return train_mat, val_mat, cal_mat, prev_mat, ref_mat, ref_labels


def _eval_at_threshold(
    s_prev: np.ndarray, s_ref: np.ndarray, ref_labels_arr: np.ndarray, threshold: float
) -> dict[str, Any]:
    y = ref_labels_arr != "BENIGN"
    is_ftp = ref_labels_arr == "FTP-PATATOR"
    is_ssh = ref_labels_arr == "SSH-PATATOR"
    is_norm = ~y

    pred = s_ref > threshold
    tp = int((pred & y).sum())
    fp = int((pred & is_norm).sum())
    fn = int((~pred & y).sum())
    tn = int((~pred & is_norm).sum())
    rec = tp / (tp + fn)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "threshold": float(threshold),
        "pzt_fpr": float((s_prev > threshold).mean()),
        "sal_fpr": fp / (fp + tn),
        "sal_fp": fp,
        "sal_tp": tp,
        "sal_fn": fn,
        "recall": rec,
        "ftp_recall": float((s_ref[is_ftp] > threshold).mean()) if is_ftp.any() else 0.0,
        "ssh_recall": float((s_ref[is_ssh] > threshold).mean()) if is_ssh.any() else 0.0,
        "precision": prec,
        "f1": f1,
    }


def _plot_comparison(results: list[dict[str, Any]], out_path: Path, title: str) -> None:
    names = [r["name"] for r in results]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4), dpi=160)

    w = 0.36
    axes[0].bar(x - w / 2, [r["roc_auc"] for r in results], w, label="ROC-AUC", color="#2b6cb0")
    axes[0].bar(x + w / 2, [r["pr_auc"] for r in results], w, label="PR-AUC", color="#dd6b20")
    axes[0].axhline(0.96, color="#2b6cb0", linestyle="--", linewidth=1, alpha=0.6, label="PR-03 Target (0.96)")
    axes[0].set_title("Separation Quality (reference_validation)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 1.12)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower right")

    w3 = 0.26
    axes[1].bar(x - w3, [r["at_cal_q999"]["recall"] * 100 for r in results], w3, label="cal Q99.9", color="#2f855a")
    axes[1].bar(x, [r["at_cal_q995"]["recall"] * 100 for r in results], w3, label="cal Q99.5", color="#319795")
    axes[1].bar(x + w3, [r["at_cal_q990"]["recall"] * 100 for r in results], w3, label="cal Q99.0", color="#805ad5")
    axes[1].set_title("Recall (%) by Calibration Quantile")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Recall (%)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8, loc="upper left")

    max_fpr = max(
        max(r["at_cal_q999"]["pzt_fpr"], r["at_cal_q999"]["sal_fpr"], r["at_cal_q995"]["sal_fpr"]) * 100
        for r in results
    )
    axes[2].bar(x - w3, [r["at_cal_q999"]["pzt_fpr"] * 100 for r in results], w3, label="Pzt FPR (Q99.9)", color="#4299e1")
    axes[2].bar(x, [r["at_cal_q999"]["sal_fpr"] * 100 for r in results], w3, label="Salı FPR (Q99.9)", color="#e53e3e")
    axes[2].bar(x + w3, [r["at_cal_q995"]["sal_fpr"] * 100 for r in results], w3, label="Salı FPR (Q99.5)", color="#ed8936")
    axes[2].axhline(0.10, color="#4299e1", linestyle="--", linewidth=1, alpha=0.6, label="PR-05 Target (0.10%)")
    axes[2].set_title("False Positive Rate (%)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    axes[2].set_ylim(0, max_fpr * 1.32)
    axes[2].set_ylabel("FPR (%)")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=8, loc="upper left")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/raw/cicids2017/GeneratedLabelledFlows.zip"))
    parser.add_argument("--splits", type=Path, default=Path("data/manifests/cicids2017"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--feature-profile", choices=SUPPORTED_FEATURE_PROFILES, default="connection_history_v1")
    parser.add_argument("--numeric-transform", choices=("identity", "log1p"), default="log1p")
    parser.add_argument("--cache", type=Path, default=Path("artifacts/experiments/bottleneck_matrices.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/static_evaluation/bottleneck_ablation"))
    args = parser.parse_args()

    config = load_config(args.config)
    train_mat, val_mat, cal_mat, prev_mat, ref_mat, ref_labels = _load_or_build_matrices(
        args.dataset,
        args.splits,
        feature_profile=args.feature_profile,
        numeric_transform=args.numeric_transform,
        cache_path=args.cache,
    )
    ref_labels_arr = np.asarray(ref_labels)
    y = (ref_labels_arr != "BENIGN").astype(int)

    results: list[dict[str, Any]] = []
    for name, hidden_dims, latent_dim in DEFAULT_ARCHITECTURES:
        t0 = perf_counter()
        trained = train_autoencoder(train_mat, val_mat, config, hidden_dims=hidden_dims, latent_dim=latent_dim)
        train_seconds = perf_counter() - t0
        scorer = AnomalyScorer(trained.model, device=str(config["device"]))
        s_cal = scorer.score_batch(cal_mat, batch_size=1024)
        s_prev = scorer.score_batch(prev_mat, batch_size=1024)
        s_ref = scorer.score_batch(ref_mat, batch_size=1024)

        cal_info = calibrate_initial_threshold(s_cal, model_id=name, quantile=float(config["threshold_quantile"]))
        tau0 = float(cal_info["threshold"])
        ref_metrics = evaluate_static_predictions(ref_labels, s_ref.tolist(), tau0)

        prec_arr, rec_arr, thr_arr = precision_recall_curve(y, s_ref)
        with np.errstate(divide="ignore", invalid="ignore"):
            f1_arr = np.where((prec_arr + rec_arr) > 0, 2 * prec_arr * rec_arr / (prec_arr + rec_arr), 0.0)
        best_thr = float(thr_arr[int(np.argmax(f1_arr[:-1]))])

        results.append(
            {
                "name": name,
                "architecture": trained.architecture,
                "param_count": int(sum(p.numel() for p in trained.model.parameters())),
                "training": {
                    "best_epoch": trained.best_epoch,
                    "epochs_ran": trained.epochs_ran,
                    "best_val_loss": float(trained.best_val_loss),
                    "final_train_loss": float(trained.final_train_loss),
                    "train_seconds": round(train_seconds, 2),
                },
                "roc_auc": float(ref_metrics["roc_auc"]),
                "pr_auc": float(ref_metrics["pr_auc"]),
                "cal_q999": tau0,
                "cal_q995": float(np.quantile(s_cal, 0.995)),
                "cal_q990": float(np.quantile(s_cal, 0.990)),
                "at_cal_q999": _eval_at_threshold(s_prev, s_ref, ref_labels_arr, tau0),
                "at_cal_q995": _eval_at_threshold(s_prev, s_ref, ref_labels_arr, float(np.quantile(s_cal, 0.995))),
                "at_cal_q990": _eval_at_threshold(s_prev, s_ref, ref_labels_arr, float(np.quantile(s_cal, 0.990))),
                "at_best_f1": _eval_at_threshold(s_prev, s_ref, ref_labels_arr, best_thr),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "bottleneck_ablation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _plot_comparison(
        results,
        args.output_dir / "bottleneck_comparison.png",
        f"{args.feature_profile} ({args.numeric_transform}) Bottleneck Width Ablation",
    )


if __name__ == "__main__":
    main()
