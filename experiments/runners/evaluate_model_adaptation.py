"""Evaluate M05 adaptive model updates on chronological CICIDS2017 splits (SDD 9.1 compliant).

Compares three controlled modes on `previous_distribution_test` and `reference_validation`
while keeping `adaptation_stream` and `final_test` strictly sealed:
  1. static                 : fixed initial model + fixed initial threshold
  2. adaptive_recalibrated  : M04 ADWIN + M05 fine-tuning + recalibrated threshold
  3. adaptive_fixed_carryover: M04 ADWIN + M05 fine-tuning + fixed threshold carryover (SDD E3)

Also measures catastrophic forgetting by re-scoring `previous_distribution_test` with the
final post-adaptation bundle produced at the end of `reference_validation`.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, auc

from src.adaptation.model_adapter import ThresholdUpdateMode
from src.adaptation.validator import ValidationPolicy
from src.application.adaptive_model_pipeline import AdaptiveModelPipeline
from src.config_loader import DEFAULT_CONFIG_PATH, load_config
from src.detection.trainer import train_autoencoder
from src.ingestion.temporal_loader import load_temporal_splits
from src.preprocessing.derived_features import SUPPORTED_FEATURE_PROFILES
from src.preprocessing.transformer import FeatureTransformer, fit_preprocessing_records
from src.registry.bundle_store import BundleStore, LoadedBundle
from src.threshold.calibrator import calibrate_initial_threshold

# SDD 9.1: strictly exclude adaptation_stream and final_test.
ALLOWED_SPLITS = (
    "normal_training",
    "normal_validation",
    "normal_calibration",
    "previous_distribution_test",
    "reference_validation",
)
EVALUATION_SPLITS = (
    "previous_distribution_test",
    "reference_validation",
)


def compute_stream_metrics(
    labels: list[str],
    scores: np.ndarray,
    decisions: np.ndarray,
) -> dict[str, Any]:
    """Compute binary & per-attack detection metrics for chronological stream decisions."""
    labels_arr = np.asarray(labels)
    y_true = labels_arr != "BENIGN"
    y_pred = np.asarray(decisions, dtype=bool)
    scores_arr = np.asarray(scores, dtype=np.float64)

    total = int(labels_arr.size)
    attack_count = int(y_true.sum())
    normal_count = total - attack_count

    tp = int((y_pred & y_true).sum())
    fp = int((y_pred & ~y_true).sum())
    fn = int((~y_pred & y_true).sum())
    tn = int((~y_pred & ~y_true).sum())

    fpr = fp / normal_count if normal_count > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0

    roc_auc_val = None
    pr_auc_val = None
    ap_val = None
    precision = 0.0
    recall = None
    f1 = None
    fnr = None
    attack_type_results: dict[str, Any] = {}

    if attack_count > 0 and normal_count > 0:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / attack_count
        fnr = fn / attack_count
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        roc_auc_val = float(roc_auc_score(y_true.astype(int), scores_arr))
        prec_curve, rec_curve, _ = precision_recall_curve(y_true.astype(int), scores_arr)
        pr_auc_val = float(auc(rec_curve, prec_curve))
        ap_val = float(average_precision_score(y_true.astype(int), scores_arr))

        for attack_name in sorted(set(labels_arr[y_true].tolist())):
            mask = labels_arr == attack_name
            atk_total = int(mask.sum())
            atk_det = int((y_pred & mask).sum())
            attack_type_results[attack_name] = {
                "total": atk_total,
                "detected": atk_det,
                "missed": atk_total - atk_det,
                "detection_rate": atk_det / atk_total if atk_total > 0 else 0.0,
            }

    return {
        "total_records": total,
        "normal_records": normal_count,
        "attack_records": attack_count,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "roc_auc": roc_auc_val,
        "pr_auc": pr_auc_val,
        "average_precision": ap_val,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "attack_type_results": attack_type_results,
    }


def _clone_store_dir(source_root: Path, dest_root: Path) -> BundleStore:
    if dest_root.exists():
        shutil.rmtree(dest_root)
    shutil.copytree(source_root, dest_root)
    return BundleStore(dest_root)


def evaluate_adaptation_modes(
    *,
    base_store_root: Path,
    base_bundle_id: str,
    config: dict[str, Any],
    anchor_matrix: np.ndarray,
    prev_matrix: np.ndarray,
    prev_labels: list[str],
    ref_matrix: np.ndarray,
    ref_labels: list[str],
    policy: ValidationPolicy | None = None,
    batch_size: int = 128,
    adaptation_cooldown_records: int = 25_000,
) -> dict[str, Any]:
    """Run static, adaptive_recalibrated, and adaptive_fixed_carryover on isolated store copies."""
    modes: tuple[tuple[str, bool, ThresholdUpdateMode], ...] = (
        ("static", False, "recalibrated"),
        ("adaptive_recalibrated", True, "recalibrated"),
        ("adaptive_fixed_carryover", True, "fixed_carryover"),
    )

    report_modes: dict[str, Any] = {}
    timelines: dict[str, dict[str, Any]] = {}

    for mode_name, adapt_enabled, threshold_mode in modes:
        mode_cfg = dict(config)
        mode_cfg["model_adaptation"] = adapt_enabled

        split_outputs: dict[str, Any] = {}
        final_ref_loaded: LoadedBundle | None = None

        for split_name, mat, labels in (
            ("previous_distribution_test", prev_matrix, prev_labels),
            ("reference_validation", ref_matrix, ref_labels),
        ):
            with TemporaryDirectory(prefix=f"m05_{mode_name}_{split_name}_") as tmp_dir:
                iso_store = _clone_store_dir(base_store_root, Path(tmp_dir) / "artifacts")
                loaded = iso_store.load_bundle(base_bundle_id, device=str(mode_cfg["device"]))

                pipeline = AdaptiveModelPipeline(
                    loaded_bundle=loaded,
                    bundle_store=iso_store,
                    config=mode_cfg,
                    run_id=f"run-{mode_name}-{split_name}",
                    policy=policy,
                    threshold_mode=threshold_mode,
                    adaptation_cooldown_records=adaptation_cooldown_records,
                )
                pipeline.seed_replay_anchors(anchor_matrix)

                stream_out = pipeline.process_matrix(
                    mat,
                    start_seq=0,
                    batch_size=batch_size,
                    keep_detections=False,
                )
                metrics = compute_stream_metrics(labels, stream_out["scores"], stream_out["decisions"])
                metrics["inference_ms_per_record"] = (
                    stream_out["inference_seconds"] * 1000.0 / len(labels) if labels else 0.0
                )
                metrics["stream_ms_per_record"] = (
                    stream_out["total_seconds"] * 1000.0 / len(labels) if labels else 0.0
                )
                metrics["drift_count"] = len(stream_out["drift_events"])
                metrics["drift_seqs"] = [ev.seq_end for ev in stream_out["drift_events"]]
                metrics["update_events"] = [
                    {
                        "update_id": ev.update_id,
                        "drift_id": ev.drift_id,
                        "old_bundle_id": ev.old_bundle_id,
                        "candidate_id": ev.candidate_id,
                        "status": ev.status,
                        "reason": ev.validation_summary.get("reason"),
                        "candidate_check": ev.validation_summary.get("candidate_check"),
                    }
                    for ev in stream_out["update_events"]
                ]
                metrics["activations"] = pipeline.total_activations
                metrics["rejections"] = pipeline.total_rejections
                metrics["cooldown_skips"] = pipeline.total_cooldown_skips
                metrics["final_bundle_id"] = pipeline.active_loaded.bundle.bundle_id
                metrics["final_threshold"] = pipeline.active_loaded.decider.threshold
                metrics["bundle_transitions"] = [
                    {"seq": seq, "bundle_id": bid}
                    for seq, bid in stream_out["bundle_transitions"]
                ]

                if split_name == "reference_validation":
                    final_ref_loaded = pipeline.active_loaded
                    # Anti-forgetting check: evaluate final post-Tuesday bundle back on Monday afternoon
                    forgetting_scores = final_ref_loaded.scorer.score_batch(prev_matrix, batch_size=1024)
                    forgetting_preds = forgetting_scores > final_ref_loaded.decider.threshold
                    metrics["post_adaptation_previous_dist_fpr"] = float(forgetting_preds.mean())
                    metrics["post_adaptation_previous_dist_mean_score"] = float(forgetting_scores.mean())
                    timelines[mode_name] = {
                        "scores": stream_out["scores"],
                        "thresholds": stream_out["thresholds"],
                        "drift_seqs": metrics["drift_seqs"],
                        "transitions": stream_out["bundle_transitions"],
                    }

                split_outputs[split_name] = metrics

        report_modes[mode_name] = split_outputs

    return {"modes": report_modes, "timelines": timelines}


def _plot_adaptation_comparison(
    modes_report: dict[str, Any],
    timelines: dict[str, dict[str, Any]],
    ref_labels: list[str],
    out_path: Path,
    title: str,
) -> None:
    mode_names = list(modes_report.keys())
    display = {
        "static": "Static\n(No Adapt)",
        "adaptive_recalibrated": "M05 Adaptive\n(Recalibrated)",
        "adaptive_fixed_carryover": "M05 Adaptive\n(Fixed Carryover)",
    }
    x = np.arange(len(mode_names))

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=160)

    # Panel 1: Salı Recall, Precision, F1, ROC-AUC
    w = 0.2
    rec_vals = [(modes_report[m]["reference_validation"]["recall"] or 0.0) * 100 for m in mode_names]
    prec_vals = [modes_report[m]["reference_validation"]["precision"] * 100 for m in mode_names]
    f1_vals = [(modes_report[m]["reference_validation"]["f1_score"] or 0.0) * 100 for m in mode_names]
    auc_vals = [(modes_report[m]["reference_validation"]["roc_auc"] or 0.0) * 100 for m in mode_names]

    axes[0].bar(x - 1.5 * w, auc_vals, w, label="ROC-AUC (%)", color="#2b6cb0")
    axes[0].bar(x - 0.5 * w, rec_vals, w, label="Recall (%)", color="#2f855a")
    axes[0].bar(x + 0.5 * w, prec_vals, w, label="Precision (%)", color="#dd6b20")
    axes[0].bar(x + 1.5 * w, f1_vals, w, label="F1 (%)", color="#805ad5")
    axes[0].set_title("Salı (reference_validation) Performance")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([display.get(m, m) for m in mode_names], fontsize=8.5)
    axes[0].set_ylim(0, 112)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper right")
    for idx in range(len(mode_names)):
        axes[0].text(idx - 1.5 * w, auc_vals[idx] + 1.5, f"{auc_vals[idx]:.1f}", ha="center", fontsize=7)
        axes[0].text(idx - 0.5 * w, rec_vals[idx] + 1.5, f"{rec_vals[idx]:.1f}", ha="center", fontsize=7)
        axes[0].text(idx + 0.5 * w, prec_vals[idx] + 1.5, f"{prec_vals[idx]:.1f}", ha="center", fontsize=7)
        axes[0].text(idx + 1.5 * w, f1_vals[idx] + 1.5, f"{f1_vals[idx]:.1f}", ha="center", fontsize=7)

    # Panel 2: FPR & Anti-Forgetting
    w3 = 0.25
    pzt_fpr = [modes_report[m]["previous_distribution_test"]["false_positive_rate"] * 100 for m in mode_names]
    sal_fpr = [modes_report[m]["reference_validation"]["false_positive_rate"] * 100 for m in mode_names]
    post_fpr = [modes_report[m]["reference_validation"]["post_adaptation_previous_dist_fpr"] * 100 for m in mode_names]
    max_f = max(max(pzt_fpr), max(sal_fpr), max(post_fpr), 0.25)

    axes[1].bar(x - w3, pzt_fpr, w3, label="Pzt Stream FPR", color="#4299e1")
    axes[1].bar(x, sal_fpr, w3, label="Salı Stream FPR", color="#e53e3e")
    axes[1].bar(x + w3, post_fpr, w3, label="Post-Salı Pzt FPR (Forgetting)", color="#ed8936")
    axes[1].axhline(0.10, color="#4299e1", linestyle="--", linewidth=1, alpha=0.6, label="PR-05 Target (0.10%)")
    axes[1].set_title("FPR & Catastrophic-Forgetting Guard (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([display.get(m, m) for m in mode_names], fontsize=8.5)
    axes[1].set_ylim(0, max_f * 1.38)
    axes[1].set_ylabel("FPR (%)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=7.5, loc="upper left")
    for idx in range(len(mode_names)):
        axes[1].text(idx - w3, pzt_fpr[idx] + max_f * 0.025, f"{pzt_fpr[idx]:.2f}", ha="center", fontsize=7.5)
        axes[1].text(idx, sal_fpr[idx] + max_f * 0.025, f"{sal_fpr[idx]:.2f}", ha="center", fontsize=7.5)
        axes[1].text(idx + w3, post_fpr[idx] + max_f * 0.025, f"{post_fpr[idx]:.2f}", ha="center", fontsize=7.5)

    # Panel 3: Chronological Rolling Mean Score + Threshold on Salı (adaptive_recalibrated)
    tl = timelines["adaptive_recalibrated"]
    scores = tl["scores"]
    thresholds = tl["thresholds"]
    window = 2000
    step = 500
    xs = np.arange(window, len(scores), step)
    rolling_scores = np.array([scores[i - window : i].mean() for i in xs])
    rolling_thr = np.array([thresholds[i - 1] for i in xs])
    labels_arr = np.asarray(ref_labels)
    attack_mask = labels_arr != "BENIGN"
    rolling_atk = np.array([attack_mask[i - window : i].mean() for i in xs])

    axes[2].plot(xs / 1000.0, rolling_scores, label="Rolling Mean MSE (w=2k)", color="#2b6cb0", linewidth=1.2)
    axes[2].plot(xs / 1000.0, rolling_thr, label="Active Threshold", color="#e53e3e", linestyle="--", linewidth=1.3)
    axes[2].fill_between(
        xs / 1000.0,
        0,
        max(rolling_thr.max(), rolling_scores.max()) * 1.05,
        where=rolling_atk > 0.05,
        color="#feb2b2",
        alpha=0.35,
        label="Attack Burst (>5% in window)",
    )
    for seq, _ in tl["transitions"][1:]:
        axes[2].axvline(seq / 1000.0, color="#2f855a", linestyle=":", linewidth=1.3, label="Model Activated")
    # Deduplicate legend handles
    handles, leg_labels = axes[2].get_legend_handles_labels()
    unique = dict(zip(leg_labels, handles))
    axes[2].legend(unique.values(), unique.keys(), fontsize=7.5, loc="upper right")
    axes[2].set_title("Salı Chronological Stream (M05 Recalibrated)")
    axes[2].set_xlabel("Chronological Record Index (×1,000)")
    axes[2].set_ylabel("Anomaly Score / Threshold")
    axes[2].set_yscale("log")
    axes[2].grid(alpha=0.25)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _load_matrices_from_cache(cache_path: Path):
    data = np.load(cache_path, allow_pickle=False)
    prev_len = int(data["prev"].shape[0])
    return (
        data["train"],
        data["val"],
        data["cal"],
        data["prev"],
        ["BENIGN"] * prev_len,
        data["ref"],
        data["ref_labels"].tolist(),
    )


def _train_temp_bundle(
    store_root: Path,
    *,
    prep_artifact: dict[str, Any],
    train_mat: np.ndarray,
    val_mat: np.ndarray,
    cal_mat: np.ndarray,
    config: dict[str, Any],
    hidden_dims: tuple[int, ...],
    latent_dim: int,
    bundle_id: str,
) -> tuple[BundleStore, LoadedBundle]:
    store = BundleStore(store_root)
    prep_id, _, _ = store.save_preprocessing(prep_artifact)
    trained = train_autoencoder(train_mat, val_mat, config, hidden_dims=hidden_dims, latent_dim=latent_dim)
    from src.detection.scorer import AnomalyScorer

    scorer = AnomalyScorer(trained.model, device=str(config["device"]))
    cal_scores = scorer.score_batch(cal_mat, batch_size=1024)
    model_id, _, _, _ = store.save_model(
        trained.model,
        preprocessing_id=prep_id,
        hyperparameters=trained.hyperparameters,
        training_summary={
            "best_epoch": trained.best_epoch,
            "epochs_ran": trained.epochs_ran,
            "best_val_loss": float(trained.best_val_loss),
            "final_train_loss": float(trained.final_train_loss),
            "train_rows_used": int(train_mat.shape[0]),
            "val_rows_used": int(val_mat.shape[0]),
            "cal_rows_used": int(cal_mat.shape[0]),
        },
        training_split="normal_training",
    )
    thr_meta = calibrate_initial_threshold(
        cal_scores,
        model_id=model_id,
        quantile=float(config["threshold_quantile"]),
    )
    thr_id, _, _ = store.save_threshold(thr_meta)
    store.create_bundle(
        model_id=model_id,
        preprocessing_id=prep_id,
        threshold_id=thr_id,
        valid_from_seq=0,
        bundle_id=bundle_id,
    )
    loaded = store.activate_bundle(bundle_id, device=str(config["device"]))
    return store, loaded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/raw/cicids2017/GeneratedLabelledFlows.zip"))
    parser.add_argument("--splits", type=Path, default=Path("data/manifests/cicids2017"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--bundle-id", help="Existing initial bundle ID to evaluate")
    parser.add_argument("--cache", type=Path, help="Optional precomputed .npz matrix cache")
    parser.add_argument("--prep-json", type=Path, help="Preprocessing JSON matching --cache when training fresh")
    parser.add_argument("--feature-profile", choices=SUPPORTED_FEATURE_PROFILES, default="connection_history_v1")
    parser.add_argument("--numeric-transform", choices=("identity", "log1p"), default="log1p")
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[64, 32])
    parser.add_argument("--latent-dim", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--cooldown", type=int, default=25_000)
    parser.add_argument("--output-dir", type=Path, default=Path("results/adaptation_evaluation"))
    args = parser.parse_args()

    config = load_config(args.config)

    if args.cache is not None and args.cache.is_file():
        print(f"Loading cached split matrices from {args.cache}...", flush=True)
        train_mat, val_mat, cal_mat, prev_mat, prev_labels, ref_mat, ref_labels = _load_matrices_from_cache(args.cache)
    else:
        print("Loading verified splits chronologically (final_test & adaptation_stream sealed)...", flush=True)
        splits = load_temporal_splits(
            args.dataset,
            args.splits,
            ALLOWED_SPLITS,
            feature_profile=args.feature_profile,
            enrich_temporal=(args.feature_profile == "temporal_v1"),
        )
        if args.bundle_id:
            transformer = BundleStore(args.artifacts).load_bundle(args.bundle_id).transformer
        else:
            prep_artifact, rejected = fit_preprocessing_records(
                splits["normal_training"]["records"],
                numeric_transform=args.numeric_transform,
                feature_profile=args.feature_profile,
            )
            if rejected:
                raise ValueError(f"Training preprocessing rejected records: {rejected}")
            transformer = FeatureTransformer(prep_artifact)

        def _xform(recs):
            parts = []
            for start in range(0, len(recs), 50_000):
                mat, _, errs = transformer.transform_batch_matrix(recs[start : start + 50_000])
                if errs:
                    raise ValueError(f"Preprocessing error: {errs[:3]}")
                parts.append(mat)
            return np.vstack(parts).astype(np.float32, copy=False)

        train_mat = _xform(splits["normal_training"]["records"])
        val_mat = _xform(splits["normal_validation"]["records"])
        cal_mat = _xform(splits["normal_calibration"]["records"])
        prev_mat = _xform(splits["previous_distribution_test"]["records"])
        prev_labels = splits["previous_distribution_test"]["labels"]
        ref_mat = _xform(splits["reference_validation"]["records"])
        ref_labels = splits["reference_validation"]["labels"]

    with TemporaryDirectory(prefix="m05_base_bundle_") as base_tmp:
        if args.bundle_id:
            base_store_root = args.artifacts
            base_bundle_id = args.bundle_id
            arch_label = f"bundle={base_bundle_id}"
        else:
            if args.prep_json is None or not args.prep_json.is_file():
                raise ValueError("Provide --bundle-id or --prep-json when using --cache without an existing bundle")
            prep_artifact = json.loads(args.prep_json.read_text(encoding="utf-8"))
            base_store_root = Path(base_tmp) / "artifacts"
            base_bundle_id = f"bundle-m05-base-k{args.latent_dim}"
            print(
                f"Training initial base model ({args.hidden_dims} -> k={args.latent_dim}) for M05 evaluation...",
                flush=True,
            )
            _train_temp_bundle(
                base_store_root,
                prep_artifact=prep_artifact,
                train_mat=train_mat,
                val_mat=val_mat,
                cal_mat=cal_mat,
                config=config,
                hidden_dims=tuple(args.hidden_dims),
                latent_dim=args.latent_dim,
                bundle_id=base_bundle_id,
            )
            arch_label = f"{'-'.join(map(str, args.hidden_dims))} -> k={args.latent_dim}"

        print("Running chronological evaluation across Static / M05 Recalibrated / M05 Fixed Carryover...", flush=True)
        eval_out = evaluate_adaptation_modes(
            base_store_root=base_store_root,
            base_bundle_id=base_bundle_id,
            config=config,
            anchor_matrix=cal_mat,
            prev_matrix=prev_mat,
            prev_labels=prev_labels,
            ref_matrix=ref_mat,
            ref_labels=ref_labels,
            batch_size=args.batch_size,
            adaptation_cooldown_records=args.cooldown,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_bundle_id": base_bundle_id,
        "architecture_label": arch_label,
        "feature_profile": args.feature_profile,
        "numeric_transform": args.numeric_transform,
        "config": {
            "drift_delta": config["drift_delta"],
            "drift_min_records": config["drift_min_records"],
            "replay_buffer_size": config["replay_buffer_size"],
            "adapt_lr": config["adapt_lr"],
            "adapt_max_epochs": config["adapt_max_epochs"],
            "threshold_quantile": config["threshold_quantile"],
            "threshold_min_samples": config["threshold_min_samples"],
            "threshold_min_confidence_ratio": config["threshold_min_confidence_ratio"],
            "threshold_max_anomaly_ratio": config["threshold_max_anomaly_ratio"],
        },
        "sdd_9_1_policy": "Only previous_distribution_test and reference_validation evaluated; adaptation_stream and final_test remain sealed.",
        "modes": eval_out["modes"],
    }

    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    chart_path = args.output_dir / "m05_adaptation_comparison.png"
    _plot_adaptation_comparison(
        eval_out["modes"],
        eval_out["timelines"],
        ref_labels,
        chart_path,
        f"M05 Adaptive Model Evaluation ({args.feature_profile}, {arch_label})",
    )
    print(f"Saved M05 evaluation metrics to {metrics_path}", flush=True)
    print(f"Saved M05 comparison chart to {chart_path}", flush=True)
    print(json.dumps(report["modes"], indent=2), flush=True)


if __name__ == "__main__":
    main()
