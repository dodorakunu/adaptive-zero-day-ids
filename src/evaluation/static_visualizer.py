"""Visual reports for static IDS performance evaluation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
)


def save_figure(fig, output_dir, filename):
    fig.tight_layout()
    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_confusion_matrix(metrics, output_dir):
    cm = metrics["confusion_matrix"]

    matrix = [
        [cm["tn"], cm["fp"]],
        [cm["fn"], cm["tp"]],
    ]

    fig, ax = plt.subplots(figsize=(7, 6))

    ConfusionMatrixDisplay(
        confusion_matrix=np.array(matrix),
        display_labels=["Normal", "Attack"],
    ).plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    ax.set_title("Confusion Matrix")
    save_figure(fig, output_dir, "confusion_matrix.png")


def plot_metrics(metrics, output_dir):
    metric_names = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-score",
        "roc_auc": "ROC-AUC",
        "pr_auc": "PR-AUC",
        "false_positive_rate": "FPR",
        "false_negative_rate": "FNR",
    }

    names = []
    values = []

    for key, name in metric_names.items():
        value = metrics[key]

        if value is not None:
            names.append(name)
            values.append(value * 100)

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(names, values, color="#397DB8")

    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Static IDS Performance Metrics")
    ax.grid(axis="y", alpha=0.25)

    save_figure(fig, output_dir, "performance_metrics.png")


def plot_score_distribution(labels, scores, threshold, output_dir):
    log_scores = np.log10(scores + 1e-12)
    bins = np.histogram_bin_edges(log_scores, bins=80)

    fig, ax = plt.subplots(figsize=(10, 6))

    groups = [
        ("Normal", labels == "BENIGN", "#397DB8"),
        ("Attack", labels != "BENIGN", "#E67E22"),
    ]

    for name, mask, color in groups:
        if mask.any():
            values = log_scores[mask]

            ax.hist(
                values,
                bins=bins,
                weights=np.ones(len(values)) / len(values) * 100,
                alpha=0.5,
                color=color,
                label=name,
            )

    ax.axvline(
        np.log10(threshold + 1e-12),
        color="red",
        linestyle="--",
        label=f"Threshold = {threshold:.6f}",
    )

    ax.set_xlabel("Log10 Anomaly Score")
    ax.set_ylabel("Percentage within class (%)")
    ax.set_title("Anomaly Score Distribution")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, output_dir, "score_distribution.png")


def plot_curves(labels, scores, metrics, output_dir):
    y_true = (labels != "BENIGN").astype(int)

    if len(np.unique(y_true)) < 2:
        return

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, scores)

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        fpr,
        tpr,
        color="#397DB8",
        label=f"ROC-AUC = {metrics['roc_auc']:.4f}",
    )

    ax.plot([0, 1], [0, 1], "--", color="gray")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, output_dir, "roc_curve.png")

    # Precision-Recall curve
    precision, recall, _ = precision_recall_curve(
        y_true, scores
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        recall,
        precision,
        color="#E67E22",
        label=f"PR-AUC = {metrics['pr_auc']:.4f}",
    )

    ax.axhline(
        y_true.mean(),
        linestyle="--",
        color="gray",
        label="Attack prevalence",
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, output_dir, "pr_curve.png")


def plot_attack_detection(metrics, output_dir):
    attacks = metrics["attack_type_results"]

    if not attacks:
        return

    names = list(attacks.keys())
    detected = [attacks[name]["detected"] for name in names]
    missed = [attacks[name]["missed"] for name in names]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(names, detected, color="#27AE60", label="Detected")

    ax.bar(
        names,
        missed,
        bottom=detected,
        color="#E74C3C",
        label="Missed",
    )

    ax.set_ylabel("Number of Records")
    ax.set_title("Detection by Attack Type")
    ax.legend()

    save_figure(fig, output_dir, "attack_detection.png")


def plot_latency(metrics, output_dir):
    names = ["Preprocessing", "Inference"]

    values = [
        metrics["preprocessing_ms_per_record"],
        metrics["inference_ms_per_record"],
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        names,
        values,
        color=["#397DB8", "#27AE60"],
    )

    ax.bar_label(bars, fmt="%.6f", padding=3)

    ax.set_ylim(0, max(values) * 1.25 + 1e-9)
    ax.set_ylabel("Milliseconds per Record")
    ax.set_title("Batch Processing Latency")
    ax.grid(axis="y", alpha=0.25)

    save_figure(fig, output_dir, "processing_latency.png")


def generate_visualizations(labels, scores, metrics, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = np.char.upper(
        np.char.strip(np.asarray(labels, dtype=str))
    )

    scores = np.asarray(scores, dtype=np.float64)

    plot_confusion_matrix(metrics, output_dir)
    plot_metrics(metrics, output_dir)

    plot_score_distribution(
        labels,
        scores,
        metrics["threshold"],
        output_dir,
    )

    plot_curves(labels, scores, metrics, output_dir)
    plot_attack_detection(metrics, output_dir)
    plot_latency(metrics, output_dir)