"""Analyze threshold sensitivity without modifying the model."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-id", required=True)
    args = parser.parse_args()

    root = Path("results/static_evaluation") / args.bundle_id

    runs = sorted(
        path for path in root.iterdir()
        if (path / "reference_validation_scores.csv.gz").is_file()
    )

    if not runs:
        raise FileNotFoundError("No evaluation scores found")

    run_dir = runs[-1]

    report = json.loads(
        (run_dir / "metrics.json").read_text(encoding="utf-8")
    )

    df = pd.read_csv(
        run_dir / "reference_validation_scores.csv.gz"
    )

    current_threshold = report["results"][
        "reference_validation"
    ]["threshold"]

    normal = np.sort(
        df.loc[df["label"] == "BENIGN", "anomaly_score"].to_numpy()
    )

    attacks = np.sort(
        df.loc[df["label"] != "BENIGN", "anomaly_score"].to_numpy()
    )

    thresholds = np.unique(
        np.append(
            np.logspace(-7, 0, 500),
            current_threshold,
        )
    )

    # Diagnostic boundary for FPR <= 0.1%.
    max_fp = int(np.floor(len(normal) * 0.001))
    diagnostic_threshold = normal[len(normal) - max_fp - 1]

    thresholds = np.unique(
        np.append(thresholds, diagnostic_threshold)
    )

    fp = len(normal) - np.searchsorted(
        normal, thresholds, side="right"
    )

    tp = len(attacks) - np.searchsorted(
        attacks, thresholds, side="right"
    )

    tn = len(normal) - fp
    fn = len(attacks) - tp

    precision = np.divide(
        tp, tp + fp,
        out=np.zeros_like(thresholds),
        where=(tp + fp) != 0,
    )

    recall = tp / len(attacks)

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(thresholds),
        where=(precision + recall) != 0,
    )

    results = pd.DataFrame({
        "threshold": thresholds,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "fpr": fp / len(normal),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    })

    output_dir = run_dir / "threshold_analysis"
    output_dir.mkdir(exist_ok=True)

    results.to_csv(
        output_dir / "threshold_sensitivity.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    for column, name in [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-score"),
        ("fpr", "False Positive Rate"),
    ]:
        ax.semilogx(
            thresholds,
            results[column] * 100,
            label=name,
        )

    ax.axvline(
        current_threshold,
        color="red",
        linestyle="--",
        label="Current threshold",
    )

    ax.set_xlabel("Anomaly Threshold")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Threshold Sensitivity Analysis")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "threshold_sensitivity.png",
        dpi=300,
    )

    plt.close(fig)

    best_f1 = results.loc[results["f1_score"].idxmax()]

    constrained = results.loc[
        results["threshold"] == diagnostic_threshold
    ].iloc[0]

    current = results.loc[
        results["threshold"] == current_threshold
    ].iloc[0]

    summary = pd.DataFrame(
        [current, best_f1, constrained],
        index=[
            "Current threshold",
            "Best F1 (tested grid)",
            "FPR <= 0.1%",
        ],
    )

    summary.to_csv(output_dir / "threshold_comparison.csv")

    print("\nTHRESHOLD COMPARISON\n")

    print(summary[
        ["threshold", "precision", "recall",
         "f1_score", "fpr", "tp", "fp"]
    ].to_string())

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()