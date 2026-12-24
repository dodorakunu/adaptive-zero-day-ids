
"""Generate visual reports for ADWIN drift evaluation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def generate_drift_visualizations(
    scores,
    evaluation,
    output_dir,
    *,
    threshold=None,
    labels=None,
    block_size=500,
):
    """Save anomaly score and drift detection plots."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_scores = np.asarray(scores, dtype=np.float64)

    normalized_scores = np.asarray(
        evaluation["normalized_scores"],
        dtype=np.float64,
    )

    events = evaluation["events"]

    if (
        raw_scores.ndim != 1
        or len(raw_scores) == 0
        or raw_scores.shape != normalized_scores.shape
    ):
        raise ValueError("Invalid score dimensions")

    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be positive")

    positions = [
        event.seq_end
        for event in events
    ]

    total_records = len(raw_scores)

    starts = np.arange(
        0, total_records, block_size
    )

    ends = np.minimum(
        starts + block_size, total_records
    )

    counts = ends - starts
    centers = (starts + ends - 1) / 2

    raw_means = (
        np.add.reduceat(raw_scores, starts) / counts
    )

    normalized_means = (
        np.add.reduceat(normalized_scores, starts) / counts
    )

    # Plot 1: Raw anomaly score trend
    fig, ax = plt.subplots(figsize=(13, 6))

    ax.plot(
        centers,
        raw_means,
        color="steelblue",
        label="Block mean anomaly score",
    )

    if threshold is not None:
        ax.axhline(
            threshold,
            color="darkorange",
            linestyle="--",
            label=f"Threshold = {threshold:.6g}",
        )

    for index, position in enumerate(positions):
        ax.axvline(
            position,
            color="red",
            linestyle="--",
            alpha=0.6,
            label="Detected drift" if index == 0 else None,
        )

    ax.set_title("Anomaly Score Trend and Drift Events")
    ax.set_xlabel("Record sequence")
    ax.set_ylabel("Anomaly score")
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "anomaly_score_drift.png",
        dpi=200,
    )

    plt.close(fig)

    # Plot 2: Normalized ADWIN input
    fig, ax = plt.subplots(figsize=(13, 6))

    ax.plot(
        centers,
        normalized_means,
        color="purple",
        label="Block mean normalized score",
    )

    for index, position in enumerate(positions):
        ax.axvline(
            position,
            color="red",
            linestyle="--",
            alpha=0.6,
            label="Detected drift" if index == 0 else None,
        )

    ax.set_title("Normalized ADWIN Input")
    ax.set_xlabel("Record sequence")
    ax.set_ylabel("Normalized score")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "normalized_score_drift.png",
        dpi=200,
    )

    plt.close(fig)

    # Plot 3: Cumulative drift events
    fig, ax = plt.subplots(figsize=(13, 5))

    cumulative_x = [-1, *positions, total_records - 1]
    cumulative_y = [
        0,
        *range(1, len(positions) + 1),
        len(positions),
    ]

    ax.step(
        cumulative_x,
        cumulative_y,
        where="post",
        color="firebrick",
    )

    ax.set_title("Cumulative Drift Events")
    ax.set_xlabel("Record sequence")
    ax.set_ylabel("Total drift events")
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_dir / "cumulative_drift_events.png",
        dpi=200,
    )

    plt.close(fig)

    # Plot 4: Ground-truth attack density (evaluation only)
    if labels is not None:

        labels = np.asarray(labels, dtype=str)

        if labels.shape != raw_scores.shape:
            raise ValueError("Score-label alignment mismatch")

        attack_mask = (
            np.char.upper(np.char.strip(labels)) != "BENIGN"
        ).astype(float)

        attack_density = (
            np.add.reduceat(attack_mask, starts)
            / counts
            * 100
        )

        fig, ax = plt.subplots(figsize=(13, 5))

        ax.plot(
            centers,
            attack_density,
            color="darkorange",
            label="Attack record percentage",
        )

        for index, position in enumerate(positions):
            ax.axvline(
                position,
                color="red",
                linestyle="--",
                alpha=0.6,
                label="Detected drift" if index == 0 else None,
            )

        ax.set_title("Attack Density and Drift Events")
        ax.set_xlabel("Record sequence")
        ax.set_ylabel("Attack records (%)")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.25)
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            output_dir / "attack_density_drift.png",
            dpi=200,
        )

        plt.close(fig)

    print(f"Drift visualizations saved to: {output_dir}")
