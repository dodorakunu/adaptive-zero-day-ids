"""Compare ADWIN parameter configurations on synthetic and real traffic."""

import argparse
import json

from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.drift_evaluator import evaluate_drift_scores


DELTA_VALUES = (
    0.0001,
    0.0005,
    0.001,
    0.002,
    0.005,
)

MIN_RECORDS_VALUES = (
    512,
    1024,
    2048,
    4096,
)

SPLITS = (
    "previous_distribution_test",
    "reference_validation",
)

BLOCK_SIZE = 500
SEEDS = (42, 43, 44)
CHANGE_POINT = 8192
TOTAL_SYNTHETIC_RECORDS = 16384


def load_split(run_dir, split):

    split_dir = run_dir / split

    frame = pd.read_csv(
        split_dir / "drift_scores.csv.gz"
    )

    metadata = json.loads(
        (split_dir / "metrics.json").read_text(
            encoding="utf-8"
        )
    )

    required_columns = {
        "seq",
        "available_at_us",
        "label",
        "anomaly_score",
    }

    if not required_columns.issubset(frame.columns):
        raise ValueError(f"Missing columns: {split}")

    if not np.array_equal(
        frame["seq"].to_numpy(),
        np.arange(len(frame)),
    ):
        raise ValueError(f"Invalid sequence: {split}")

    if not frame["available_at_us"].is_monotonic_increasing:
        raise ValueError(f"Non-chronological data: {split}")

    if len(frame) != metadata["total_records"]:
        raise ValueError(f"Record count mismatch: {split}")

    return frame, metadata


def create_synthetic_streams(seed):

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        0,
        0.005,
        TOTAL_SYNTHETIC_RECORDS,
    )

    stable = np.full(
        TOTAL_SYNTHETIC_RECORDS,
        0.02,
    )

    upward = stable.copy()
    upward[CHANGE_POINT:] = 0.04

    downward = np.full(
        TOTAL_SYNTHETIC_RECORDS,
        0.04,
    )

    downward[CHANGE_POINT:] = 0.02

    return {
        "stable": np.clip(stable + noise, 0, 1),
        "upward": np.clip(upward + noise, 0, 1),
        "downward": np.clip(downward + noise, 0, 1),
    }


def evaluate_synthetic(
    delta,
    min_records,
    upper_bound,
):

    rows = []

    for seed in SEEDS:

        streams = create_synthetic_streams(seed)

        for scenario, normalized in streams.items():

            scores = normalized * upper_bound

            result = evaluate_drift_scores(
                scores,
                bundle_id="synthetic",
                upper_bound=upper_bound,
                delta=delta,
                min_records=min_records,
            )

            positions = [
                event.seq_end
                for event in result["events"]
            ]

            if scenario == "stable":

                early_drifts = len(positions)
                detected = None
                delay = None

            else:

                early_drifts = sum(
                    seq < CHANGE_POINT
                    for seq in positions
                )

                after_change = [
                    seq
                    for seq in positions
                    if seq >= CHANGE_POINT
                ]

                detected = bool(after_change)

                delay = (
                    after_change[0] - CHANGE_POINT
                    if detected
                    else None
                )

            rows.append({
                "delta": delta,
                "min_records": min_records,
                "seed": seed,
                "scenario": scenario,
                "total_drifts": len(positions),
                "false_drifts": early_drifts,
                "change_detected": detected,
                "detection_delay_records": delay,
            })

    return rows


def evaluate_real(
    frame,
    metadata,
    split,
    delta,
    min_records,
):

    result = evaluate_drift_scores(
        frame["anomaly_score"].to_numpy(),
        bundle_id=metadata["bundle_id"],
        upper_bound=metadata[
            "normalization_upper_bound"
        ],
        delta=delta,
        min_records=min_records,
    )

    positions = np.array(
        [
            event.seq_end
            for event in result["events"]
        ],
        dtype=np.int64,
    )

    labels = (
        frame["label"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    attacks = labels.ne("BENIGN").to_numpy()

    block_ids = (
        np.arange(len(frame)) // BLOCK_SIZE
    )

    block_attack_counts = np.bincount(
        block_ids,
        weights=attacks.astype(int),
    )

    mixed_blocks = block_attack_counts > 0

    mixed_records = mixed_blocks[block_ids]

    mixed_count = int(mixed_records.sum())

    normal_count = len(frame) - mixed_count

    mixed_drifts = int(
        mixed_records[positions].sum()
    )

    normal_drifts = len(positions) - mixed_drifts

    return {
        **result["metrics"],
        "split": split,

        "normal_block_records": normal_count,
        "attack_block_records": mixed_count,

        "normal_block_drifts": normal_drifts,
        "attack_block_drifts": mixed_drifts,

        "normal_block_drift_rate": (
            normal_drifts / normal_count * 10000
            if normal_count
            else None
        ),

        "attack_block_drift_rate": (
            mixed_drifts / mixed_count * 10000
            if mixed_count
            else None
        ),
    }


def save_heatmap(
    frame,
    metric,
    title,
    output,
):

    pivot = frame.pivot(
        index="min_records",
        columns="delta",
        values=metric,
    ).sort_index().sort_index(axis=1)

    values = pivot.to_numpy(dtype=float)

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    image = ax.imshow(
        values,
        cmap="viridis",
        aspect="auto",
    )

    ax.set_xticks(
        range(len(pivot.columns)),
        [str(x) for x in pivot.columns],
    )

    ax.set_yticks(
        range(len(pivot.index)),
        [str(x) for x in pivot.index],
    )

    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            value = values[i, j]

            ax.text(
                j,
                i,
                f"{value:.3g}"
                if np.isfinite(value)
                else "N/A",
                ha="center",
                va="center",
                color="white",
            )

    ax.set_xlabel("ADWIN delta")
    ax.set_ylabel("Minimum records")
    ax.set_title(title)

    fig.colorbar(image, ax=ax)

    fig.tight_layout()

    fig.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    datasets = {
        split: load_split(
            args.run_dir,
            split,
        )
        for split in SPLITS
    }

    first_metadata = datasets[
        SPLITS[0]
    ][1]

    upper_bound = first_metadata[
        "normalization_upper_bound"
    ]

    for _, metadata in datasets.values():

        if (
            metadata["bundle_id"]
            != first_metadata["bundle_id"]
            or metadata["normalization_upper_bound"]
            != upper_bound
        ):
            raise ValueError(
                "Inconsistent bundle or normalization scale"
            )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    output = (
        args.run_dir
        / "parameter_analysis"
        / timestamp
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    figures = output / "figures"
    figures.mkdir()

    real_rows = []
    synthetic_rows = []

    combinations = list(product(
        DELTA_VALUES,
        MIN_RECORDS_VALUES,
    ))

    for index, (delta, min_records) in enumerate(
        combinations,
        start=1,
    ):

        print(
            f"[{index}/{len(combinations)}] "
            f"delta={delta}, "
            f"min_records={min_records}",
            flush=True,
        )

        synthetic_rows.extend(
            evaluate_synthetic(
                delta,
                min_records,
                upper_bound,
            )
        )

        for split, (frame, metadata) in (
            datasets.items()
        ):

            real_rows.append(
                evaluate_real(
                    frame,
                    metadata,
                    split,
                    delta,
                    min_records,
                )
            )

    real = pd.DataFrame(real_rows)

    synthetic = pd.DataFrame(
        synthetic_rows
    )

    synthetic_summary_rows = []

    for (delta, min_records), group in (
        synthetic.groupby(
            ["delta", "min_records"]
        )
    ):

        shifted = group.loc[
            group["scenario"] != "stable"
        ]

        detected_count = int(
            shifted["change_detected"]
            .eq(True)
            .sum()
        )

        synthetic_summary_rows.append({
            "delta": delta,
            "min_records": min_records,

            "synthetic_detection_rate": (
                detected_count / len(shifted)
            ),

            "synthetic_false_drifts": int(
                group["false_drifts"].sum()
            ),

            "mean_detection_delay": (
                shifted["detection_delay_records"]
                .mean()
            ),
        })

    synthetic_summary = pd.DataFrame(
        synthetic_summary_rows
    )

    comparison = synthetic_summary.copy()

    for split in SPLITS:

        selected = real.loc[
            real["split"] == split,
            [
                "delta",
                "min_records",
                "total_drift_events",
                "drifts_per_10000_records",
                "normal_block_drift_rate",
                "attack_block_drift_rate",
                "adwin_ms_per_record",
            ],
        ]

        selected = selected.rename(
            columns={
                column: f"{split}_{column}"
                for column in selected.columns
                if column not in (
                    "delta",
                    "min_records",
                )
            }
        )

        comparison = comparison.merge(
            selected,
            on=["delta", "min_records"],
        )

    real.to_csv(
        output / "real_results.csv",
        index=False,
    )

    synthetic.to_csv(
        output / "synthetic_results.csv",
        index=False,
    )

    comparison.to_csv(
        output / "parameter_comparison.csv",
        index=False,
    )

    comparison.to_json(
        output / "parameter_comparison.json",
        orient="records",
        indent=4,
    )

    for split in SPLITS:

        subset = real.loc[
            real["split"] == split
        ]

        save_heatmap(
            subset,
            "drifts_per_10000_records",
            f"Drift Rate - {split}",
            figures / f"{split}_drift_rate.png",
        )

    for metric, title in (
        (
            "synthetic_detection_rate",
            "Synthetic Drift Detection Rate",
        ),
        (
            "synthetic_false_drifts",
            "Synthetic False Drift Events",
        ),
        (
            "mean_detection_delay",
            "Mean Drift Detection Delay (Records)",
        ),
    ):

        save_heatmap(
            synthetic_summary,
            metric,
            title,
            figures / f"{metric}.png",
        )

    print("\nPARAMETER COMPARISON\n")

    print(
        comparison.to_string(index=False)
    )

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()