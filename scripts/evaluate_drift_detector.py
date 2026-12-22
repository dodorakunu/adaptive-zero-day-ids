
"""Evaluate ADWIN concept drift detection using the trained E1 bundle."""

import argparse
import json

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.config_loader import DEFAULT_CONFIG_PATH, load_config
from src.registry.bundle_store import BundleStore
from src.ingestion.temporal_loader import load_temporal_splits

from src.evaluation.drift_evaluator import evaluate_drift_scores
from src.evaluation.drift_visualizer import (
    generate_drift_visualizations,
)


EVALUATION_SPLITS = (
    "previous_distribution_test",
    "reference_validation",
)

DEFAULT_BUNDLE_ID = "bundle-e8cccb82e5a1"
CHUNK_SIZE = 20_000
INFERENCE_BATCH_SIZE = 1024


def calculate_scores(records, loaded):

    """Calculate anomaly scores while preserving chronological order."""

    scores = []

    preprocessing_seconds = 0.0
    inference_seconds = 0.0

    for start in range(0, len(records), CHUNK_SIZE):

        batch = records[start:start + CHUNK_SIZE]

        started = perf_counter()

        matrix, valid_records, errors = (
            loaded.transformer.transform_batch_matrix(batch)
        )

        preprocessing_seconds += (
            perf_counter() - started
        )

        if errors or len(valid_records) != len(batch):
            raise ValueError(
                f"Preprocessing rejected records: {errors[:3]}"
            )

        if [r.record_id for r in valid_records] != [
            r.record_id for r in batch
        ]:
            raise ValueError("Record alignment mismatch")

        started = perf_counter()

        batch_scores = loaded.scorer.score_batch(
            matrix,
            batch_size=INFERENCE_BATCH_SIZE,
        )

        inference_seconds += (
            perf_counter() - started
        )

        if len(batch_scores) != len(batch):
            raise ValueError("Score alignment mismatch")

        scores.extend(batch_scores.tolist())

    count = len(records)

    return (
        np.asarray(scores, dtype=np.float64),
        {
            "preprocessing_ms_per_record": (
                preprocessing_seconds * 1000 / count
            ),
            "inference_ms_per_record": (
                inference_seconds * 1000 / count
            ),
        },
    )


def evaluate_split(
    dataset,
    splits_dir,
    split_name,
    loaded,
    config,
    output_dir,
):

    """Evaluate one chronological traffic split."""

    print(f"\nEvaluating: {split_name}")

    started = perf_counter()

    split = load_temporal_splits(
        dataset,
        splits_dir,
        [split_name],
        enrich_temporal=False,
    )[split_name]

    loading_seconds = (
        perf_counter() - started
    )

    records = split["records"]
    labels = split["labels"]
    available_times = split["available_at_us"]

    if not records:
        raise ValueError("Empty evaluation split")

    if not (
        len(records)
        == len(labels)
        == len(available_times)
    ):
        raise ValueError("Chronological data alignment mismatch")

    if any(
        a > b
        for a, b in zip(
            available_times,
            available_times[1:],
        )
    ):
        raise ValueError("Records are not chronological")

    scores, timing = calculate_scores(
        records,
        loaded,
    )

    evaluation = evaluate_drift_scores(
        scores,
        bundle_id=loaded.bundle.bundle_id,
        upper_bound=loaded.decider.adwin_scale_upper_bound,
        delta=float(config["drift_delta"]),
        min_records=int(config["drift_min_records"]),
    )

    metrics = evaluation["metrics"]

    metrics.update(timing)

    metrics["split"] = split_name

    metrics["threshold"] = loaded.decider.threshold

    metrics["loading_ms_per_record"] = (
        loading_seconds * 1000 / len(records)
    )

    metrics["normal_records"] = sum(
        label == "BENIGN"
        for label in labels
    )

    metrics["attack_records"] = (
        len(records) - metrics["normal_records"]
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save all drift events with record context.
    event_rows = []

    for event in evaluation["events"]:

        row = asdict(event)

        row["detected_at"] = (
            event.detected_at.isoformat()
        )

        row["record_id"] = (
            records[event.seq_end].record_id
        )

        row["capture_available_at_us"] = (
            available_times[event.seq_end]
        )

        row["ground_truth_label"] = (
            labels[event.seq_end]
        )

        event_rows.append(row)

    (output_dir / "drift_events.json").write_text(
        json.dumps(
            event_rows,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    # Save a flat event table.
    csv_events = []

    for row in event_rows:

        flat = {
            key: value
            for key, value in row.items()
            if key not in (
                "statistics",
                "detector_params",
            )
        }

        flat.update(row["statistics"])
        flat.update(row["detector_params"])

        csv_events.append(flat)

    if csv_events:

        events_frame = pd.DataFrame(csv_events)

    else:

        events_frame = pd.DataFrame(
            columns=[
                "drift_id",
                "bundle_id",
                "seq_start",
                "seq_end",
                "record_id",
                "capture_available_at_us",
                "ground_truth_label",
                "detected_at",
            ]
        )

    events_frame.to_csv(
        output_dir / "drift_events.csv",
        index=False,
    )

    # Save aligned anomaly scores and drift indicators.
    drift_flags = np.zeros(
        len(records),
        dtype=bool,
    )

    for event in evaluation["events"]:
        drift_flags[event.seq_end] = True

    scores_frame = pd.DataFrame({
        "seq": np.arange(len(records)),
        "record_id": [
            record.record_id
            for record in records
        ],
        "available_at_us": available_times,
        "label": labels,
        "anomaly_score": scores,
        "normalized_score": evaluation["normalized_scores"],
        "drift_detected": drift_flags,
    })

    scores_frame.to_csv(
        output_dir / "drift_scores.csv.gz",
        index=False,
        compression="gzip",
    )

    # Generate the visual reports.
    generate_drift_visualizations(
        scores,
        evaluation,
        output_dir / "figures",
        threshold=loaded.decider.threshold,
        labels=labels,
        block_size=500,
    )

    (output_dir / "metrics.json").write_text(
        json.dumps(
            metrics,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=4))

    print(
        f"Results saved to: {output_dir}"
    )

    return metrics


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(
            "data/raw/cicids2017/GeneratedLabelledFlows.zip"
        ),
    )

    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("data/manifests/cicids2017"),
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
    )

    parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path("artifacts"),
    )

    parser.add_argument(
        "--bundle-id",
        default=DEFAULT_BUNDLE_ID,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/drift_evaluation"),
    )

    args = parser.parse_args()

    config = load_config(args.config)

    store = BundleStore(args.artifacts)

    loaded = store.load_bundle(args.bundle_id)

    # This experiment requires the selected E1 configuration.
    if (
        loaded.transformer.numeric_transform != "log1p"
        or loaded.model.input_dim != 12
        or loaded.transformer.feature_profile == "temporal_v1"
    ):
        raise ValueError(
            "Expected the E1 log1p non-temporal bundle"
        )

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output_dir = (
        args.output
        / loaded.bundle.bundle_id
        / run_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Bundle: {loaded.bundle.bundle_id}")
    print(f"Model: {loaded.bundle.model_id}")
    print(f"Threshold: {loaded.decider.threshold}")

    print(
        "ADWIN scale:",
        loaded.decider.adwin_scale_upper_bound,
    )

    summary = {
        "bundle_id": loaded.bundle.bundle_id,
        "model_id": loaded.bundle.model_id,
        "preprocessing_id": loaded.bundle.preprocessing_id,
        "threshold_id": loaded.bundle.threshold_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "numeric_transform": loaded.transformer.numeric_transform,
        "feature_profile": loaded.transformer.feature_profile,
        "results": {},
    }

    for split_name in EVALUATION_SPLITS:

        metrics = evaluate_split(
            args.dataset,
            args.splits,
            split_name,
            loaded,
            config,
            output_dir / split_name,
        )

        summary["results"][split_name] = metrics

    (output_dir / "summary.json").write_text(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nDrift evaluation completed.")
    print(f"Summary: {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
