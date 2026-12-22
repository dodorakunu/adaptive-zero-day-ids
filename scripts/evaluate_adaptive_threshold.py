
"""Evaluate fixed and adaptive thresholds on CICIDS2017."""

import argparse
import json

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import (
    load_config,
    DEFAULT_CONFIG_PATH,
)

from src.registry.bundle_store import BundleStore

from src.ingestion.temporal_loader import (
    load_temporal_splits,
)

from src.evaluation.threshold_evaluator import (
    evaluate_adaptive_threshold,
)

from scripts.evaluate_drift_detector import (
    calculate_scores,
)


DEFAULT_BUNDLE_ID = "bundle-e8cccb82e5a1"

EVALUATION_SPLITS = (
    "previous_distribution_test",
    "reference_validation",
)


def save_json(path, data):
    """Save structured evaluation results."""

    path.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def export_results(
    result,
    records,
    available_at_us,
    output_dir,
):
    """Export metrics, predictions and adaptation events."""

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 1. Performance metrics
    metrics = {
        "fixed": result["fixed_metrics"],
        "adaptive": result["adaptive_metrics"],
        "comparison": result["comparison"],
        "adaptation": result["adaptation_metrics"],
    }

    save_json(
        output_dir / "metrics.json",
        metrics,
    )

    # 2. Fixed vs adaptive comparison table
    metric_names = (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "false_negative_rate",
        "roc_auc",
        "pr_auc",
        "average_precision",
    )

    rows = []

    for name in metric_names:

        fixed = result["fixed_metrics"][name]
        adaptive = result["adaptive_metrics"][name]

        rows.append({
            "metric": name,
            "fixed": fixed,
            "adaptive": adaptive,
            "difference": (
                adaptive - fixed
                if fixed is not None
                and adaptive is not None
                else None
            ),
        })

    pd.DataFrame(rows).to_csv(
        output_dir / "performance_comparison.csv",
        index=False,
    )

    # 3. Confusion matrix comparison
    confusion_rows = []

    for method, key in (
        ("fixed", "fixed_metrics"),
        ("adaptive", "adaptive_metrics"),
    ):

        confusion_rows.append({
            "method": method,
            **result[key]["confusion_matrix"],
        })

    pd.DataFrame(confusion_rows).to_csv(
        output_dir / "confusion_matrix_comparison.csv",
        index=False,
    )

    # 4. Per-record evaluation history
    count = len(result["scores"])

    update_status = [None] * count
    update_reason = [None] * count

    for event in result["update_events"]:

        seq = event["seq"]

        update_status[seq] = event["status"]
        update_reason[seq] = event["reason"]

    history = pd.DataFrame({
        "seq": np.arange(count),

        "record_id": [
            record.record_id
            for record in records
        ],

        "available_at_us": available_at_us,

        "ground_truth_label": result["labels"],

        "anomaly_score": result["scores"],

        "fixed_threshold": result["fixed_threshold"],

        "adaptive_threshold": (
            result["adaptive_thresholds"]
        ),

        "fixed_prediction": (
            result["fixed_predictions"]
        ),

        "adaptive_prediction": (
            result["adaptive_predictions"]
        ),

        "threshold_id": result["threshold_ids"],

        "sample_category": (
            result["sample_categories"]
        ),

        "drift_detected": result["drift_flags"],

        "threshold_updated": result["update_flags"],

        "update_status": update_status,

        "update_reason": update_reason,
    })

    history.to_csv(
        output_dir / "threshold_history.csv.gz",
        index=False,
        compression="gzip",
    )

    # 5. Drift events
    drift_rows = []

    for event in result["drift_events"]:

        row = asdict(event)

        row["detected_at"] = (
            event.detected_at.isoformat()
        )

        seq = event.seq_end

        row["record_id"] = records[seq].record_id

        row["ground_truth_label"] = str(
            result["labels"][seq]
        )

        row["capture_available_at_us"] = int(
            available_at_us[seq]
        )

        drift_rows.append(row)

    save_json(
        output_dir / "drift_events.json",
        drift_rows,
    )

    pd.DataFrame(
        drift_rows,
        columns=[
            "drift_id",
            "bundle_id",
            "seq_start",
            "seq_end",
            "detector_params",
            "statistics",
            "detected_at",
            "record_id",
            "ground_truth_label",
            "capture_available_at_us",
        ],
    ).to_csv(
        output_dir / "drift_events.csv",
        index=False,
    )

    # 6. Threshold update events
    update_rows = []

    for event in result["update_events"]:

        seq = event["seq"]

        update_rows.append({
            **event,
            "record_id": records[seq].record_id,
            "capture_available_at_us": int(
                available_at_us[seq]
            ),
        })

    save_json(
        output_dir / "threshold_updates.json",
        update_rows,
    )

    flat_updates = []

    for event in update_rows:

        row = {
            key: value
            for key, value in event.items()
            if key != "artifact"
        }

        artifact = event.get("artifact")

        row["new_threshold_id"] = (
            artifact["threshold_id"]
            if artifact else None
        )

        row["valid_from_seq"] = (
            artifact["valid_from_seq"]
            if artifact else None
        )

        flat_updates.append(row)

    pd.DataFrame(
        flat_updates,
        columns=[
            "seq",
            "drift_seq",
            "status",
            "reason",
            "old_threshold",
            "candidate_threshold",
            "new_threshold",
            "sample_count",
            "selected_count",
            "confidence_ratio",
            "anomaly_ratio",
            "reference_median",
            "current_median",
            "scale_factor",
            "new_threshold_id",
            "valid_from_seq",
            "record_id",
            "capture_available_at_us",
        ],
    ).to_csv(
        output_dir / "threshold_updates.csv",
        index=False,
    )

    # 7. Attack-specific comparison
    fixed_attacks = result[
        "fixed_metrics"
    ]["attack_type_results"]

    adaptive_attacks = result[
        "adaptive_metrics"
    ]["attack_type_results"]

    attack_rows = []

    for attack_type in sorted(fixed_attacks):

        fixed = fixed_attacks[attack_type]
        adaptive = adaptive_attacks[attack_type]

        attack_rows.append({
            "attack_type": attack_type,
            "total": fixed["total"],
            "fixed_detected": fixed["detected"],
            "adaptive_detected": adaptive["detected"],
            "fixed_missed": fixed["missed"],
            "adaptive_missed": adaptive["missed"],
            "fixed_detection_rate": (
                fixed["detection_rate"]
            ),
            "adaptive_detection_rate": (
                adaptive["detection_rate"]
            ),
            "detection_rate_difference": (
                adaptive["detection_rate"]
                - fixed["detection_rate"]
            ),
        })

    pd.DataFrame(
        attack_rows,
        columns=[
            "attack_type",
            "total",
            "fixed_detected",
            "adaptive_detected",
            "fixed_missed",
            "adaptive_missed",
            "fixed_detection_rate",
            "adaptive_detection_rate",
            "detection_rate_difference",
        ],
    ).to_csv(
        output_dir / "attack_type_comparison.csv",
        index=False,
    )

    # 8. Final threshold artifact
    save_json(
        output_dir / "final_threshold.json",
        result["final_threshold_artifact"],
    )

    return metrics


def print_results(metrics):
    """Print a compact experiment summary."""

    fixed = metrics["fixed"]
    adaptive = metrics["adaptive"]
    adaptation = metrics["adaptation"]
    comparison = metrics["comparison"]

    print("\nPERFORMANCE COMPARISON")
    print("-" * 65)

    print(
        f"{'Metric':<30}"
        f"{'Fixed':>15}"
        f"{'Adaptive':>15}"
    )

    for name in (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "false_negative_rate",
    ):

        fixed_value = fixed[name]
        adaptive_value = adaptive[name]

        fixed_text = (
            f"{fixed_value:.6f}"
            if fixed_value is not None
            else "N/A"
        )

        adaptive_text = (
            f"{adaptive_value:.6f}"
            if adaptive_value is not None
            else "N/A"
        )

        print(
            f"{name:<30}"
            f"{fixed_text:>15}"
            f"{adaptive_text:>15}"
        )

    print("\nCONFUSION MATRICES")
    print("-" * 65)

    for name in ("tn", "fp", "fn", "tp"):

        print(
            f"{name.upper():<30}"
            f"{fixed['confusion_matrix'][name]:>15,}"
            f"{adaptive['confusion_matrix'][name]:>15,}"
        )

    print("\nADAPTATION STATISTICS")
    print("-" * 65)

    for key in (
        "total_records",
        "total_drift_events",
        "total_update_attempts",
        "total_threshold_updates",
        "total_skipped_updates",
        "skipped_update_reasons",
        "initial_threshold",
        "final_threshold",
        "threshold_change_percent",
        "adaptation_pending_at_end",
        "pending_samples_at_end",
        "pipeline_ms_per_record",
        "pipeline_records_per_second",
    ):

        print(f"{key}: {adaptation[key]}")

    print(
        "\nFalse positive reduction (%):",
        comparison["false_positive_reduction_percent"],
    )

    print(
        "Changed predictions:",
        comparison["changed_predictions"],
    )


def evaluate_split(
    dataset,
    splits_dir,
    split_name,
    loaded,
    config,
    output_dir,
):
    """Evaluate one independent chronological split."""

    print("\n" + "=" * 65)
    print(f"EVALUATION SPLIT: {split_name}")
    print("=" * 65)

    # 1. Load chronological records
    split = load_temporal_splits(
        dataset,
        splits_dir,
        [split_name],
        enrich_temporal=False,
    )[split_name]

    records = split["records"]
    labels = split["labels"]

    available_at_us = np.asarray(
        split["available_at_us"],
        dtype=np.int64,
    )

    if not (
        len(records)
        == len(labels)
        == len(available_at_us)
    ):
        raise ValueError(
            "Temporal split alignment mismatch"
        )

    if np.any(
        np.diff(available_at_us) < 0
    ):
        raise ValueError(
            "Records are not chronological"
        )

    print(f"Loaded records: {len(records):,}")

    # 2. Calculate reconstruction errors
    print("\nCalculating anomaly scores...")

    scores, timing = calculate_scores(
        records,
        loaded,
    )

    if len(scores) != len(records):
        raise ValueError(
            "Score and record alignment mismatch"
        )

    print(f"Calculated scores: {len(scores):,}")

    # 3. Fixed vs adaptive evaluation
    print("\nRunning threshold evaluation...")

    result = evaluate_adaptive_threshold(
        labels,
        scores,
        decider=loaded.decider,
        bundle_id=loaded.bundle.bundle_id,
        config=config,
    )

    # 4. Export results
    metrics = export_results(
        result,
        records,
        available_at_us,
        output_dir,
    )

    metrics["score_calculation_timing"] = timing

    save_json(
        output_dir / "metrics.json",
        metrics,
    )

    # 5. Display results
    print_results(metrics)

    print(f"\nResults saved to: {output_dir}")

    return metrics


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate fixed and adaptive thresholds"
        ),
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(
            "data/raw/cicids2017/"
            "GeneratedLabelledFlows.zip"
        ),
    )

    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path(
            "data/manifests/cicids2017"
        ),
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
        default=Path(
            "results/threshold_evaluation"
        ),
    )

    parser.add_argument(
        "--splits",
        nargs="+",
        choices=EVALUATION_SPLITS,
        default=list(EVALUATION_SPLITS),
    )

    args = parser.parse_args()

    config = load_config(args.config)

    if not config["threshold_adaptation"]:
        raise ValueError(
            "Threshold adaptation must be enabled"
        )

    # Load the existing E1 model bundle
    store = BundleStore(args.artifacts)

    loaded = store.load_bundle(
        args.bundle_id
    )

    if (
        loaded.transformer.numeric_transform
        != "log1p"
    ):
        raise ValueError(
            "Expected Log1p preprocessing"
        )

    if loaded.model.input_dim != 12:
        raise ValueError(
            "Expected E1 input dimension of 12"
        )

    if (
        loaded.transformer.feature_profile
        == "temporal_v1"
    ):
        raise ValueError(
            "Expected non-temporal E1 model"
        )

    # Create a separate experiment directory
    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    output_dir = (
        args.output
        / args.bundle_id
        / run_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("=" * 65)
    print("ADAPTIVE THRESHOLD EVALUATION")
    print("=" * 65)

    print(f"Bundle: {args.bundle_id}")
    print(f"Run ID: {run_id}")
    print(f"Initial threshold: {loaded.decider.threshold}")

    save_json(
        output_dir / "experiment_config.json",
        config,
    )

    results = {}

    for split_name in args.splits:

        results[split_name] = evaluate_split(
            dataset=args.dataset,
            splits_dir=args.splits_dir,
            split_name=split_name,
            loaded=loaded,
            config=config,
            output_dir=output_dir / split_name,
        )

    summary = {
        "run_id": run_id,
        "bundle_id": args.bundle_id,
        "model_id": loaded.decider.model_id,
        "initial_threshold_id": (
            loaded.decider.threshold_id
        ),
        "numeric_transform": (
            loaded.transformer.numeric_transform
        ),
        "feature_profile": (
            loaded.transformer.feature_profile
        ),
        "model_weights_updated": False,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "results": results,
    }

    save_json(
        output_dir / "summary.json",
        summary,
    )

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED")
    print("=" * 65)

    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
