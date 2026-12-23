"""Evaluate the trained static Autoencoder on development splits."""

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.evaluation.static_evaluator import (
    evaluate_static_predictions,
)

from src.ingestion.csv_reader import read_flow_csvs

from src.ingestion.feature_mapper import (
    feature_columns_for_profile,
    map_flow_record,
)

from src.registry.bundle_store import BundleStore

from src.evaluation.static_visualizer import (
    generate_visualizations,
)

from src.ingestion.temporal_loader import (
    load_temporal_splits,
)

from src.preprocessing.temporal_features import (
    DEFAULT_WINDOW_SIZE,
)

from src.preprocessing.connection_history import (
    WINDOW_MINUTES,
    CONNECTION_HISTORY_FEATURE_NAMES,
)


EVALUATION_SPLITS = (
    "previous_distribution_test",
    "reference_validation",
)

CHRONOLOGICAL_FEATURE_PROFILES = (
    "temporal_v1",
    "connection_history_v1",
)

CHUNK_SIZE = 20_000


def sha256(path):

    with path.open("rb") as stream:

        return file_digest(
            stream,
            "sha256",
        ).hexdigest()


def load_assignments(dataset, splits_dir):

    manifest = json.loads(
        (splits_dir / "split_manifest.json")
        .read_text(encoding="utf-8")
    )

    if manifest.get("schema_version") != 1:

        raise ValueError(
            "Unsupported split manifest version"
        )

    if sha256(dataset) != manifest["input_sha256"]:

        raise ValueError(
            "Dataset checksum mismatch"
        )

    assignments_path = (
        splits_dir / "split_assignments.csv.gz"
    )

    if sha256(assignments_path) != manifest["output_sha256"][
        assignments_path.name
    ]:

        raise ValueError(
            "Assignment checksum mismatch"
        )

    assignments = defaultdict(
        lambda: defaultdict(list)
    )

    for chunk in pd.read_csv(
        assignments_path,
        usecols=[
            "source",
            "source_row",
            "split",
        ],
        chunksize=100_000,
    ):

        selected = chunk[
            chunk["split"].isin(EVALUATION_SPLITS)
        ]

        for (
            split,
            source,
        ), group in selected.groupby(
            ["split", "source"],
            sort=False,
        ):

            assignments[split][source].append(
                group["source_row"].to_numpy(
                    dtype=np.int64
                )
            )

    return assignments


def evaluate_temporal_bundle(
    dataset,
    splits_dir,
    loaded,
):
    """Evaluate E3 and E6 bundles using causal chronological features."""

    results = {}

    labels_by_split = defaultdict(list)

    scores_by_split = defaultdict(list)

    feature_profile = (
        loaded.transformer.feature_profile
    )

    for split in EVALUATION_SPLITS:

        print(
            f"\nEvaluating chronological split: {split}"
        )

        started = perf_counter()

        temporal = load_temporal_splits(
            dataset,
            splits_dir,
            [split],
            feature_profile=feature_profile,
            enrich_temporal=(
                feature_profile == "temporal_v1"
            ),
        )[split]

        loading_time = (
            perf_counter() - started
        )

        records = temporal["records"]

        labels = temporal["labels"]

        preprocessing_time = 0.0

        inference_time = 0.0

        for start in range(
            0,
            len(records),
            CHUNK_SIZE,
        ):

            batch = records[
                start:start + CHUNK_SIZE
            ]

            batch_labels = labels[
                start:start + CHUNK_SIZE
            ]

            started = perf_counter()

            matrix, valid_records, errors = (
                loaded.transformer.transform_batch_matrix(
                    batch
                )
            )

            preprocessing_time += (
                perf_counter() - started
            )

            if errors or len(valid_records) != len(batch):

                raise ValueError(
                    f"Preprocessing rejected records: {errors[:3]}"
                )

            if [
                r.record_id
                for r in valid_records
            ] != [
                r.record_id
                for r in batch
            ]:

                raise ValueError(
                    "Record alignment mismatch"
                )

            started = perf_counter()

            scores = loaded.scorer.score_batch(
                matrix,
                batch_size=1024,
            )

            inference_time += (
                perf_counter() - started
            )

            if len(scores) != len(batch_labels):

                raise ValueError(
                    "Score-label alignment mismatch"
                )

            labels_by_split[split].extend(
                batch_labels
            )

            scores_by_split[split].extend(
                scores.tolist()
            )

            processed = min(
                start + CHUNK_SIZE,
                len(records),
            )

            print(
                f"Processed: {processed:,}/{len(records):,}"
            )

        count = len(
            labels_by_split[split]
        )

        if count == 0 or count != len(records):

            raise ValueError(
                f"Incomplete temporal evaluation: {split}"
            )

        metrics = evaluate_static_predictions(
            labels_by_split[split],
            scores_by_split[split],
            loaded.decider.threshold,
        )

        metrics["preprocessing_ms_per_record"] = (
            preprocessing_time * 1000 / count
        )

        metrics["inference_ms_per_record"] = (
            inference_time * 1000 / count
        )

        metrics["temporal_loading_ms_per_record"] = (
            loading_time * 1000 / count
        )

        results[split] = metrics

        del temporal, records, labels

    return (
        results,
        labels_by_split,
        scores_by_split,
    )


def evaluate_bundle(
    dataset,
    splits_dir,
    loaded,
):

    feature_profile = (
        loaded.transformer.feature_profile
    )

    # E3 and E6 require chronological feature enrichment.
    if feature_profile in CHRONOLOGICAL_FEATURE_PROFILES:

        return evaluate_temporal_bundle(
            dataset,
            splits_dir,
            loaded,
        )

    # E0, E1, E2, E4-A and E4-B.
    assignments = load_assignments(
        dataset,
        splits_dir,
    )

    needed_sources = {
        source
        for sources in assignments.values()
        for source in sources
    }

    labels_by_split = defaultdict(list)

    scores_by_split = defaultdict(list)

    preprocessing_times = defaultdict(float)

    inference_times = defaultdict(float)

    expected_counts = {
        split: sum(
            len(rows)
            for chunks in assignments[split].values()
            for rows in chunks
        )
        for split in EVALUATION_SPLITS
    }

    columns = list(
        feature_columns_for_profile(
            feature_profile
        )
    )

    received_at = datetime.now(
        timezone.utc
    )

    for source, frame in read_flow_csvs(
        dataset,
        source_names=needed_sources,
    ):

        for split in EVALUATION_SPLITS:

            chunks = assignments[split].get(
                source
            )

            if not chunks:

                continue

            row_numbers = np.concatenate(
                chunks
            )

            if (
                np.any(row_numbers < 1)
                or np.any(row_numbers > len(frame))
                or len(np.unique(row_numbers)) != len(row_numbers)
            ):

                raise ValueError(
                    "Invalid split row assignments"
                )

            print(
                f"Evaluating {split}: {source}"
            )

            for start in range(
                0,
                len(row_numbers),
                CHUNK_SIZE,
            ):

                rows = row_numbers[
                    start:start + CHUNK_SIZE
                ]

                chosen = frame.iloc[
                    rows - 1
                ]

                labels = (
                    chosen["Label"]
                    .astype("string")
                    .str.strip()
                    .str.upper()
                )

                if labels.isna().any():

                    raise ValueError(
                        "Missing ground-truth label"
                    )

                if (
                    split == "previous_distribution_test"
                    and not labels.eq("BENIGN").all()
                ):

                    raise ValueError(
                        "Previous distribution test contains attacks"
                    )

                records = [
                    map_flow_record(
                        dict(
                            zip(
                                columns,
                                values,
                                strict=True,
                            )
                        ),
                        source_id=source,
                        seq=int(row_index) + 1,
                        event_time=None,
                        received_at=received_at,
                        feature_profile=feature_profile,
                    )
                    for row_index, *values
                    in chosen.loc[
                        :, columns
                    ].itertuples(name=None)
                ]

                started = perf_counter()

                matrix, valid_records, errors = (
                    loaded.transformer.transform_batch_matrix(
                        records
                    )
                )

                preprocessing_times[split] += (
                    perf_counter() - started
                )

                if (
                    errors
                    or len(valid_records) != len(records)
                ):

                    raise ValueError(
                        f"Preprocessing rejected records: {errors[:3]}"
                    )

                if [
                    r.record_id
                    for r in valid_records
                ] != [
                    r.record_id
                    for r in records
                ]:

                    raise ValueError(
                        "Record alignment mismatch"
                    )

                started = perf_counter()

                scores = loaded.scorer.score_batch(
                    matrix,
                    batch_size=1024,
                )

                inference_times[split] += (
                    perf_counter() - started
                )

                if len(scores) != len(labels):

                    raise ValueError(
                        "Score-label alignment mismatch"
                    )

                labels_by_split[split].extend(
                    labels.tolist()
                )

                scores_by_split[split].extend(
                    scores.tolist()
                )

    results = {}

    for split in EVALUATION_SPLITS:

        count = len(
            labels_by_split[split]
        )

        if (
            count == 0
            or count != expected_counts[split]
        ):

            raise ValueError(
                f"Incomplete evaluation: {split}"
            )

        metrics = evaluate_static_predictions(
            labels_by_split[split],
            scores_by_split[split],
            loaded.decider.threshold,
        )

        metrics["preprocessing_ms_per_record"] = (
            preprocessing_times[split] * 1000 / count
        )

        metrics["inference_ms_per_record"] = (
            inference_times[split] * 1000 / count
        )

        results[split] = metrics

    return (
        results,
        labels_by_split,
        scores_by_split,
    )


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
        default=Path(
            "data/manifests/cicids2017"
        ),
    )

    parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path("artifacts"),
    )

    parser.add_argument(
        "--bundle-id"
    )

    args = parser.parse_args()

    store = BundleStore(
        args.artifacts
    )

    if args.bundle_id:

        loaded = store.load_bundle(
            args.bundle_id
        )

    else:

        loaded = store.load_active_bundle()

    feature_profile = (
        loaded.transformer.feature_profile
    )

    print("\nEVALUATION CONFIGURATION")
    print("-" * 60)

    print(
        f"Bundle: {loaded.bundle.bundle_id}"
    )

    print(
        f"Threshold: {loaded.decider.threshold}"
    )

    print(
        f"Feature profile: {feature_profile}"
    )

    print(
        f"Numeric transform: "
        f"{loaded.transformer.numeric_transform}"
    )

    print(
        f"Input dimension: {loaded.model.input_dim}"
    )

    results, labels_by_split, scores_by_split = (
        evaluate_bundle(
            args.dataset,
            args.splits,
            loaded,
        )
    )

    report = {
        "bundle_id": loaded.bundle.bundle_id,

        "model_id": loaded.bundle.model_id,

        "preprocessing_id": (
            loaded.bundle.preprocessing_id
        ),

        "threshold_id": loaded.bundle.threshold_id,

        "created_at": (
            datetime.now(timezone.utc).isoformat()
        ),

        "device": "cpu",

        "inference_batch_size": 1024,

        "results": results,

        "feature_profile": feature_profile,

        "numeric_transform": (
            loaded.transformer.numeric_transform
        ),

        "temporal_window_size": (
            DEFAULT_WINDOW_SIZE
            if feature_profile == "temporal_v1"
            else None
        ),
    }

    # Additional metadata for the E6 experiment.
    if feature_profile == "connection_history_v1":

        report["connection_history_windows_minutes"] = (
            list(WINDOW_MINUTES)
        )

        report["connection_history_features"] = (
            list(CONNECTION_HISTORY_FEATURE_NAMES)
        )

        report["connection_history_policy"] = (
            "completed_availability_minute_v1"
        )

    run_id = datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output_dir = (
        Path("results/static_evaluation")
        / loaded.bundle.bundle_id
        / run_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    output_path = (
        output_dir / "metrics.json"
    )

    output_path.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    for split in EVALUATION_SPLITS:

        split_dir = (
            output_dir
            / "figures"
            / split
        )

        generate_visualizations(
            labels_by_split[split],
            scores_by_split[split],
            results[split],
            split_dir,
        )

        pd.DataFrame({
            "label": labels_by_split[split],
            "anomaly_score": scores_by_split[split],
        }).to_csv(
            output_dir / f"{split}_scores.csv.gz",
            index=False,
            compression="gzip",
        )

        print(
            f"Visualizations saved: {split_dir}"
        )

    print("\nEVALUATION RESULTS")
    print("-" * 60)

    print(
        json.dumps(
            report,
            indent=4,
            allow_nan=False,
        )
    )

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":

    main()