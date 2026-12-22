"""Load verified traffic splits in chronological order with optional causal temporal features."""

from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion.csv_reader import read_flow_csvs

from src.ingestion.feature_mapper import (
    feature_columns_for_profile,
    map_flow_record,
)

from src.ingestion.timestamps import parse_capture_time

from src.preprocessing.cleaner import clean_features

from src.preprocessing.temporal_features import (
    TEMPORAL_BASE_FEATURES,
    DEFAULT_WINDOW_SIZE,
    compute_availability_us,
    compute_causal_window_features,
)


TRAINING_SPLITS = (
    "normal_training",
    "normal_validation",
    "normal_calibration",
)

EVALUATION_SPLITS = (
    "previous_distribution_test",
    "reference_validation",
)


def sha256(path):

    with path.open("rb") as stream:

        return file_digest(
            stream,
            "sha256",
        ).hexdigest()


def load_temporal_splits(
    dataset: Path,
    splits_dir: Path,
    split_names,
    *,
    window_size=DEFAULT_WINDOW_SIZE,
    enrich_temporal: bool = True,
    feature_profile: str = "baseline",
):
    """Load chronological splits for the selected feature profile."""

    dataset = Path(dataset)
    splits_dir = Path(splits_dir)
    split_names = tuple(split_names)

    # Select raw columns according to the feature profile.
    columns = list(
        feature_columns_for_profile(
            feature_profile
        )
    )

    if type(enrich_temporal) is not bool:

        raise ValueError(
            "enrich_temporal must be a boolean"
        )

    allowed_splits = (
        *TRAINING_SPLITS,
        *EVALUATION_SPLITS,
    )

    if (
        not split_names
        or len(set(split_names)) != len(split_names)
        or any(
            name not in allowed_splits
            for name in split_names
        )
    ):

        raise ValueError(
            "Invalid temporal split selection"
        )

    manifest = json.loads(
        (splits_dir / "split_manifest.json")
        .read_text(encoding="utf-8")
    )

    if manifest.get("schema_version") != 1:

        raise ValueError(
            "Unsupported split manifest version"
        )

    if not dataset.is_file():

        raise ValueError(
            "Expected a verified dataset archive or file"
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

    assignments = pd.read_csv(
        assignments_path,
        usecols=[
            "record_id",
            "source",
            "source_row",
            "event_time",
            "split",
        ],
    )

    assignments = assignments.loc[
        assignments["split"].isin(split_names)
    ].copy()

    if assignments["record_id"].duplicated().any():

        raise ValueError(
            "Duplicate record identifiers"
        )

    for split in split_names:

        count = int(
            assignments["split"].eq(split).sum()
        )

        expected = manifest["splits"][split]["records"]

        if count != expected:

            raise ValueError(
                f"Assignment count mismatch: {split}"
            )

    records_by_split = defaultdict(list)

    labels_by_split = defaultdict(list)

    history_by_split = defaultdict(list)

    assigned_counts = defaultdict(int)

    duplicates_removed = defaultdict(int)

    received_at = datetime.now(timezone.utc)

    needed_sources = set(
        assignments["source"]
    )

    for source, frame in read_flow_csvs(
        dataset,
        source_names=needed_sources,
    ):

        source_assignments = assignments.loc[
            assignments["source"] == source
        ]

        for split in split_names:

            selected = source_assignments.loc[
                source_assignments["split"] == split
            ].copy()

            if selected.empty:

                continue

            rows = selected[
                "source_row"
            ].to_numpy(dtype=np.int64)

            if (
                np.any(rows < 1)
                or np.any(rows > len(frame))
                or len(np.unique(rows)) != len(rows)
            ):

                raise ValueError(
                    f"Invalid row assignments: {source}"
                )

            assigned_counts[split] += len(rows)

            chosen = frame.iloc[rows - 1]

            if split == "normal_training":

                original_count = len(chosen)

                chosen = chosen.drop_duplicates()

                duplicates_removed[split] += (
                    original_count - len(chosen)
                )

            labels = (
                chosen["Label"]
                .astype("string")
                .str.strip()
                .str.upper()
            )

            if (
                labels.isna().any()
                or labels.isin(
                    ["", "UNKNOWN"]
                ).any()
            ):

                raise ValueError(
                    "Missing ground-truth label"
                )

            if split in (
                *TRAINING_SPLITS,
                "previous_distribution_test",
            ):

                if not labels.eq("BENIGN").all():

                    raise ValueError(
                        f"Unexpected attack labels: {split}"
                    )

            parsed_times = parse_capture_time(
                chosen["Timestamp"]
            )

            selected_by_row = selected.set_index(
                "source_row"
            )

            manifest_times = pd.to_datetime(
                selected_by_row.loc[
                    chosen.index + 1,
                    "event_time",
                ],
                errors="raise",
            )

            if not np.array_equal(
                parsed_times.to_numpy(
                    dtype="datetime64[us]"
                ),
                manifest_times.to_numpy(
                    dtype="datetime64[us]"
                ),
            ):

                raise ValueError(
                    f"Timestamp mismatch: {source}"
                )

            available_times = compute_availability_us(
                chosen["Timestamp"],
                chosen["Flow Duration"],
            )

            # Load the columns required by the selected profile.
            for row_index, *values in chosen.loc[
                :, columns
            ].itertuples(name=None):

                record = map_flow_record(
                    dict(
                        zip(
                            columns,
                            values,
                            strict=True,
                        )
                    ),
                    source_id=source,
                    seq=int(row_index) + 1,
                    event_time=parsed_times.loc[
                        row_index
                    ].to_pydatetime(),
                    received_at=received_at,
                    feature_profile=feature_profile,
                )

                expected_id = selected_by_row.loc[
                    int(row_index) + 1,
                    "record_id",
                ]

                if record.record_id != expected_id:

                    raise ValueError(
                        "Record identifier mismatch"
                    )

                # Preserve flow availability time independently
                # of the selected feature profile.

                history = {
                    "record_id": record.record_id,
                    "available_at_us": int(
                        available_times.loc[row_index]
                    ),
                }

                # Compute temporal features only when required.

                if enrich_temporal:

                    cleaned = clean_features(
                        record,
                        feature_profile=feature_profile,
                    )

                    history.update({
                        name: cleaned[name]
                        for name in TEMPORAL_BASE_FEATURES
                    })

                records_by_split[split].append(
                    record
                )

                labels_by_split[split].append(
                    str(labels.loc[row_index])
                )

                history_by_split[split].append(
                    history
                )

    results = {}

    for split in split_names:

        expected = manifest["splits"][split]["records"]

        if assigned_counts[split] != expected:

            raise ValueError(
                f"Incomplete split loading: {split}"
            )

        expected_used = (
            expected - duplicates_removed[split]
        )

        if len(records_by_split[split]) != expected_used:

            raise ValueError(
                f"Unexpected record count: {split}"
            )

        history_frame = pd.DataFrame(
            history_by_split[split]
        ).set_index("record_id")

        # Sort records by flow availability time.

        order = np.argsort(
            history_frame[
                "available_at_us"
            ].to_numpy(),
            kind="stable",
        )

        # Non-temporal feature profiles:
        # chronological loading without E3 rolling-window features.

        if not enrich_temporal:

            results[split] = {
                "records": [
                    records_by_split[split][position]
                    for position in order
                ],
                "labels": [
                    labels_by_split[split][position]
                    for position in order
                ],
                "available_at_us": [
                    int(
                        history_frame[
                            "available_at_us"
                        ].iloc[position]
                    )
                    for position in order
                ],
            }

            print(
                f"{split}: "
                f"{len(order):,} chronological records, "
                f"{duplicates_removed[split]} duplicates removed"
            )

            continue

        # E3 temporal feature enrichment.

        temporal = compute_causal_window_features(
            history_frame,
            window_size=window_size,
        )

        enriched_records = []

        ordered_labels = []

        for position in order:

            record = records_by_split[split][position]

            temporal_values = {
                name: (
                    None
                    if pd.isna(value)
                    else float(value)
                )
                for name, value in temporal.loc[
                    record.record_id
                ].items()
            }

            enriched = replace(
                record,
                raw_features={
                    **record.raw_features,
                    **temporal_values,
                },
            )

            enriched_records.append(
                enriched
            )

            ordered_labels.append(
                labels_by_split[split][position]
            )

        results[split] = {
            "records": enriched_records,
            "labels": ordered_labels,
        }

        print(
            f"{split}: "
            f"{len(enriched_records):,} records, "
            f"{duplicates_removed[split]} duplicates removed"
        )

    return results