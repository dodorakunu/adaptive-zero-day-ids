"""Train the static Autoencoder bundle from verified CICIDS2017 normal splits."""

import argparse
import json

from collections import defaultdict
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

from src.application.static_pipeline import train_initial_bundle

from src.config_loader import (
    MAIN_CONFIG_PATH,
    load_config,
)
from src.threshold.calibrator import (
    DENGELI_ADAPTIF_TIERED_QUANTILES,
    TAM_ADAPTIF_TIERED_QUANTILES,
)

from src.contracts import TrafficRecord

from src.ingestion.csv_reader import read_flow_csvs

from src.ingestion.feature_mapper import (
    feature_columns_for_profile,
    map_flow_record,
)

from src.ingestion.temporal_loader import (
    load_temporal_splits,
)

from src.preprocessing.derived_features import (
    SUPPORTED_FEATURE_PROFILES,
)


REQUIRED_SPLITS = (
    "normal_training",
    "normal_validation",
    "normal_calibration",
)

CHRONOLOGICAL_FEATURE_PROFILES = (
    "temporal_v1",
    "connection_history_v1",
)


def _sha256(path: Path) -> str:

    with path.open("rb") as stream:

        return file_digest(
            stream,
            "sha256",
        ).hexdigest()


def _load_normal_split_records(
    dataset: Path,
    splits_dir: Path,
    *,
    feature_profile: str = "baseline",
) -> dict[str, list[TrafficRecord]]:

    manifest_path = (
        splits_dir / "split_manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if manifest.get("schema_version") != 1:

        raise ValueError(
            "Unsupported split manifest version"
        )

    if (
        dataset.is_file()
        and _sha256(dataset) != manifest["input_sha256"]
    ):

        raise ValueError(
            "Dataset checksum does not match split manifest"
        )

    assignments_path = (
        splits_dir / "split_assignments.csv.gz"
    )

    if _sha256(assignments_path) != manifest[
        "output_sha256"
    ][assignments_path.name]:

        raise ValueError(
            "Assignment checksum does not match split manifest"
        )

    rows_by_split_source: dict[
        str, dict[str, list[np.ndarray]]
    ] = {
        split: defaultdict(list)
        for split in REQUIRED_SPLITS
    }

    needed_sources: set[str] = set()

    for chunk in pd.read_csv(
        assignments_path,
        usecols=[
            "source",
            "source_row",
            "split",
        ],
        chunksize=100_000,
        dtype={
            "source": "string",
            "source_row": "int64",
            "split": "string",
        },
    ):

        subset = chunk.loc[
            chunk["split"].isin(REQUIRED_SPLITS)
        ]

        for (
            split_name,
            source,
        ), group in subset.groupby(
            ["split", "source"],
            sort=False,
        )["source_row"]:

            rows_by_split_source[
                str(split_name)
            ][str(source)].append(
                group.to_numpy()
            )

            needed_sources.add(
                str(source)
            )

    records_by_split: dict[
        str, list[TrafficRecord]
    ] = {
        split: []
        for split in REQUIRED_SPLITS
    }

    columns = tuple(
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

        if (
            dataset.is_dir()
            and _sha256(dataset / source)
            != manifest["source_sha256"][source]
        ):

            raise ValueError(
                f"Source checksum mismatch: {source}"
            )

        for split_name in REQUIRED_SPLITS:

            chunks = rows_by_split_source[
                split_name
            ].get(source)

            if not chunks:

                continue

            row_numbers = np.concatenate(
                chunks
            )

            chosen = frame.iloc[
                row_numbers - 1
            ]

            labels = (
                chosen["Label"]
                .astype("string")
                .str.strip()
                .str.upper()
            )

            if not labels.fillna(
                "UNKNOWN"
            ).eq("BENIGN").all():

                raise ValueError(
                    f"{source}: split {split_name} "
                    "contains non-BENIGN rows"
                )

            if split_name == "normal_training":

                chosen = chosen.drop_duplicates()

            for row_index, *values in chosen.loc[
                :, list(columns)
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
                    event_time=None,
                    received_at=received_at,
                    feature_profile=feature_profile,
                )

                records_by_split[
                    split_name
                ].append(record)

    return records_by_split


def main() -> None:

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=Path(
            "data/raw/cicids2017/GeneratedLabelledFlows.zip"
        ),
        help="Original verified flow dataset",
    )

    parser.add_argument(
        "--splits",
        type=Path,
        default=Path(
            "data/manifests/cicids2017"
        ),
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=MAIN_CONFIG_PATH,
    )

    parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path("artifacts"),
    )

    parser.add_argument(
        "--bundle-id",
        help="Optional explicit bundle version ID",
    )

    parser.add_argument(
        "--numeric-transform",
        choices=[
            "identity",
            "log1p",
        ],
        default="log1p",
        help="Numeric feature transformation method",
    )

    parser.add_argument(
        "--feature-profile",
        choices=SUPPORTED_FEATURE_PROFILES,
        default="connection_history_v1",
        help="Feature engineering profile",
    )

    parser.add_argument(
        "--confidence-quantile",
        type=float,
        default=0.80,
        help="Normal confidence quantile boundary for M05 anti-poisoning (default: 0.80)",
    )

    parser.add_argument(
        "--tiered-profile",
        choices=["tam", "dengeli", "none"],
        default="tam",
        help="3-tier alarm threshold profile embedded in threshold.json (default: tam)",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    print("\nTRAINING CONFIGURATION")
    print("-" * 60)

    print(
        f"Feature profile: {args.feature_profile}"
    )

    print(
        f"Numeric transform: {args.numeric_transform}"
    )

    print(
        f"Artifacts directory: {args.artifacts}"
    )

    print("\nLoading normal training splits...")

    # E3 and E6 require chronological feature enrichment.
    if args.feature_profile in CHRONOLOGICAL_FEATURE_PROFILES:

        temporal_splits = load_temporal_splits(
            args.dataset,
            args.splits,
            REQUIRED_SPLITS,
            feature_profile=args.feature_profile,
            enrich_temporal=(
                args.feature_profile == "temporal_v1"
            ),
        )

        splits = {
            name: temporal_splits[name]["records"]
            for name in REQUIRED_SPLITS
        }

    else:

        # E0, E1, E2, E4-A and E4-B.
        splits = _load_normal_split_records(
            args.dataset,
            args.splits,
            feature_profile=args.feature_profile,
        )

    print("\nLOADED RECORDS")
    print("-" * 60)

    for name in REQUIRED_SPLITS:

        print(
            f"{name}: {len(splits[name]):,}"
        )

    tiered_quantiles = None
    if args.tiered_profile == "tam":
        tiered_quantiles = TAM_ADAPTIF_TIERED_QUANTILES
    elif args.tiered_profile == "dengeli":
        tiered_quantiles = DENGELI_ADAPTIF_TIERED_QUANTILES

    loaded = train_initial_bundle(
        splits["normal_training"],
        splits["normal_validation"],
        splits["normal_calibration"],
        config=config,
        artifacts_root=args.artifacts,
        bundle_id=args.bundle_id,
        numeric_transform=args.numeric_transform,
        feature_profile=args.feature_profile,
        confidence_quantile=args.confidence_quantile,
        tiered_quantiles=tiered_quantiles,
    )

    print("\nTRAINING COMPLETED")
    print("-" * 60)

    print(
        f"Active bundle: {loaded.bundle.bundle_id}"
    )

    print(
        f"Model: {loaded.bundle.model_id}"
    )

    print(
        f"Input dimension: {loaded.model.input_dim}"
    )

    print(
        f"Latent dimension: {loaded.model.latent_dim}"
    )

    print(
        f"Preprocessing: {loaded.bundle.preprocessing_id}"
    )

    print(
        f"Threshold ID: {loaded.bundle.threshold_id}"
    )

    print(
        f"Initial threshold: {loaded.decider.threshold:.10g}"
    )
    if loaded.decider.tiered_thresholds is not None:
        tt = loaded.decider.tiered_thresholds
        print(
            "Tiered thresholds (Red / Orange / Yellow): "
            f"{tt['tau_high']:.6g} / {tt['tau_mid']:.6g} / {tt['tau_low']:.6g}"
        )

    print(
        f"Numeric transform: "
        f"{loaded.transformer.numeric_transform}"
    )

    print(
        f"Feature profile: "
        f"{loaded.transformer.feature_profile}"
    )

    print("\nMODEL INPUT FEATURES")

    for name in loaded.transformer.feature_names:

        print(f" - {name}")


if __name__ == "__main__":

    main()