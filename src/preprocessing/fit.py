"""Fit the numeric preprocessing artifact from the verified normal training split."""

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.ingestion.csv_reader import read_flow_csvs
from src.ingestion.feature_mapper import FEATURE_COLUMNS, NUMERIC_COLUMNS, SCHEMA_VERSION, map_flow_record
from src.preprocessing.cleaner import clean_features
from src.preprocessing.transformer import fit_preprocessing_from_cleaned

FIT_SPLIT = "normal_training"


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _training_rows(assignments: Path, expected_count: int) -> dict[str, np.ndarray]:
    selected = defaultdict(list)
    for chunk in pd.read_csv(
        assignments, usecols=["source", "source_row", "split"], chunksize=100_000,
        dtype={"source": "string", "source_row": "int64", "split": "string"},
    ):
        normal = chunk.loc[chunk["split"] == FIT_SPLIT]
        if normal["source"].isna().any():
            raise ValueError("Missing source name in training assignments")
        for source, source_rows in normal.groupby("source", sort=False)["source_row"]:
            selected[source].append(source_rows.to_numpy())

    rows_by_source = {source: np.concatenate(rows) for source, rows in selected.items()}
    if sum(map(len, rows_by_source.values())) != expected_count or not rows_by_source:
        raise ValueError("Training assignment count does not match the split manifest")
    for source, rows in rows_by_source.items():
        if (rows <= 0).any() or len(np.unique(rows)) != len(rows):
            raise ValueError(f"Invalid or duplicate training row numbers for {source}")
    return rows_by_source


def _load_training_capture(dataset: Path, training_rows: dict[str, np.ndarray], manifest: dict) -> pd.DataFrame:
    frames = {}
    for source, frame in read_flow_csvs(dataset, source_names=training_rows):
        if source in frames:
            raise ValueError(f"Duplicate training source: {source}")
        if dataset.is_dir() and _sha256(dataset / source) != manifest["source_sha256"][source]:
            raise ValueError(f"Training source checksum mismatch: {source}")
        rows = training_rows[source]
        if rows.max() > len(frame):
            raise ValueError(f"Training rows exceed the capture size: {source}")
        required = set(FEATURE_COLUMNS) | {"Label"}
        if missing := required.difference(frame):
            raise ValueError(f"{source}: missing columns: {', '.join(sorted(missing))}")
        chosen = frame.iloc[rows - 1]
        labels = chosen["Label"].astype("string").str.strip().str.upper()
        if not labels.fillna("UNKNOWN").eq("BENIGN").all():
            raise ValueError(f"{source}: normal training split contains records without the BENIGN label")
        frames[source] = chosen

    if missing_sources := training_rows.keys() - frames.keys():
        raise ValueError(f"Training sources not found: {', '.join(sorted(missing_sources))}")
    return pd.concat(frames, names=["source", "row_index"])


def _clean_training_rows(
    training: pd.DataFrame, numeric_names: tuple[str, ...],
) -> tuple[np.ndarray, list[str], Counter]:
    matrix = np.empty((len(training), len(numeric_names)), dtype=np.float64)
    protocols: list[str] = []
    rejected = Counter()
    used = 0
    received_at = datetime.now(timezone.utc)
    columns = tuple(FEATURE_COLUMNS)
    for (source, row_index), *values in training.loc[:, list(columns)].itertuples(name=None):
        record = map_flow_record(
            dict(zip(columns, values, strict=True)), source_id=source, seq=row_index + 1,
            event_time=None, received_at=received_at,
        )
        try:
            cleaned = clean_features(record)
        except ValueError as error:
            rejected[str(error).removeprefix(f"{record.record_id}: ")] += 1
            continue
        matrix[used] = [cleaned[name] for name in numeric_names]
        protocols.append(str(cleaned["protocol"]))
        used += 1
    return matrix[:used], protocols, rejected


def fit_training_artifact(dataset: Path, splits: Path, output: Path) -> dict:
    """Fit and save parameters while leaving the raw dataset and split assignments intact."""
    manifest_path = splits / "split_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported split manifest version")

    dataset_digest = None
    if dataset.is_file():
        dataset_digest = _sha256(dataset)
        if dataset_digest != manifest["input_sha256"]:
            raise ValueError("Dataset checksum does not match the split manifest")
    assignments = splits / "split_assignments.csv.gz"
    assignments_digest = _sha256(assignments)
    if assignments_digest != manifest["output_sha256"][assignments.name]:
        raise ValueError("Assignment checksum does not match the split manifest")

    expected_count = manifest["splits"][FIT_SPLIT]["records"]
    rows_by_source = _training_rows(assignments, expected_count)
    raw = _load_training_capture(dataset, rows_by_source, manifest)
    training = raw.drop_duplicates()
    numeric_names = tuple(NUMERIC_COLUMNS.values())
    matrix, protocols, rejections = _clean_training_rows(training, numeric_names)
    fitted_params = fit_preprocessing_from_cleaned(matrix, protocols, numeric_names)

    artifact = {
        "preprocessing_id": fitted_params["preprocessing_id"],
        "artifact_version": fitted_params["artifact_version"],
        "feature_schema_version": SCHEMA_VERSION,
        "dictionary_sha256": fitted_params["dictionary_sha256"],
        "fit_split": FIT_SPLIT,
        "dataset": dataset.name,
        "dataset_sha256": dataset_digest,
        "split_manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "split_assignments_sha256": assignments_digest,
        "training_sources": list(rows_by_source),
        "training_rows": {
            "assigned": expected_count,
            "duplicate_rows": len(raw) - len(training),
            "rejected_rows": sum(rejections.values()),
            "rejections_by_reason": dict(rejections),
            "used": len(matrix),
        },
        "feature_order": fitted_params["feature_order"],
        "numeric_feature_order": fitted_params["numeric_feature_order"],
        "numeric_parameters": fitted_params["numeric_parameters"],
        "categorical_parameters": fitted_params["categorical_parameters"],
        "feature_groups": fitted_params["feature_groups"],
        "reference_median": fitted_params["reference_median"],
        "dropped_numeric_features": fitted_params["dropped_numeric_features"],
    }
    if dataset_digest is None:
        artifact["training_source_sha256"] = {
            source: manifest["source_sha256"][source] for source in rows_by_source
        }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        report = Path(scratch) / "numeric_parameters.json"
        report.write_text(json.dumps(artifact, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        report.replace(output / report.name)
    return artifact
