"""Generate read-only exploratory reports for the CICIDS2017 flow data."""

import json
from collections import Counter
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.ingestion.csv_reader import read_flow_csvs
from src.ingestion.feature_mapper import FEATURE_COLUMNS, NUMERIC_COLUMNS
from src.ingestion.timestamps import parse_capture_time

SAMPLE_PER_FILE = 5_000


def _numeric_statistics(source: str, frame: pd.DataFrame) -> list[dict]:
    rows = []
    for name in frame:
        column = frame[name]
        numeric = (
            column if pd.api.types.is_numeric_dtype(column.dtype)
            else pd.to_numeric(column, errors="coerce")
        )
        count = int(numeric.count())
        if not count and name not in NUMERIC_COLUMNS:
            continue
        values = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
        finite = values[np.isfinite(values)]
        rows.append({
            "source": source,
            "column": name,
            "invalid_numeric": int(column.count()) - count,
            "infinite": int(np.isinf(values).sum()),
            "finite": int(finite.size),
            "negative": int((finite < 0).sum()),
            "zero": int((finite == 0).sum()),
            "min": float(finite.min()) if finite.size else None,
            "max": float(finite.max()) if finite.size else None,
            "mean": float(finite.mean()) if finite.size else None,
            "constant": bool(finite.size and finite.min() == finite.max()),
        })
    return rows


def _save_plot(output: Path, figure: Figure) -> None:
    FigureCanvasAgg(figure).print_figure(output, dpi=150)


def _write_plots(folder: Path, labels: Counter, hourly: Counter, correlation: pd.DataFrame) -> None:
    figure = Figure(figsize=(10, 6), layout="constrained")
    axes = figure.subplots()
    if labels:
        names, counts = zip(*reversed(labels.most_common()))
        axes.barh(names, counts)
        axes.set_xscale("log")
    axes.set(xlabel="Flow records (log scale)", title="CICIDS2017 label distribution")
    _save_plot(folder / "label_distribution.png", figure)

    figure = Figure(figsize=(11, 4), layout="constrained")
    axes = figure.subplots()
    if hourly:
        hours, counts = zip(*sorted(hourly.items()))
        axes.bar(hours, counts, width=1 / 24)
        figure.autofmt_xdate()
    else:
        axes.text(0.5, 0.5, "No parseable timestamps", ha="center", transform=axes.transAxes)
    axes.set(xlabel="Capture-local time", ylabel="Flow records per hour", title="Hourly traffic")
    _save_plot(folder / "temporal_distribution.png", figure)

    figure = Figure(figsize=(9, 7), layout="constrained")
    axes = figure.subplots()
    image = axes.imshow(correlation.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    positions = range(len(correlation))
    axes.set_xticks(positions, correlation.columns, rotation=45, ha="right")
    axes.set_yticks(positions, correlation.index)
    axes.set_title("Candidate numeric features (sampled Pearson correlation)")
    figure.colorbar(image, ax=axes)
    _save_plot(folder / "correlation_matrix.png", figure)


def inspect_dataset(path: Path, output: Path, timestamp_format: str | None = None) -> dict:
    """Profile each source file and write reports without changing the input records."""
    files = []
    duplicate_rows = []
    statistics = []
    missing = []
    samples = []
    labels = Counter()
    hourly = Counter()

    for source, frame in read_flow_csvs(path):
        empty = frame.isna().all(axis=1)
        records = frame.loc[~empty] if empty.any() else frame
        source_labels = Counter()
        if "Label" in records:
            label = records["Label"].astype("string").str.strip().replace("", pd.NA)
            source_labels.update(label.fillna("UNKNOWN").value_counts().to_dict())
        else:
            source_labels["UNKNOWN"] += len(records)
        labels.update(source_labels)

        times = (
            parse_capture_time(records["Timestamp"], timestamp_format)
            if "Timestamp" in records else pd.Series(pd.NaT, index=records.index, dtype="datetime64[ns]")
        )
        hourly.update(times.dt.floor("h").value_counts().to_dict())
        valid_times = times.dropna()
        source_missing = records.isna().sum()
        missing.extend({"source": source, "column": name, "missing": int(count)}
                       for name, count in source_missing.items())
        statistics.extend(_numeric_statistics(source, records))
        duplicate_rows.append({
            "source": source,
            "duplicate_records_within_file": int(records.duplicated().sum()),
        })

        sample = records.sample(n=min(SAMPLE_PER_FILE, len(records)), random_state=42)
        sample = sample.reindex(columns=list(NUMERIC_COLUMNS)).apply(pd.to_numeric, errors="coerce")
        samples.append(sample.replace([np.inf, -np.inf], np.nan))
        files.append({
            "source": source,
            "csv_rows": len(frame),
            "empty_rows": int(empty.sum()),
            "records": len(records),
            "columns": dict(zip(frame.columns, frame.dtypes.astype(str), strict=True)),
            "missing_candidate_columns": [name for name in FEATURE_COLUMNS if name not in frame],
            "labels": dict(source_labels),
            "unparsed_timestamps": len(records) - len(valid_times),
            "timestamp_min": None if valid_times.empty else valid_times.min().isoformat(),
            "timestamp_max": None if valid_times.empty else valid_times.max().isoformat(),
            "timestamp_order_in_file": bool(valid_times.is_monotonic_increasing),
        })

    sample = pd.concat(samples, ignore_index=True)
    summary = {
        "input": path.name,
        "csv_files": len(files),
        "csv_rows": sum(file["csv_rows"] for file in files),
        "empty_rows": sum(file["empty_rows"] for file in files),
        "records": sum(file["records"] for file in files),
        "duplicate_records_within_files": sum(row["duplicate_records_within_file"] for row in duplicate_rows),
        "unparsed_timestamps": sum(file["unparsed_timestamps"] for file in files),
        "infinite_values": sum(row["infinite"] for row in statistics),
        "correlation_sample_records": len(sample),
        "timestamp_policy": timestamp_format or "original_cicids2017_capture_local_time",
        "labels": dict(labels),
        "files": files,
    }
    if path.is_file():
        with path.open("rb") as stream:
            summary["input_sha256"] = file_digest(stream, "sha256").hexdigest()

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        temporary = Path(scratch)
        pd.DataFrame(missing).to_csv(temporary / "missing_values.csv", index=False)
        pd.DataFrame(duplicate_rows).to_csv(temporary / "duplicate_summary.csv", index=False)
        feature_stats = pd.DataFrame(statistics, columns=[
            "source", "column", "invalid_numeric", "infinite", "finite", "negative", "zero",
            "min", "max", "mean", "constant",
        ])
        feature_stats.to_csv(temporary / "feature_statistics.csv", index=False)
        feature_stats[["source", "column", "infinite"]].to_csv(temporary / "infinite_values.csv", index=False)
        _write_plots(temporary, labels, hourly, sample.corr(min_periods=2))
        for file in temporary.iterdir():
            file.replace(output / file.name)
        manifest = temporary / "dataset_summary.json"
        manifest.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest.replace(output / manifest.name)
    return summary
