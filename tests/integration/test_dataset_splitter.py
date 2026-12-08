import csv
import hashlib
import json
from datetime import datetime, timedelta

import pandas as pd

from src.evaluation.dataset_splitter import SPLITS, create_temporal_split


def test_chronological_split_purges_boundary_sessions_and_separates_labels(tmp_path):
    source = tmp_path / "flows.csv"
    monday = datetime(2017, 7, 3, 9)
    rows = []
    for index in range(20):
        time = (monday + timedelta(minutes=index * 5)).strftime("%d/%m/%Y %H:%M:%S")
        rows.append([time, "192.0.2.1", 1024 + index, "192.0.2.2", 443, 6, 0, "BENIGN"])

    # A bidirectional session reaches the first cut, and a single flow reaches the second.
    rows[9][-2] = 300_000_000
    rows[10][1:5] = ["192.0.2.2", 443, "192.0.2.1", 1033]
    rows[12][-2] = 301_000_000
    for day, label in [(4, "BENIGN"), (5, "BENIGN"), (6, "Missing from model"), (7, "Test only")]:
        rows.append([f"{day}/7/2017 9:00", "192.0.2.1", 1024, "192.0.2.2", 443, 6, 1, label])
    # A repeated flow one day later is a different session, but an exact duplicate is grouped.
    rows.extend([rows[20].copy(), ["3/7/2017 10:10:30", "192.0.2.1", 1050, "192.0.2.2", 443, 6, -1, "BENIGN"]])
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "Timestamp", "Source IP", "Source Port", "Destination IP", "Destination Port",
            "Protocol", "Flow Duration", "Label",
        ])
        writer.writerows(reversed(rows))

    output = tmp_path / "manifests"
    report = create_temporal_split(source, output)
    assignments = pd.read_csv(output / "split_assignments.csv.gz", parse_dates=["event_time"])
    labels = pd.read_csv(output / "evaluation_labels.csv.gz")
    excluded = pd.read_csv(output / "split_exclusions.csv.gz")

    assert tuple(report["splits"]) == SPLITS
    assert assignments["event_time"].is_monotonic_increasing
    assert assignments.groupby("session_id")["split"].nunique().max() == 1
    assert assignments["record_id"].tolist() == labels["record_id"].tolist()
    assert "label" not in assignments
    assert excluded["reason"].value_counts().to_dict() == {"session_crosses_boundary": 3, "negative_duration": 1}
    assert report["boundary_sessions_excluded"] == 2
    assert len(assignments) + len(excluded) == len(rows)
    assert assignments["record_id"].is_unique
    assert not set(assignments["record_id"]).intersection(excluded["record_id"])
    tuesday = assignments.loc[assignments["split"] == "reference_validation"]
    assert len(tuesday) == 2 and tuesday["session_id"].nunique() == 1
    assert report["splits"]["normal_training"]["window_end_exclusive"] == "2017-07-03T09:50:00"
    assert json.loads((output / "split_manifest.json").read_text(encoding="utf-8")) == report
    for name, digest in report["output_sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
