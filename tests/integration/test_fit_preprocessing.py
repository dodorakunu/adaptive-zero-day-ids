import json
from hashlib import sha256
from math import sqrt

import pandas as pd
import pytest

from src.ingestion.feature_mapper import FEATURE_COLUMNS
from src.preprocessing.fit import fit_training_artifact


def _write_split(tmp_path, attack_in_training=False):
    dataset = tmp_path / "flows.csv"
    source = dataset.name
    # Row 4 repeats row 1, row 5 has an impossible packet count, and row 6 is held out.
    rows = [
        [6, 10, 1, 2, 5, 1, 1, 2, 1, None, "BENIGN"],
        [6, 20, 3, 2, 5, 2, 2, None, 2, None, "BENIGN"],
        [6, 30, 5, 2, 5, 3, 3, 6, 3, None, "BENIGN"],
        [6, 10, 1, 2, 5, 1, 1, 2, 1, None, "BENIGN"],
        [6, 40, 7, -1, 5, 1, 1, 2, 1, None, "BENIGN"],
        [6, 999, 9, 2, 5, 9, 9, 999, 9, None, "ATTACK"],
    ]
    pd.DataFrame(rows, columns=[*FEATURE_COLUMNS, "Label"]).to_csv(dataset, index=False)
    splits = tmp_path / "splits"
    splits.mkdir()
    assignments = splits / "split_assignments.csv.gz"
    split = "normal_training"
    names = [split] * 5 + [split if attack_in_training else "final_test"]
    pd.DataFrame({"source": source, "source_row": range(1, 7), "split": names}).to_csv(assignments, index=False)
    manifest = {
        "schema_version": 1,
        "input_sha256": sha256(dataset.read_bytes()).hexdigest(),
        "output_sha256": {assignments.name: sha256(assignments.read_bytes()).hexdigest()},
        "splits": {split: {"records": names.count(split)}},
    }
    (splits / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return dataset, splits


def test_fits_on_cleaned_normal_training_rows_and_drops_unusable_features(tmp_path):
    dataset, splits = _write_split(tmp_path)
    output = tmp_path / "parameters"
    artifact = fit_training_artifact(dataset, splits, output)

    assert artifact["fit_split"] == "normal_training"
    assert artifact["training_rows"] == {
        "assigned": 5, "duplicate_rows": 1, "rejected_rows": 1,
        "rejections_by_reason": {"negative bwd_packets": 1}, "used": 3,
    }
    rate = artifact["numeric_parameters"]["byte_rate"]
    assert rate["median"] == 4
    assert rate["mean"] == 4
    assert rate["missing_before_imputation"] == 1
    assert rate["scale"] == pytest.approx(sqrt(8 / 3))
    assert artifact["numeric_parameters"]["duration_us"]["median"] == 20
    assert artifact["dropped_numeric_features"]["fwd_bytes"]["reason"] == "zero_variance"
    assert artifact["dropped_numeric_features"]["flow_iat_mean"]["reason"] == "all_missing"
    assert json.loads((output / "numeric_parameters.json").read_text(encoding="utf-8")) == artifact


def test_rejects_non_normal_training_assignments(tmp_path):
    dataset, splits = _write_split(tmp_path, attack_in_training=True)
    with pytest.raises(ValueError, match="without the BENIGN label"):
        fit_training_artifact(dataset, splits, tmp_path / "parameters")
