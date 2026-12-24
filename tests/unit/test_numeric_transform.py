"""Tests for optional numeric preprocessing transformations."""

from datetime import datetime, timezone

import numpy as np
import pytest

from src.ingestion.feature_mapper import (
    FEATURE_COLUMNS,
    map_flow_record,
)

from src.preprocessing.transformer import (
    apply_numeric_transform,
    fit_preprocessing_records,
    FeatureTransformer,
)


def make_record(seq, value):
    row = {
        column: value
        for column in FEATURE_COLUMNS
    }

    row["Protocol"] = 6

    return map_flow_record(
        row,
        source_id="test",
        seq=seq,
        event_time=None,
        received_at=datetime.now(timezone.utc),
    )


def test_identity_preserves_values():
    values = np.array([0.0, 1.0, 10.0, 1000.0])

    result = apply_numeric_transform(values, "identity")

    np.testing.assert_array_equal(result, values)


def test_log1p_transformation():
    values = np.array([0.0, 1.0, 10.0, 1000.0])

    result = apply_numeric_transform(values, "log1p")

    np.testing.assert_allclose(
        result,
        np.log1p(values),
    )

    assert result[0] == 0.0


def test_log1p_preserves_missing_values():
    values = np.array([1.0, np.nan, 100.0])

    result = apply_numeric_transform(values, "log1p")

    assert np.isnan(result[1])


def test_log1p_rejects_negative_values():
    with pytest.raises(ValueError):
        apply_numeric_transform(
            np.array([-1.0, 10.0]),
            "log1p",
        )


def test_rejects_unknown_transformation():
    with pytest.raises(ValueError):
        apply_numeric_transform(
            np.array([1.0, 10.0]),
            "invalid",
        )


def test_log1p_artifact_and_scaling():
    records = [
        make_record(1, 1.0),
        make_record(2, 3.0),
        make_record(3, 15.0),
    ]

    artifact, rejected = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
    )

    assert not rejected
    assert artifact["numeric_transform"] == "log1p"

    expected = np.log1p([1.0, 3.0, 15.0])

    stats = artifact["numeric_parameters"]["duration_us"]

    assert stats["mean"] == pytest.approx(expected.mean())
    assert stats["median"] == pytest.approx(np.median(expected))
    assert stats["scale"] == pytest.approx(expected.std())

    transformer = FeatureTransformer(artifact)

    matrix, valid_records, errors = (
        transformer.transform_batch_matrix(records)
    )

    assert len(valid_records) == 3
    assert not errors

    expected_scaled = (
        expected - expected.mean()
    ) / expected.std()

    np.testing.assert_allclose(
        matrix[:, 0],
        expected_scaled,
        atol=1e-6,
    )


def test_batch_and_single_record_consistency():
    records = [
        make_record(1, 1.0),
        make_record(2, 3.0),
        make_record(3, 15.0),
    ]

    artifact, _ = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
    )

    transformer = FeatureTransformer(artifact)

    matrix, _, errors = (
        transformer.transform_batch_matrix(records)
    )

    assert not errors

    for index, record in enumerate(records):
        vector = transformer.transform_record(record)

        np.testing.assert_allclose(
            matrix[index],
            vector.feature_values,
            atol=1e-6,
        )


def test_backward_compatibility_and_versioning():
    records = [
        make_record(1, 1.0),
        make_record(2, 3.0),
        make_record(3, 15.0),
    ]

    baseline, _ = fit_preprocessing_records(records)

    identity, _ = fit_preprocessing_records(
        records,
        numeric_transform="identity",
    )

    log1p, _ = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
    )

    assert baseline == identity

    assert "numeric_transform" not in baseline

    assert FeatureTransformer(baseline).numeric_transform == "identity"

    assert baseline["preprocessing_id"] != log1p["preprocessing_id"]


def test_rejects_invalid_artifact_transform():
    records = [
        make_record(1, 1.0),
        make_record(2, 3.0),
        make_record(3, 15.0),
    ]

    artifact, _ = fit_preprocessing_records(records)

    artifact["numeric_transform"] = "invalid"

    with pytest.raises(ValueError):
        FeatureTransformer(artifact)