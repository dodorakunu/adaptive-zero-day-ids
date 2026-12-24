"""Integration tests for optional feature engineering profiles."""

from datetime import datetime, timezone

import numpy as np
import pytest

from src.ingestion.feature_mapper import map_flow_record
from src.preprocessing.derived_features import DERIVED_FEATURE_NAMES

from src.preprocessing.transformer import (
    FeatureTransformer,
    fit_preprocessing_records,
)

from dataclasses import replace

from src.preprocessing.temporal_features import (
    TEMPORAL_FEATURE_NAMES,
)

def make_record(seq, protocol, fwd, bwd, fwd_bytes, bwd_bytes):

    row = {
        "Protocol": protocol,
        "Flow Duration": seq * 1000,
        "Total Fwd Packets": fwd,
        "Total Backward Packets": bwd,
        "Total Length of Fwd Packets": fwd_bytes,
        "Total Length of Bwd Packets": bwd_bytes,
        "Flow Packets/s": seq * 50,
        "Flow Bytes/s": seq * 1000,
        "Packet Length Mean": seq * 20,
        "Flow IAT Mean": seq * 100,
    }

    return map_flow_record(
        row,
        source_id="test",
        seq=seq,
        event_time=None,
        received_at=datetime.now(timezone.utc),
    )


@pytest.fixture
def records():

    return [
        make_record(1, 6, 10, 5, 100, 150),
        make_record(2, 17, 20, 20, 400, 300),
        make_record(3, 6, 40, 10, 1200, 200),
    ]


def test_baseline_profile(records):

    artifact, rejected = fit_preprocessing_records(
        records,
        feature_profile="baseline",
    )

    transformer = FeatureTransformer(artifact)

    assert not rejected
    assert transformer.feature_profile == "baseline"
    assert transformer.input_dim == 12


def test_directional_profile(records):

    artifact, rejected = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
        feature_profile="directional_v1",
    )

    transformer = FeatureTransformer(artifact)

    assert not rejected
    assert artifact["feature_profile"] == "directional_v1"
    assert transformer.input_dim == 16

    for name in DERIVED_FEATURE_NAMES:
        assert name in transformer.feature_names


def test_directional_batch_consistency(records):

    artifact, _ = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
        feature_profile="directional_v1",
    )

    transformer = FeatureTransformer(artifact)

    matrix, valid, errors = (
        transformer.transform_batch_matrix(records)
    )

    assert len(valid) == len(records)
    assert not errors
    assert matrix.shape == (3, 16)

    for index, record in enumerate(records):

        vector = transformer.transform_record(record)

        np.testing.assert_allclose(
            matrix[index],
            vector.feature_values,
            atol=1e-6,
        )


def test_derived_feature_statistics(records):

    artifact, _ = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
        feature_profile="directional_v1",
    )

    expected = np.log1p([
        5 / 15,
        20 / 40,
        10 / 50,
    ])

    stats = artifact["numeric_parameters"][
        "bwd_packet_fraction"
    ]

    assert stats["mean"] == pytest.approx(expected.mean())
    assert stats["median"] == pytest.approx(np.median(expected))
    assert stats["scale"] == pytest.approx(expected.std())


def test_missing_derived_feature_imputation(records):

    artifact, _ = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
        feature_profile="directional_v1",
    )

    transformer = FeatureTransformer(artifact)

    record = make_record(
        4, 6, 10, 0, 100, 0
    )

    vector = transformer.transform_record(record)

    position = transformer.feature_names.index(
        "bwd_mean_packet_size"
    )

    stats = artifact["numeric_parameters"][
        "bwd_mean_packet_size"
    ]

    expected = (
        stats["median"] - stats["mean"]
    ) / stats["scale"]

    assert vector.feature_values[position] == pytest.approx(
        expected,
        abs=1e-6,
    )


def test_profile_versioning(records):

    baseline, _ = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
    )

    directional, _ = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
        feature_profile="directional_v1",
    )

    assert (
        baseline["preprocessing_id"]
        != directional["preprocessing_id"]
    )


def test_invalid_profile(records):

    with pytest.raises(ValueError):
        fit_preprocessing_records(
            records,
            feature_profile="invalid",
        )


def test_invalid_artifact_profile(records):

    artifact, _ = fit_preprocessing_records(records)

    artifact["feature_profile"] = "invalid"

    with pytest.raises(ValueError):
        FeatureTransformer(artifact)

@pytest.fixture
def temporal_records(records):

    return [
        replace(
            record,
            raw_features={
                **record.raw_features,
                **{
                    name: float(index + feature_index)
                    for feature_index, name
                    in enumerate(TEMPORAL_FEATURE_NAMES)
                },
            },
        )
        for index, record in enumerate(records, start=1)
    ]


def test_temporal_profile(temporal_records):

    artifact, rejected = fit_preprocessing_records(
        temporal_records,
        numeric_transform="log1p",
        feature_profile="temporal_v1",
    )

    transformer = FeatureTransformer(artifact)

    assert not rejected
    assert transformer.feature_profile == "temporal_v1"
    assert transformer.input_dim == 22

    for name in TEMPORAL_FEATURE_NAMES:
        assert name in transformer.feature_names


def test_temporal_batch_consistency(temporal_records):

    artifact, _ = fit_preprocessing_records(
        temporal_records,
        numeric_transform="log1p",
        feature_profile="temporal_v1",
    )

    transformer = FeatureTransformer(artifact)

    matrix, valid, errors = (
        transformer.transform_batch_matrix(
            temporal_records
        )
    )

    assert not errors
    assert len(valid) == 3
    assert matrix.shape == (3, 22)

    for index, record in enumerate(temporal_records):

        vector = transformer.transform_record(record)

        np.testing.assert_allclose(
            matrix[index],
            vector.feature_values,
            atol=1e-6,
        )


def test_temporal_profile_rejects_missing_features(
    records,
    temporal_records,
):

    artifact, _ = fit_preprocessing_records(
        temporal_records,
        feature_profile="temporal_v1",
    )

    transformer = FeatureTransformer(artifact)

    with pytest.raises(ValueError):
        transformer.transform_record(records[0])

    matrix, valid, errors = (
        transformer.transform_batch_matrix(records)
    )

    assert len(matrix) == 0
    assert not valid
    assert len(errors) == len(records)