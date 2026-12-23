from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pytest

from src.ingestion.feature_mapper import (
    FEATURE_COLUMNS,
    map_flow_record,
)

from src.preprocessing.connection_history import (
    CONNECTION_HISTORY_FEATURE_NAMES,
)

from src.preprocessing.transformer import (
    FeatureTransformer,
    fit_preprocessing_records,
    data_dictionary_sha256,
)


PROFILE = "connection_history_v1"


def make_records():

    records = []

    for i in range(5):

        row = {
            column: i + 1
            for column in FEATURE_COLUMNS
        }

        row["Protocol"] = (
            6 if i % 2 == 0 else 17
        )

        record = map_flow_record(
            row,
            source_id="test",
            seq=i + 1,
            event_time=None,
            received_at=datetime.now(timezone.utc),
            feature_profile=PROFILE,
        )

        history = {
            name: (i + 1) * (j + 1)
            for j, name in enumerate(
                CONNECTION_HISTORY_FEATURE_NAMES
            )
        }

        record = replace(
            record,
            raw_features={
                **record.raw_features,
                **history,
            },
        )

        records.append(record)

    return records


def test_connection_history_input_dimension():

    records = make_records()

    artifact, rejected = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
        feature_profile=PROFILE,
    )

    assert not rejected

    transformer = FeatureTransformer(
        artifact
    )

    assert transformer.input_dim == 18

    for name in CONNECTION_HISTORY_FEATURE_NAMES:

        assert name in transformer.feature_names


def test_connection_history_batch_transform():

    records = make_records()

    artifact, _ = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
        feature_profile=PROFILE,
    )

    transformer = FeatureTransformer(
        artifact
    )

    matrix, valid, errors = (
        transformer.transform_batch_matrix(
            records
        )
    )

    assert not errors

    assert len(valid) == 5

    assert matrix.shape == (5, 18)

    assert np.isfinite(matrix).all()


def test_single_and_batch_consistency():

    records = make_records()

    artifact, _ = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
        feature_profile=PROFILE,
    )

    transformer = FeatureTransformer(
        artifact
    )

    matrix, _, errors = (
        transformer.transform_batch_matrix(
            records
        )
    )

    assert not errors

    for i, record in enumerate(records):

        vector = transformer.transform_record(
            record
        )

        np.testing.assert_allclose(
            vector.feature_values,
            matrix[i],
            atol=1e-6,
        )


def test_history_dictionary_hash_is_distinct():

    profiles = [
        "baseline",
        "extended_v1",
        "extended_window_v1",
        PROFILE,
    ]

    hashes = {
        data_dictionary_sha256(profile)
        for profile in profiles
    }

    assert len(hashes) == len(profiles)


def test_missing_history_feature_rejected():

    records = make_records()

    artifact, _ = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
        feature_profile=PROFILE,
    )

    transformer = FeatureTransformer(
        artifact
    )

    raw_features = dict(
        records[0].raw_features
    )

    del raw_features[
        CONNECTION_HISTORY_FEATURE_NAMES[0]
    ]

    invalid_record = replace(
        records[0],
        raw_features=raw_features,
    )

    with pytest.raises(
        ValueError,
        match="Missing connection history feature",
    ):

        transformer.transform_record(
            invalid_record
        )


def test_negative_history_feature_rejected():

    records = make_records()

    artifact, _ = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
        feature_profile=PROFILE,
    )

    transformer = FeatureTransformer(
        artifact
    )

    invalid_record = replace(
        records[0],
        raw_features={
            **records[0].raw_features,
            CONNECTION_HISTORY_FEATURE_NAMES[0]: -1,
        },
    )

    with pytest.raises(
        ValueError,
        match="Invalid connection history feature",
    ):

        transformer.transform_record(
            invalid_record
        )