from datetime import datetime, timezone

import numpy as np
import pytest

from src.ingestion.feature_mapper import (
    FEATURE_COLUMNS,
    map_flow_record,
)

from src.preprocessing.transformer import (
    FeatureTransformer,
    fit_preprocessing_records,
    data_dictionary_sha256,
)


def make_records(profile):

    records = []

    for i in range(5):

        row = {
            column: i + 1
            for column in FEATURE_COLUMNS
        }

        row.update({
            "Protocol": 6 if i % 2 == 0 else 17,
            "Bwd IAT Std": 100.0 + i * 50,
            "min_seg_size_forward": 20 + i * 4,
            "Init_Win_bytes_backward": (
                -1 if i == 0 else 240 + i
            ),
        })

        records.append(
            map_flow_record(
                row,
                source_id="test",
                seq=i + 1,
                event_time=None,
                received_at=datetime.now(timezone.utc),
                feature_profile=profile,
            )
        )

    return records


@pytest.mark.parametrize(
    "profile, expected_dim",
    [
        ("baseline", 12),
        ("extended_v1", 14),
        ("extended_window_v1", 15),
    ],
)
def test_feature_dimensions(profile, expected_dim):

    records = make_records(profile)

    artifact, rejected = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
        feature_profile=profile,
    )

    assert not rejected

    transformer = FeatureTransformer(artifact)

    matrix, valid, errors = (
        transformer.transform_batch_matrix(records)
    )

    assert not errors
    assert len(valid) == len(records)
    assert transformer.input_dim == expected_dim
    assert matrix.shape == (5, expected_dim)
    assert np.isfinite(matrix).all()


def test_legacy_dictionary_hash_preserved():

    baseline = data_dictionary_sha256("baseline")

    assert baseline == data_dictionary_sha256(
        "directional_v1"
    )

    assert baseline == data_dictionary_sha256(
        "temporal_v1"
    )


def test_extended_dictionary_hashes_are_distinct():

    hashes = {
        data_dictionary_sha256("baseline"),
        data_dictionary_sha256("extended_v1"),
        data_dictionary_sha256("extended_window_v1"),
    }

    assert len(hashes) == 3


def test_missing_window_is_imputed():

    records = make_records("extended_window_v1")

    artifact, rejected = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
        feature_profile="extended_window_v1",
    )

    assert not rejected

    stats = artifact["numeric_parameters"][
        "init_win_bytes_backward"
    ]

    assert stats["missing_before_imputation"] == 1

    transformer = FeatureTransformer(artifact)

    vector = transformer.transform_record(records[0])

    index = transformer.feature_names.index(
        "init_win_bytes_backward"
    )

    expected = (
        stats["median"] - stats["mean"]
    ) / stats["scale"]

    assert vector.feature_values[index] == pytest.approx(
        expected,
        abs=1e-6,
    )


def test_single_and_batch_transform_match():

    records = make_records("extended_window_v1")

    artifact, _ = fit_preprocessing_records(
        records,
        numeric_transform="log1p",
        feature_profile="extended_window_v1",
    )

    transformer = FeatureTransformer(artifact)

    matrix, _, errors = (
        transformer.transform_batch_matrix(records)
    )

    assert not errors

    for i, record in enumerate(records):

        vector = transformer.transform_record(record)

        np.testing.assert_allclose(
            vector.feature_values,
            matrix[i],
            atol=1e-6,
        )