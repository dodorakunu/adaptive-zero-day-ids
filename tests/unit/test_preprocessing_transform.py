from datetime import datetime, timezone

import numpy as np
import pytest

from src.ingestion.feature_mapper import FEATURE_COLUMNS, map_flow_record
from src.preprocessing.transformer import (
    FeatureTransformer,
    data_dictionary_sha256,
    fit_preprocessing_records,
)


def _record(seq: int, **overrides):
    row = {
        "Protocol": "6",
        "Flow Duration": str(10 * seq),
        "Total Fwd Packets": str(seq),
        "Total Backward Packets": str(seq + 1),
        "Total Length of Fwd Packets": str(100 * seq),
        "Total Length of Bwd Packets": str(50 * seq),
        "Flow Packets/s": str(2.0 * seq),
        "Flow Bytes/s": str(20.0 * seq),
        "Packet Length Mean": str(40.0 + seq),
        "Flow IAT Mean": str(5.0 * seq),
    }
    row.update(overrides)
    return map_flow_record(
        row,
        source_id="Monday.csv",
        seq=seq,
        event_time=None,
        received_at=datetime(2026, 12, 14, tzinfo=timezone.utc),
    )


def test_fits_categorical_mapping_reference_median_and_transforms_to_float32():
    train = [
        _record(1, Protocol="6"),
        _record(2, Protocol="17"),
        _record(3, Protocol="6"),
    ]
    artifact, rejected = fit_preprocessing_records(train)
    assert not rejected
    assert artifact["dictionary_sha256"] == data_dictionary_sha256()
    assert artifact["categorical_parameters"]["protocol"]["categories"] == ["TCP", "UDP", "UNKNOWN"]
    assert artifact["feature_groups"]["protocol"] == ["protocol=TCP", "protocol=UDP", "protocol=UNKNOWN"]

    transformer = FeatureTransformer(artifact)
    assert transformer.input_dim == len(artifact["feature_order"])
    assert transformer.reference_vector.dtype == np.float32
    assert len(transformer.reference_vector) == transformer.input_dim

    # Unseen ICMP protocol must map to the dedicated UNKNOWN bucket (SDD 4.1.1)
    unseen = _record(4, Protocol="1", **{"Flow Bytes/s": "Infinity"})
    vec = transformer.transform_record(unseen)
    assert vec.record_id == "Monday.csv:4"
    assert vec.preprocessing_id == transformer.preprocessing_id
    assert vec.feature_names == transformer.feature_names
    assert vec.feature_values.dtype == np.float32
    assert np.isfinite(vec.feature_values).all()
    assert vec.feature_values[-3:].tolist() == [0.0, 0.0, 1.0]


def test_transform_records_isolates_invalid_records_and_matches_batch_matrix():
    train = [_record(1, Protocol="6"), _record(2, Protocol="17"), _record(3, Protocol="6")]
    artifact, _ = fit_preprocessing_records(train)
    transformer = FeatureTransformer(artifact)

    valid_1 = _record(10, Protocol="6")
    invalid = _record(11, **{"Flow Duration": -5})
    valid_2 = _record(12, Protocol="17")

    vectors, errors = transformer.transform_records([valid_1, invalid, valid_2])
    assert [v.record_id for v in vectors] == ["Monday.csv:10", "Monday.csv:12"]
    assert len(errors) == 1
    assert errors[0]["record_id"] == "Monday.csv:11"

    matrix, kept, batch_errors = transformer.transform_batch_matrix([valid_1, invalid, valid_2])
    assert [r.record_id for r in kept] == ["Monday.csv:10", "Monday.csv:12"]
    assert len(batch_errors) == 1
    assert matrix.dtype == np.float32
    assert np.allclose(matrix[0], vectors[0].feature_values)
    assert np.allclose(matrix[1], vectors[1].feature_values)


def test_transformer_rejects_tampered_dictionary_hash():
    train = [_record(1), _record(2)]
    artifact, _ = fit_preprocessing_records(train)
    artifact["dictionary_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        FeatureTransformer(artifact)
