from datetime import datetime, timezone

import pytest

from src.ingestion.feature_mapper import (
    FEATURE_COLUMNS,
    map_flow_record,
)

from src.preprocessing.cleaner import clean_features


@pytest.fixture
def raw_row():

    row = {
        column: 1
        for column in FEATURE_COLUMNS
    }

    row.update({
        "Protocol": 6,
        "Bwd IAT Std": 250.0,
        "min_seg_size_forward": 32,
        "Init_Win_bytes_backward": 247,
    })

    return row


def make_record(
    row,
    profile="extended_window_v1",
):

    return map_flow_record(
        row,
        source_id="test",
        seq=1,
        event_time=None,
        received_at=datetime.now(timezone.utc),
        feature_profile=profile,
    )


def test_clean_extended_profile(raw_row):

    record = make_record(raw_row, "extended_v1")

    cleaned = clean_features(
        record,
        feature_profile="extended_v1",
    )

    assert cleaned["bwd_iat_std"] == 250.0
    assert cleaned["min_seg_size_forward"] == 32.0
    assert "init_win_bytes_backward" not in cleaned


def test_clean_extended_window_profile(raw_row):

    record = make_record(raw_row)

    cleaned = clean_features(
        record,
        feature_profile="extended_window_v1",
    )

    assert cleaned["init_win_bytes_backward"] == 247.0


@pytest.mark.parametrize("value", [
    -1,
    -100,
    float("nan"),
    float("inf"),
    float("-inf"),
    None,
])
def test_invalid_window_values_become_missing(
    raw_row,
    value,
):

    raw_row["Init_Win_bytes_backward"] = value

    record = make_record(raw_row)

    cleaned = clean_features(
        record,
        feature_profile="extended_window_v1",
    )

    assert cleaned["init_win_bytes_backward"] is None


def test_negative_segment_size_becomes_missing(raw_row):

    raw_row["min_seg_size_forward"] = -10

    record = make_record(raw_row)

    cleaned = clean_features(
        record,
        feature_profile="extended_window_v1",
    )

    assert cleaned["min_seg_size_forward"] is None


def test_zero_window_is_preserved(raw_row):

    raw_row["Init_Win_bytes_backward"] = 0

    record = make_record(raw_row)

    cleaned = clean_features(
        record,
        feature_profile="extended_window_v1",
    )

    assert cleaned["init_win_bytes_backward"] == 0.0


def test_non_numeric_extended_feature_rejected(raw_row):

    raw_row["Bwd IAT Std"] = "invalid"

    record = make_record(raw_row)

    with pytest.raises(ValueError, match="bwd_iat_std"):

        clean_features(
            record,
            feature_profile="extended_window_v1",
        )


def test_baseline_cleaner_ignores_extended_features(raw_row):

    record = make_record(raw_row)

    cleaned = clean_features(record)

    assert len(cleaned) == 10
    assert "bwd_iat_std" not in cleaned


def test_original_negative_validation_preserved(raw_row):

    raw_row["Flow Duration"] = -10

    record = make_record(raw_row)

    with pytest.raises(ValueError, match="negative duration_us"):

        clean_features(
            record,
            feature_profile="extended_window_v1",
        )