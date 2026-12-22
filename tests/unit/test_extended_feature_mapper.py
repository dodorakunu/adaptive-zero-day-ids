from datetime import datetime, timezone

import pytest

from src.ingestion.feature_mapper import (
    FEATURE_COLUMNS,
    feature_columns_for_profile,
    map_flow_record,
)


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


def make_record(row, profile="baseline"):
    return map_flow_record(
        row,
        source_id="test",
        seq=1,
        event_time=None,
        received_at=datetime.now(timezone.utc),
        feature_profile=profile,
    )


@pytest.mark.parametrize(
    "profile",
    ["baseline", "directional_v1", "temporal_v1"],
)
def test_existing_profiles_unchanged(profile):
    assert (
        feature_columns_for_profile(profile)
        == FEATURE_COLUMNS
    )


def test_baseline_ignores_extended_features(raw_row):
    record = make_record(raw_row)

    assert len(record.raw_features) == 10
    assert "bwd_iat_std" not in record.raw_features
    assert "init_win_bytes_backward" not in record.raw_features


def test_extended_profile(raw_row):
    record = make_record(raw_row, "extended_v1")

    assert len(record.raw_features) == 12
    assert record.raw_features["bwd_iat_std"] == 250.0
    assert record.raw_features["min_seg_size_forward"] == 32
    assert "init_win_bytes_backward" not in record.raw_features


def test_extended_window_profile(raw_row):
    record = make_record(
        raw_row,
        "extended_window_v1",
    )

    assert len(record.raw_features) == 13

    assert (
        record.raw_features["init_win_bytes_backward"]
        == 247
    )


def test_missing_extended_feature(raw_row):
    del raw_row["Bwd IAT Std"]

    with pytest.raises(ValueError, match="Bwd IAT Std"):
        make_record(raw_row, "extended_v1")


def test_missing_window_feature(raw_row):
    del raw_row["Init_Win_bytes_backward"]

    with pytest.raises(
        ValueError,
        match="Init_Win_bytes_backward",
    ):
        make_record(raw_row, "extended_window_v1")


def test_negative_window_value_preserved(raw_row):
    raw_row["Init_Win_bytes_backward"] = -1

    record = make_record(
        raw_row,
        "extended_window_v1",
    )

    assert (
        record.raw_features["init_win_bytes_backward"]
        == -1
    )


def test_invalid_profile():
    with pytest.raises(
        ValueError,
        match="Unsupported feature profile",
    ):
        feature_columns_for_profile("invalid_profile")