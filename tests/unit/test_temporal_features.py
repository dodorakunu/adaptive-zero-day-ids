"""Unit tests for causal temporal traffic features."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.temporal_features import (
    TEMPORAL_BASE_FEATURES,
    TEMPORAL_FEATURE_NAMES,
    compute_availability_us,
    compute_causal_window_features,
)


def make_frame(times, values):

    return pd.DataFrame({
        "available_at_us": times,
        **{
            name: values
            for name in TEMPORAL_BASE_FEATURES
        },
    })


def test_second_precision_availability():

    result = compute_availability_us(
        pd.Series(["03/07/2017 09:00:00"]),
        pd.Series([2_000_000]),
    )

    expected = pd.Timestamp(
        "2017-07-03 09:00:02.999999"
    ).value // 1000

    assert result.iloc[0] == expected


def test_minute_precision_availability():

    result = compute_availability_us(
        pd.Series(["03/07/2017 1:30"]),
        pd.Series([2_000_000]),
    )

    expected = pd.Timestamp(
        "2017-07-03 13:31:01.999999"
    ).value // 1000

    assert result.iloc[0] == expected


@pytest.mark.parametrize(
    "timestamp,duration",
    [
        ("invalid", 1000),
        ("03/07/2017 09:00:00", -1),
        ("03/07/2017 09:00:00", float("inf")),
        ("03/07/2017 09:00:00", float("nan")),
    ],
)
def test_invalid_availability_inputs(timestamp, duration):

    with pytest.raises(ValueError):

        compute_availability_us(
            pd.Series([timestamp]),
            pd.Series([duration]),
        )


def test_empty_history():

    frame = make_frame(
        [10],
        [100],
    )

    result = compute_causal_window_features(frame)

    assert result.iloc[0].isna().all()


def test_causal_mean_and_std():

    frame = make_frame(
        [10, 20, 30, 40],
        [10, 20, 30, 40],
    )

    result = compute_causal_window_features(
        frame,
        window_size=2,
    )

    assert result.loc[3, "window_duration_us_mean"] == 25

    assert result.loc[3, "window_duration_us_std"] == 5


def test_equal_timestamps_do_not_leak():

    frame = make_frame(
        [10, 20, 20, 30],
        [10, 20, 100, 40],
    )

    result = compute_causal_window_features(
        frame,
        window_size=2,
    )

    # Both records at time 20 can only use
    # the earlier record at time 10.
    assert result.loc[1, "window_duration_us_mean"] == 10

    assert result.loc[2, "window_duration_us_mean"] == 10

    assert result.loc[3, "window_duration_us_mean"] == 60


def test_future_records_do_not_change_past():

    frame = make_frame(
        [10, 20, 30],
        [1, 2, 3],
    )

    original = compute_causal_window_features(frame)

    frame.loc[2, list(TEMPORAL_BASE_FEATURES)] = 100000

    modified = compute_causal_window_features(frame)

    pd.testing.assert_frame_equal(
        original,
        modified,
    )


def test_original_record_order_preserved():

    frame = make_frame(
        [30, 10, 20],
        [30, 10, 20],
    )

    result = compute_causal_window_features(
        frame,
        window_size=2,
    )

    assert result.index.equals(frame.index)

    assert result.loc[0, "window_duration_us_mean"] == 15

    assert np.isnan(
        result.loc[1, "window_duration_us_mean"]
    )


def test_temporal_feature_count():

    frame = make_frame(
        [10, 20, 30],
        [1, 2, 3],
    )

    result = compute_causal_window_features(frame)

    assert result.shape == (3, 10)

    assert tuple(result.columns) == TEMPORAL_FEATURE_NAMES


def test_invalid_window_size():

    frame = make_frame(
        [10, 20],
        [1, 2],
    )

    with pytest.raises(ValueError):

        compute_causal_window_features(
            frame,
            window_size=0,
        )