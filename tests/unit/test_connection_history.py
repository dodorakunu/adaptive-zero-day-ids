import pandas as pd
import pytest

from src.preprocessing.connection_history import (
    MINUTE_US,
    CONNECTION_HISTORY_FEATURE_NAMES,
    compute_connection_history_features,
)


def make_frame(rows):

    frame = pd.DataFrame(
        rows,
        columns=[
            "minute",
            "source_ip",
            "destination_ip",
            "destination_port",
            "protocol",
        ],
    )

    frame["available_at_us"] = (
        frame.pop("minute") * MINUTE_US
    )

    return frame


def test_history_feature_count():

    frame = make_frame([
        (0, "A", "X", 22, 6),
        (1, "A", "X", 22, 6),
    ])

    result = compute_connection_history_features(
        frame
    )

    assert result.shape == (2, 6)

    assert tuple(result.columns) == (
        CONNECTION_HISTORY_FEATURE_NAMES
    )


def test_first_record_has_no_history():

    frame = make_frame([
        (0, "A", "X", 22, 6),
    ])

    result = compute_connection_history_features(
        frame
    )

    assert (result.iloc[0] == 0).all()


def test_current_minute_excluded():

    frame = make_frame([
        (0, "A", "X", 22, 6),
        (1, "A", "X", 22, 6),
        (1, "A", "X", 22, 6),
    ])

    result = compute_connection_history_features(
        frame
    )

    assert result["hist_src_5m_count"].tolist() == [
        0, 1, 1
    ]


def test_window_boundaries():

    frame = make_frame([
        (0, "A", "X", 22, 6),
        (1, "A", "X", 22, 6),
        (1, "A", "X", 22, 6),
        (5, "A", "X", 22, 6),
        (6, "A", "X", 22, 6),
        (16, "A", "X", 22, 6),
    ])

    result = compute_connection_history_features(
        frame
    )

    assert result["hist_src_5m_count"].tolist() == [
        0, 1, 1, 3, 3, 0
    ]

    assert result["hist_src_15m_count"].tolist() == [
        0, 1, 1, 3, 4, 4
    ]


def test_connection_groups_are_separate():

    frame = make_frame([
        (0, "A", "X", 22, 6),
        (1, "A", "Y", 22, 6),
        (2, "A", "X", 80, 6),
        (3, "B", "X", 22, 6),
        (4, "A", "X", 22, 6),
    ])

    result = compute_connection_history_features(
        frame
    )

    last = result.iloc[-1]

    assert last["hist_src_5m_count"] == 3

    assert last["hist_src_service_5m_count"] == 2

    assert last["hist_src_dst_service_5m_count"] == 1


def test_future_records_not_used():

    frame = make_frame([
        (10, "A", "X", 22, 6),
        (0, "A", "X", 22, 6),
        (2, "A", "X", 22, 6),
    ])

    result = compute_connection_history_features(
        frame
    )

    assert result["hist_src_5m_count"].tolist() == [
        0, 0, 1
    ]


def test_invalid_port_rejected():

    frame = make_frame([
        (0, "A", "X", 70000, 6),
    ])

    with pytest.raises(
        ValueError,
        match="Invalid history field",
    ):

        compute_connection_history_features(
            frame
        )


def test_missing_column_rejected():

    frame = make_frame([
        (0, "A", "X", 22, 6),
    ])

    frame = frame.drop(
        columns=["source_ip"]
    )

    with pytest.raises(
        ValueError,
        match="Missing connection history columns",
    ):

        compute_connection_history_features(
            frame
        )