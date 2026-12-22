"""Causal rolling-window features for network traffic."""

import numpy as np
import pandas as pd

from src.ingestion.timestamps import (
    MINUTE_TIMESTAMP,
    parse_capture_time,
)   

DEFAULT_WINDOW_SIZE = 200

TEMPORAL_BASE_FEATURES = (
    "duration_us",
    "packet_rate",
    "byte_rate",
    "mean_pkt_len",
    "flow_iat_mean",
)

TEMPORAL_FEATURE_NAMES = tuple(
    f"window_{name}_{statistic}"
    for name in TEMPORAL_BASE_FEATURES
    for statistic in ("mean", "std")
)


def compute_causal_window_features(
    frame: pd.DataFrame,
    window_size: int = DEFAULT_WINDOW_SIZE,
) -> pd.DataFrame:

    """Compute statistics using strictly earlier available records."""

    if window_size <= 0:
        raise ValueError("Window size must be positive")

    required = {
        "available_at_us",
        *TEMPORAL_BASE_FEATURES,
    }

    missing = required.difference(frame.columns)

    if missing:
        raise ValueError(
            f"Missing temporal columns: {sorted(missing)}"
        )

    if not frame.index.is_unique:
        raise ValueError(
            "Record identifiers must be unique"
        )

    if frame["available_at_us"].isna().any():
        raise ValueError("Missing availability timestamps")

    if not pd.api.types.is_integer_dtype(
        frame["available_at_us"]
    ):
        raise ValueError(
            "Availability timestamps must be integer microseconds"
        )

    ordered = frame.sort_values(
        "available_at_us",
        kind="stable",
    )

    times = ordered[
        "available_at_us"
    ].to_numpy(dtype=np.int64)

    # Find the number of records with strictly earlier
    # availability times.
    past_end = np.searchsorted(
        times,
        times,
        side="left",
    )

    has_history = past_end > 0

    results = pd.DataFrame(index=ordered.index)

    for name in TEMPORAL_BASE_FEATURES:

        values = ordered[name].astype(float)

        if np.isinf(values).any():
            raise ValueError(
                f"Infinite values in temporal feature: {name}"
            )

        if (values < 0).any():
            raise ValueError(
                f"Negative values in temporal feature: {name}"
            )

        rolling = values.rolling(
            window=window_size,
            min_periods=1,
        )

        mean_values = rolling.mean().to_numpy()

        std_values = rolling.std(
            ddof=0
        ).to_numpy()

        previous_means = np.full(
            len(ordered),
            np.nan,
        )

        previous_stds = np.full(
            len(ordered),
            np.nan,
        )

        previous_means[has_history] = mean_values[
            past_end[has_history] - 1
        ]

        previous_stds[has_history] = std_values[
            past_end[has_history] - 1
        ]

        results[f"window_{name}_mean"] = previous_means

        results[f"window_{name}_std"] = previous_stds

    return results.reindex(frame.index)

def compute_availability_us(
    raw_timestamps: pd.Series,
    durations_us: pd.Series,
) -> pd.Series:

    """Compute conservative flow availability timestamps."""

    if not raw_timestamps.index.equals(durations_us.index):
        raise ValueError("Timestamp-duration index mismatch")

    timestamps = parse_capture_time(raw_timestamps)

    if timestamps.isna().any():
        raise ValueError("Invalid capture timestamp")

    durations = pd.to_numeric(
        durations_us,
        errors="coerce",
    ).to_numpy(dtype=np.float64)

    if (
        not np.isfinite(durations).all()
        or np.any(durations < 0)
        or np.any(durations >= np.iinfo(np.int64).max // 2)
    ):
        raise ValueError("Invalid flow duration")

    start_us = (
        timestamps
        .astype("datetime64[us]")
        .astype("int64")
        .to_numpy()
    )

    raw = raw_timestamps.astype("string").str.strip()

    minute_precision = raw.str.fullmatch(
        MINUTE_TIMESTAMP
    ).fillna(False)

    precision_us = np.where(
        minute_precision,
        60_000_000,
        1_000_000,
    )

    adjustment = (
        np.ceil(durations).astype(np.int64)
        + precision_us
        - 1
    )

    if np.any(start_us > np.iinfo(np.int64).max - adjustment):
        raise ValueError("Availability timestamp overflow")

    available_at = start_us + adjustment

    return pd.Series(
        available_at,
        index=raw_timestamps.index,
        name="available_at_us",
    )