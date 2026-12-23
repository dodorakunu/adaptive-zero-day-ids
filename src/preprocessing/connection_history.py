"""Causal connection-history features using completed minute buckets."""

import numpy as np
import pandas as pd


MINUTE_US = 60_000_000

WINDOW_MINUTES = (5, 15)

HISTORY_GROUPS = {
    "src": (
        "source_ip",
    ),
    "src_service": (
        "source_ip",
        "destination_port",
        "protocol",
    ),
    "src_dst_service": (
        "source_ip",
        "destination_ip",
        "destination_port",
        "protocol",
    ),
}

CONNECTION_HISTORY_FEATURE_NAMES = tuple(
    f"hist_{group}_{window}m_count"
    for group in HISTORY_GROUPS
    for window in WINDOW_MINUTES
)

REQUIRED_COLUMNS = {
    "available_at_us",
    "source_ip",
    "destination_ip",
    "destination_port",
    "protocol",
}


def _validate_frame(frame: pd.DataFrame) -> None:
    """Validate the connection-history input."""

    missing = REQUIRED_COLUMNS.difference(
        frame.columns
    )

    if missing:
        raise ValueError(
            f"Missing connection history columns: {sorted(missing)}"
        )

    if not frame.index.is_unique:
        raise ValueError(
            "Record identifiers must be unique"
        )

    if frame[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError(
            "Missing connection history values"
        )

    if not pd.api.types.is_integer_dtype(
        frame["available_at_us"]
    ):
        raise ValueError(
            "Availability timestamps must be integer microseconds"
        )

    for column in ("source_ip", "destination_ip"):

        values = (
            frame[column]
            .astype("string")
            .str.strip()
        )

        if values.eq("").any():
            raise ValueError(
                f"Empty IP address: {column}"
            )

    for column, maximum in (
        ("destination_port", 65535),
        ("protocol", 255),
    ):

        values = pd.to_numeric(
            frame[column],
            errors="coerce",
        ).to_numpy(dtype=np.float64)

        if (
            not np.isfinite(values).all()
            or np.any(values != np.floor(values))
            or np.any(values < 0)
            or np.any(values > maximum)
        ):
            raise ValueError(
                f"Invalid history field: {column}"
            )


def _compute_group_counts(
    frame: pd.DataFrame,
    group_name: str,
    keys: tuple[str, ...],
) -> pd.DataFrame:
    """Count previous completed flows within each time window."""

    group_columns = [
        *keys,
        "_minute",
    ]

    buckets = (
        frame.groupby(
            group_columns,
            sort=False,
        )
        .size()
        .rename("_count")
        .reset_index()
        .sort_values(
            group_columns,
            kind="stable",
        )
        .reset_index(drop=True)
    )

    minutes = buckets["_minute"].to_numpy(
        dtype=np.int64
    )

    counts = buckets["_count"].to_numpy(
        dtype=np.int64
    )

    feature_arrays = {
        window: np.zeros(
            len(buckets),
            dtype=np.int64,
        )
        for window in WINDOW_MINUTES
    }

    groups = buckets.groupby(
        list(keys),
        sort=False,
    ).indices

    for positions in groups.values():

        group_minutes = minutes[positions]

        group_counts = counts[positions]

        cumulative = np.concatenate([
            np.zeros(1, dtype=np.int64),
            np.cumsum(
                group_counts,
                dtype=np.int64,
            ),
        ])

        # Exclude all records from the current minute.
        right = np.arange(
            len(positions),
            dtype=np.int64,
        )

        for window in WINDOW_MINUTES:

            left = np.searchsorted(
                group_minutes,
                group_minutes - window,
                side="left",
            )

            feature_arrays[window][positions] = (
                cumulative[right]
                - cumulative[left]
            )

    feature_names = []

    for window in WINDOW_MINUTES:

        name = (
            f"hist_{group_name}_{window}m_count"
        )

        buckets[name] = feature_arrays[window]

        feature_names.append(name)

    merged = frame[
        [*group_columns, "_position"]
    ].merge(
        buckets[
            [*group_columns, *feature_names]
        ],
        on=group_columns,
        how="left",
        sort=False,
        validate="many_to_one",
    )

    merged = merged.sort_values(
        "_position",
        kind="stable",
    )

    return merged[feature_names].reset_index(
        drop=True
    )


def compute_connection_history_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Compute causal history features without using future records."""

    _validate_frame(frame)

    if frame.empty:
        return pd.DataFrame(
            index=frame.index,
            columns=CONNECTION_HISTORY_FEATURE_NAMES,
            dtype=np.int64,
        )

    work = frame[
        list(REQUIRED_COLUMNS)
    ].copy()

    for column in ("source_ip", "destination_ip"):

        work[column] = (
            work[column]
            .astype("string")
            .str.strip()
        )

    for column in ("destination_port", "protocol"):

        work[column] = pd.to_numeric(
            work[column]
        ).astype(np.int64)

    # Normalize timestamps to minute buckets.
    work["_minute"] = (
        work["available_at_us"]
        .to_numpy(dtype=np.int64)
        // MINUTE_US
    )

    work["_position"] = np.arange(
        len(work),
        dtype=np.int64,
    )

    parts = []

    for group_name, group_keys in HISTORY_GROUPS.items():

        features = _compute_group_counts(
            work,
            group_name,
            group_keys,
        )

        parts.append(features)

    result = pd.concat(
        parts,
        axis=1,
    )

    result.index = frame.index

    return result.loc[
        :, list(CONNECTION_HISTORY_FEATURE_NAMES)
    ]