"""Apply field validation and cleaning that require no fitted parameters."""

from math import isfinite
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from src.contracts import TrafficRecord

from src.ingestion.feature_mapper import (
    NUMERIC_COLUMNS,
    FEATURE_COLUMNS,
    SCHEMA_VERSION,
    feature_columns_for_profile,
)


PROTOCOL_NUMBERS = {
    1: "ICMP",
    6: "TCP",
    17: "UDP",
}


def _number(value: Any) -> float | None:

    if value is None or value is pd.NA:
        return None

    if isinstance(value, str) and not value.strip():
        return None

    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Real, str)
    ):
        raise ValueError("expected a numeric value")

    number = float(value)

    return number if isfinite(number) else None


def _protocol(value: Any) -> str:

    if (
        isinstance(value, str)
        and value.strip().upper() in PROTOCOL_NUMBERS.values()
    ):
        return value.strip().upper()

    try:
        code = _number(value)

    except (ValueError, OverflowError):
        return "UNKNOWN"

    return PROTOCOL_NUMBERS.get(code, "UNKNOWN")


def clean_features(
    record: TrafficRecord,
    *,
    feature_profile: str = "baseline",
) -> dict[str, float | str | None]:
    """Validate and clean features for the selected profile."""

    if record.schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"{record.record_id}: unsupported feature schema "
            f"{record.schema_version!r}"
        )

    profile_columns = feature_columns_for_profile(
        feature_profile
    )

    clean = {
        "protocol": _protocol(
            record.raw_features.get("protocol")
        )
    }

    # Existing numeric features.
    # Preserve the original validation policy.
    for name in NUMERIC_COLUMNS.values():

        try:
            value = _number(
                record.raw_features[name]
            )

        except (KeyError, ValueError, OverflowError) as error:
            raise ValueError(
                f"{record.record_id}: missing or invalid {name}"
            ) from error

        if value is not None and value < 0:
            raise ValueError(
                f"{record.record_id}: negative {name}"
            )

        clean[name] = value

    if clean["duration_us"] == 0:
        clean["packet_rate"] = None
        clean["byte_rate"] = None

    # Additional E4 features.
    extended_names = [
        name
        for column, name in profile_columns.items()
        if column not in FEATURE_COLUMNS
    ]

    for name in extended_names:

        try:
            value = _number(
                record.raw_features[name]
            )

        except (KeyError, ValueError, OverflowError) as error:
            raise ValueError(
                f"{record.record_id}: missing or invalid {name}"
            ) from error

        # Invalid negative measurements are treated as missing.
        if value is not None and value < 0:
            value = None

        clean[name] = value

    return clean