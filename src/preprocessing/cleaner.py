"""Apply field validation and cleaning that require no fitted parameters."""

from math import isfinite
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from src.contracts import TrafficRecord
from src.ingestion.feature_mapper import NUMERIC_COLUMNS, SCHEMA_VERSION

PROTOCOL_NUMBERS = {1: "ICMP", 6: "TCP", 17: "UDP"}


def _number(value: Any) -> float | None:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Real, str)):
        raise ValueError("expected a numeric value")
    number = float(value)
    return number if isfinite(number) else None


def _protocol(value: Any) -> str:
    if isinstance(value, str) and value.strip().upper() in PROTOCOL_NUMBERS.values():
        return value.strip().upper()
    try:
        code = _number(value)
    except (ValueError, OverflowError):
        return "UNKNOWN"
    return PROTOCOL_NUMBERS.get(code, "UNKNOWN")


def clean_features(record: TrafficRecord) -> dict[str, float | str | None]:
    """Reject invalid measurements and mark values awaiting imputation with None."""
    if record.schema_version != SCHEMA_VERSION:
        raise ValueError(f"{record.record_id}: unsupported feature schema {record.schema_version!r}")

    clean: dict[str, float | str | None] = {"protocol": _protocol(record.raw_features.get("protocol"))}
    for name in NUMERIC_COLUMNS.values():
        try:
            value = _number(record.raw_features[name])
        except (KeyError, ValueError, OverflowError) as error:
            raise ValueError(f"{record.record_id}: missing or invalid {name}") from error
        if value is not None and value < 0:
            raise ValueError(f"{record.record_id}: negative {name}")
        clean[name] = value

    if clean["duration_us"] == 0:
        clean["packet_rate"] = None
        clean["byte_rate"] = None
    return clean
