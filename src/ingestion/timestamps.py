"""Parse CICIDS2017 capture-local timestamps consistently across workflows."""

import pandas as pd

MINUTE_TIMESTAMP = r"(\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2})"


def parse_capture_time(raw: pd.Series, timestamp_format: str | None = None) -> pd.Series:
    values = raw.astype("string").str.strip()
    if timestamp_format is not None:
        return pd.to_datetime(values, format=timestamp_format, errors="coerce")

    # Original CICIDS2017 marks afternoon hours 1–5 without an AM/PM suffix.
    values = values.str.replace(rf"^{MINUTE_TIMESTAMP}$", r"\1:00", regex=True)
    timestamps = pd.to_datetime(values, format="%d/%m/%Y %H:%M:%S", errors="coerce")
    afternoon = timestamps.dt.hour.between(1, 5)
    valid_hours = afternoon | timestamps.dt.hour.between(8, 12)
    return timestamps.where(valid_hours) + pd.to_timedelta(afternoon.astype(int) * 12, unit="h")
