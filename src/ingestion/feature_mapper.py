"""Map verified CICIDS2017 flow columns to the shared input contract."""

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from src.contracts import TrafficRecord


SCHEMA_VERSION = "cicids2017-v1"

NUMERIC_COLUMNS = {
    "Flow Duration": "duration_us",
    "Total Fwd Packets": "fwd_packets",
    "Total Backward Packets": "bwd_packets",
    "Total Length of Fwd Packets": "fwd_bytes",
    "Total Length of Bwd Packets": "bwd_bytes",
    "Flow Packets/s": "packet_rate",
    "Flow Bytes/s": "byte_rate",
    "Packet Length Mean": "mean_pkt_len",
    "Flow IAT Mean": "flow_iat_mean",
}

FEATURE_COLUMNS = {
    "Protocol": "protocol",
    **NUMERIC_COLUMNS,
}

# E4-A: Extended traffic features
EXTENDED_NUMERIC_COLUMNS = {
    "Bwd IAT Std": "bwd_iat_std",
    "min_seg_size_forward": "min_seg_size_forward",
}

# E4-B: Extended features with TCP window information
EXTENDED_WINDOW_NUMERIC_COLUMNS = {
    **EXTENDED_NUMERIC_COLUMNS,
    "Init_Win_bytes_backward": "init_win_bytes_backward",
}

def feature_columns_for_profile(
    feature_profile: str = "baseline",
) -> dict[str, str]:
    """Return the raw feature mapping for the selected profile."""

    if feature_profile in (
        "baseline",
        "directional_v1",
        "temporal_v1",
        "connection_history_v1",
    ):
        return dict(FEATURE_COLUMNS)

    if feature_profile == "extended_v1":
        return {
            **FEATURE_COLUMNS,
            **EXTENDED_NUMERIC_COLUMNS,
        }

    if feature_profile == "extended_window_v1":
        return {
            **FEATURE_COLUMNS,
            **EXTENDED_WINDOW_NUMERIC_COLUMNS,
        }

    raise ValueError(
        f"Unsupported feature profile: {feature_profile}"
    )

def map_flow_record(
    row: Mapping[str, Any],
    *,
    source_id: str,
    seq: int,
    event_time: datetime | None,
    received_at: datetime,
    feature_profile: str = "baseline",
) -> TrafficRecord:
    """Map a normalized CSV row to a TrafficRecord."""

    record_id = f"{source_id}:{seq}"

    columns = feature_columns_for_profile(
        feature_profile
    )

    missing = [
        column
        for column in columns
        if column not in row
    ]

    if missing:
        raise ValueError(
            f"{record_id}: missing feature columns: "
            f"{', '.join(missing)}"
        )

    return TrafficRecord(
        record_id=record_id,
        source_id=source_id,
        seq=seq,
        event_time=event_time,
        received_at=received_at,
        raw_features={
            name: row[column]
            for column, name in columns.items()
        },
        schema_version=SCHEMA_VERSION,
    )