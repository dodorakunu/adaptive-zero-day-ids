"""Map the verified CICIDS2017 flow columns to the shared input contract."""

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
FEATURE_COLUMNS = {"Protocol": "protocol", **NUMERIC_COLUMNS}


def map_flow_record(
    row: Mapping[str, Any],
    *,
    source_id: str,
    seq: int,
    event_time: datetime | None,
    received_at: datetime,
) -> TrafficRecord:
    """Map one normalized CSV row with a source ID and source-row number."""
    record_id = f"{source_id}:{seq}"
    missing = [column for column in FEATURE_COLUMNS if column not in row]
    if missing:
        raise ValueError(f"{record_id}: missing feature columns: {', '.join(missing)}")
    return TrafficRecord(
        record_id=record_id,
        source_id=source_id,
        seq=seq,
        event_time=event_time,
        received_at=received_at,
        raw_features={name: row[column] for column, name in FEATURE_COLUMNS.items()},
        schema_version=SCHEMA_VERSION,
    )
