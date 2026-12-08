from datetime import datetime, timezone

import pytest

from src.ingestion.feature_mapper import FEATURE_COLUMNS, map_flow_record
from src.preprocessing.cleaner import clean_features


def _record(**changes):
    row = dict.fromkeys(FEATURE_COLUMNS, "10")
    row.update({"Protocol": "6", "Label": "BENIGN", "Source IP": "192.0.2.1", **changes})
    return map_flow_record(
        row, source_id="Monday.csv", seq=1, event_time=None,
        received_at=datetime(2026, 12, 8, tzinfo=timezone.utc),
    )


def test_maps_features_without_copying_labels_or_addresses():
    record = _record()
    assert record.record_id == "Monday.csv:1"
    assert set(record.raw_features) == set(FEATURE_COLUMNS.values())
    assert clean_features(record)["protocol"] == "TCP"


def test_marks_nonfinite_values_and_rates_with_zero_duration_as_missing():
    record = _record(**{
        "Flow Duration": 0, "Flow Packets/s": "Infinity", "Flow Bytes/s": 0,
        "Flow IAT Mean": float("nan"), "Protocol": 0,
    })
    cleaned = clean_features(record)
    assert cleaned["duration_us"] == 0
    assert cleaned["packet_rate"] is None
    assert cleaned["byte_rate"] is None
    assert cleaned["flow_iat_mean"] is None
    assert cleaned["protocol"] == "UNKNOWN"


@pytest.mark.parametrize("duration", [-1, "invalid", True])
def test_rejects_invalid_durations_with_record_context(duration):
    with pytest.raises(ValueError, match="Monday.csv:1: .*duration_us"):
        clean_features(_record(**{"Flow Duration": duration}))
