"""Create chronological, session-disjoint partitions of the original CICIDS2017 flows."""

import json
from hashlib import file_digest
from ipaddress import ip_address
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.ingestion.csv_reader import read_flow_csvs
from src.ingestion.timestamps import MINUTE_TIMESTAMP, parse_capture_time

SPLITS = (
    "normal_training", "normal_validation", "normal_calibration", "previous_distribution_test",
    "reference_validation", "adaptation_stream", "final_test",
)
SPLIT_COLUMNS = {
    "Timestamp", "Source IP", "Source Port", "Destination IP", "Destination Port",
    "Protocol", "Flow Duration", "Label",
}
ENDPOINT_KEYS = ["endpoint_a", "endpoint_b", "protocol"]
CAPTURE_DAYS = pd.date_range("2017-07-03", periods=5, freq="D").as_unit("us")
MONDAY_CUMULATIVE_PERCENT = (48, 64, 80)
DEFAULT_IDLE_SECONDS = 120


def _normalized_ip(column: pd.Series) -> pd.Series:
    text = column.astype("string").str.strip()
    canonical = {}
    for value in text.dropna().unique():
        try:
            canonical[value] = str(ip_address(value))
        except ValueError:
            continue
    return text.map(canonical).astype("string")


def _bounded_integer(values: pd.Series, maximum: int) -> pd.Series:
    numbers = pd.to_numeric(values, errors="coerce")
    valid = numbers.between(0, maximum)
    return numbers.where(valid).where(lambda number: number % 1 == 0).astype("Int64")


def _read_split_fields(path: Path) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    sources = []
    records = []
    exclusions = []
    for source_id, (source, frame) in enumerate(read_flow_csvs(path, columns=SPLIT_COLUMNS)):
        if source in sources:
            raise ValueError(f"Duplicate CSV source name: {source}")
        sources.append(source)
        missing = SPLIT_COLUMNS.difference(frame)
        if missing:
            raise ValueError(f"{source}: missing split columns: {', '.join(sorted(missing))}")

        time = parse_capture_time(frame["Timestamp"])
        duration = pd.to_numeric(frame["Flow Duration"], errors="coerce")
        src_ip = _normalized_ip(frame["Source IP"])
        dst_ip = _normalized_ip(frame["Destination IP"])
        src_port = _bounded_integer(frame["Source Port"], 65535)
        dst_port = _bounded_integer(frame["Destination Port"], 65535)
        protocol = _bounded_integer(frame["Protocol"], 255)
        missing_endpoint = src_ip.isna() | dst_ip.isna() | src_port.isna() | dst_port.isna() | protocol.isna()
        reason = pd.Series("", index=frame.index, dtype="string")
        reason.loc[~np.isfinite(duration) | (duration >= np.iinfo(np.int64).max // 2)] = "invalid_duration"
        reason.loc[duration < 0] = "negative_duration"
        reason.loc[missing_endpoint] = "invalid_session_key"
        reason.loc[time.isna()] = "invalid_timestamp"
        reason.loc[frame.isna().all(axis=1)] = "empty_split_fields"
        keep = reason == ""

        if not keep.all():
            skipped = reason.loc[~keep]
            exclusions.append(pd.DataFrame({
                "source_index": source_id, "source_row": skipped.index + 1, "reason": skipped,
            }))

        first = src_ip.loc[keep] + ":" + src_port.loc[keep].astype("string")
        second = dst_ip.loc[keep] + ":" + dst_port.loc[keep].astype("string")
        forward = first <= second
        event_us = time.loc[keep].astype("datetime64[us]").astype("int64")
        raw_time = frame.loc[keep, "Timestamp"].astype("string").str.strip()
        precision_us = np.where(raw_time.str.fullmatch(MINUTE_TIMESTAMP), 60_000_000, 1_000_000)
        last_possible_end = event_us + np.ceil(duration.loc[keep]).astype("int64") + precision_us - 1
        labels = frame.loc[keep, "Label"].astype("string").str.strip().replace("", pd.NA).fillna("UNKNOWN")
        records.append(pd.DataFrame({
            "source_index": source_id,
            "source_row": event_us.index + 1,
            "event_us": event_us,
            "last_possible_end_us": last_possible_end,
            "endpoint_a": first.where(forward, second),
            "endpoint_b": second.where(forward, first),
            "protocol": protocol.loc[keep].astype("uint8"),
            "label": labels,
        }))
    dropped = pd.concat(exclusions, ignore_index=True) if exclusions else pd.DataFrame(
        columns=["source_index", "source_row", "reason"],
    )
    return sources, pd.concat(records, ignore_index=True), dropped


def _boundaries(flows: pd.DataFrame) -> np.ndarray:
    capture_days = CAPTURE_DAYS.astype("int64").to_numpy()
    event_days = pd.to_datetime(flows["event_us"], unit="us").dt.normalize().astype("datetime64[us]").astype("int64")
    if not np.array_equal(np.sort(event_days.unique()), capture_days):
        raise ValueError("Expected eligible records on all five CICIDS2017 capture dates, July 3–7, 2017")

    monday = flows.loc[event_days == capture_days[0]]
    if not monday["label"].str.upper().eq("BENIGN").all():
        raise ValueError("Expected an entirely BENIGN Monday for the four early partitions")
    ordered = np.sort(monday["event_us"].to_numpy())
    monday_indices = (len(ordered) * np.array(MONDAY_CUMULATIVE_PERCENT) + 99) // 100
    if monday_indices[-1] >= len(ordered):
        raise ValueError("Too few Monday records to create four partitions")

    cutoffs = np.concatenate([ordered[monday_indices], capture_days[[1, 2, 4]]])
    if cutoffs[0] <= ordered[0] or np.any(np.diff(cutoffs) <= 0):
        raise ValueError("Monday timestamps cannot support four distinct partition windows")
    return cutoffs


def _assign_sessions(
    flows: pd.DataFrame, cutoffs: np.ndarray, idle_seconds: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Assign whole sessions and return the mask of sessions crossing a split boundary."""
    for name in ("endpoint_a", "endpoint_b"):
        flows[name] = flows[name].astype("category")
    flows = flows.sort_values([*ENDPOINT_KEYS, "event_us", "source_index", "source_row"], ignore_index=True)

    key_changed = flows[ENDPOINT_KEYS].ne(flows[ENDPOINT_KEYS].shift()).any(axis=1)
    # Running ends preserve connections when a short flow is nested inside a longer flow.
    previous_end = flows.groupby(key_changed.cumsum(), sort=False)["last_possible_end_us"].cummax().shift()
    gap = flows["event_us"] - previous_end
    starts = key_changed | (gap > idle_seconds * 1_000_000)
    session_id = starts.cumsum().to_numpy()
    positions = np.flatnonzero(starts)
    session_end = np.maximum.reduceat(flows["last_possible_end_us"].to_numpy(), positions)
    first_split = np.searchsorted(cutoffs, flows["event_us"].to_numpy()[positions], side="right")
    last_split = np.searchsorted(cutoffs, session_end, side="right")
    flows["session_id"] = session_id
    flows["split_index"] = first_split[session_id - 1]
    return flows, (first_split != last_split)[session_id - 1]


def _source_records(frame: pd.DataFrame, sources: list[str]) -> None:
    frame["source"] = frame["source_index"].map(dict(enumerate(sources)))
    frame["record_id"] = frame["source"] + ":" + frame["source_row"].astype(str)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _write_manifests(output: Path, eligible: pd.DataFrame, exclusions: pd.DataFrame, manifest: dict) -> None:
    tables = {
        "split_assignments.csv.gz": eligible[["record_id", "source", "source_row", "event_time", "session_id", "split"]],
        "evaluation_labels.csv.gz": eligible[["record_id", "label"]],
        "split_exclusions.csv.gz": exclusions[["record_id", "source", "source_row", "reason"]],
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        temporary = Path(scratch)
        manifest["output_sha256"] = {}
        for name, table in tables.items():
            table.to_csv(
                temporary / name, index=False, lineterminator="\n",
                compression={"method": "gzip", "compresslevel": 1, "mtime": 0},
            )
            manifest["output_sha256"][name] = _sha256(temporary / name)
        report = temporary / "split_manifest.json"
        report.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        for name in tables:
            (temporary / name).replace(output / name)
        report.replace(output / report.name)


def create_temporal_split(path: Path, output: Path, idle_seconds: int = DEFAULT_IDLE_SECONDS) -> dict:
    """Write a deterministic split manifest and a separate table of evaluation labels."""
    if idle_seconds < 0:
        raise ValueError("Session inactivity seconds must be nonnegative")
    sources, flows, exclusions = _read_split_fields(path)
    cutoffs = _boundaries(flows)
    flows, crosses_cutoff = _assign_sessions(flows, cutoffs, idle_seconds)
    boundary_conflicts = flows.loc[crosses_cutoff, ["source_index", "source_row"]].copy()
    boundary_conflicts["reason"] = "session_crosses_boundary"
    exclusions = pd.concat([exclusions, boundary_conflicts], ignore_index=True).sort_values(["source_index", "source_row"])
    _source_records(exclusions, sources)

    columns = ["source_index", "source_row", "event_us", "session_id", "split_index", "label"]
    eligible = flows.loc[~crosses_cutoff, columns].sort_values(["event_us", "source_index", "source_row"])
    _source_records(eligible, sources)
    eligible["event_time"] = pd.to_datetime(eligible["event_us"], unit="us")
    eligible["split"] = np.asarray(SPLITS, dtype=object)[eligible["split_index"].to_numpy()]

    counts = {}
    cuts = [CAPTURE_DAYS[0], *pd.to_datetime(cutoffs, unit="us"), CAPTURE_DAYS[-1] + pd.Timedelta(days=1)]
    for split, start, stop in zip(SPLITS, cuts[:-1], cuts[1:], strict=True):
        group = eligible.loc[eligible["split"] == split]
        if group.empty:
            raise ValueError(f"No eligible records in {split} after excluding boundary-crossing sessions")
        counts[split] = {
            "window_start_inclusive": start.isoformat(),
            "window_end_exclusive": stop.isoformat(),
            "first_event": group["event_time"].iloc[0].isoformat(),
            "last_event": group["event_time"].iloc[-1].isoformat(),
            "records": len(group),
            "sessions": int(group["session_id"].nunique()),
        }

    manifest = {
        "schema_version": 1,
        "input": path.name,
        "sources": sources,
        "time_basis": "CICIDS2017 capture local time",
        "session_policy": {
            "key": "bidirectional endpoints (IP and port) plus protocol",
            "inactivity_seconds": idle_seconds,
            "timestamp_resolution": "up to one second or one minute, according to the source record",
            "boundary_policy": "exclude the entire session if any flow may extend across a split boundary",
            "duplicate_policy": "retain assigned rows in the same session and partition for later cleaning",
        },
        "monday_target_percent": [48, 16, 16, 20],
        "csv_rows": len(eligible) + len(exclusions),
        "assigned_records": len(eligible),
        "excluded_rows": len(exclusions),
        "exclusions_by_reason": exclusions["reason"].value_counts().to_dict(),
        "boundary_sessions_excluded": int(flows.loc[crosses_cutoff, "session_id"].nunique()),
        "splits": counts,
    }
    if path.is_file():
        manifest["input_sha256"] = _sha256(path)
    else:
        manifest["source_sha256"] = {source: _sha256(path / source) for source in sources}
    _write_manifests(output, eligible, exclusions, manifest)
    return manifest
