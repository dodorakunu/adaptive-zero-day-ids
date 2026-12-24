"""Formula-injection-safe CSV and atomic JSON exporters for M08 repository."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.repository.sqlite_repository import SQLiteRepository

_DANGEROUS_CSV_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection on string cells without altering numerics."""
    if isinstance(value, str) and value and value[0] in _DANGEROUS_CSV_PREFIXES:
        return f"'{value}"
    return value


def export_detections_csv(
    repo: SQLiteRepository,
    output_path: Path | str,
    *,
    run_id: str | None = None,
    decision: str | None = None,
    batch_size: int = 5000,
) -> int:
    """Atomically export detection results to a formula-safe UTF-8 CSV file."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "result_id",
        "run_id",
        "record_id",
        "bundle_id",
        "score",
        "threshold",
        "decision",
        "decision_at",
        "latency_ns",
    ]

    written = 0
    with TemporaryDirectory(dir=target.parent) as scratch:
        temp_file = Path(scratch) / target.name
        with temp_file.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            offset = 0
            while True:
                rows = repo.query_detections(
                    run_id=run_id,
                    decision=decision,
                    limit=batch_size,
                    offset=offset,
                )
                if not rows:
                    break
                for item in rows:
                    writer.writerow(
                        [
                            sanitize_csv_cell(item.result_id),
                            sanitize_csv_cell(item.run_id),
                            sanitize_csv_cell(item.record_id),
                            sanitize_csv_cell(item.bundle_id),
                            item.score,
                            item.threshold,
                            sanitize_csv_cell(item.decision),
                            item.decision_at.isoformat(),
                            item.latency_ns,
                        ]
                    )
                    written += 1
                offset += len(rows)
        temp_file.replace(target)

    return written


def export_run_json(
    repo: SQLiteRepository,
    output_path: Path | str,
    *,
    run_id: str,
    include_detections: bool = True,
    anomalies_only: bool = False,
    detection_limit: int = 50_000,
) -> Path:
    """Atomically export complete run telemetry, drift/update history, and XAI explanations."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    run = repo.get_run(run_id)
    summary = repo.run_summary(run_id)
    drifts = repo.list_drift_events(run_id=run_id)
    updates = repo.list_update_events(run_id=run_id)

    detections_payload: list[dict[str, Any]] = []
    explanations_payload: list[dict[str, Any]] = []
    if include_detections:
        decision_filter = "anomaly" if anomalies_only else None
        detections = repo.query_detections(
            run_id=run_id,
            decision=decision_filter,
            limit=detection_limit,
        )
        for det in detections:
            detections_payload.append(
                {
                    "result_id": det.result_id,
                    "run_id": det.run_id,
                    "record_id": det.record_id,
                    "bundle_id": det.bundle_id,
                    "score": det.score,
                    "threshold": det.threshold,
                    "decision": det.decision,
                    "decision_at": det.decision_at.isoformat(),
                    "latency_ns": det.latency_ns,
                }
            )
            exp = repo.get_explanation_by_result(det.result_id)
            if exp is not None:
                explanations_payload.append(
                    {
                        "explanation_id": exp.explanation_id,
                        "result_id": exp.result_id,
                        "model_id": exp.model_id,
                        "method": exp.method,
                        "reference_id": exp.reference_id,
                        "contributions": exp.contributions,
                        "status": exp.status,
                        "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
                        "duration_ns": exp.duration_ns,
                    }
                )

    payload = {
        "run": (
            {
                "run_id": run.run_id,
                "config_hash": run.config_hash,
                "seed": run.seed,
                "data_manifest": run.data_manifest,
                "environment": run.environment,
                "metrics": run.metrics,
            }
            if run is not None
            else None
        ),
        "summary": summary,
        "drift_events": [
            {
                "drift_id": ev.drift_id,
                "bundle_id": ev.bundle_id,
                "seq_start": ev.seq_start,
                "seq_end": ev.seq_end,
                "detector_params": ev.detector_params,
                "statistics": ev.statistics,
                "detected_at": ev.detected_at.isoformat(),
            }
            for ev in drifts
        ],
        "update_events": [
            {
                "update_id": ev.update_id,
                "drift_id": ev.drift_id,
                "old_bundle_id": ev.old_bundle_id,
                "candidate_id": ev.candidate_id,
                "status": ev.status,
                "validation_summary": ev.validation_summary,
                "updated_at": ev.updated_at.isoformat(),
            }
            for ev in updates
        ],
        "detections": detections_payload,
        "explanations": explanations_payload,
    }

    encoded = (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    with TemporaryDirectory(dir=target.parent) as scratch:
        temp_file = Path(scratch) / target.name
        temp_file.write_bytes(encoded)
        temp_file.replace(target)

    return target
