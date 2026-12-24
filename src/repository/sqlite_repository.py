"""SQLite WAL persistent repository for runs, detections, drift, updates, and XAI (M08)."""

from collections.abc import Sequence
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
import sqlite3
from typing import Any

from src.contracts import (
    DetectionResult,
    DriftEvent,
    ExperimentRun,
    Explanation,
    UpdateEvent,
)

SCHEMA_VERSION = 1

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    bundle_id TEXT,
    config_hash TEXT NOT NULL,
    seed INTEGER NOT NULL,
    data_manifest_json TEXT NOT NULL,
    environment_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detection_results (
    result_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    record_id TEXT NOT NULL,
    bundle_id TEXT NOT NULL,
    score REAL NOT NULL,
    threshold REAL NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('normal', 'anomaly')),
    decision_at TEXT NOT NULL,
    latency_ns INTEGER NOT NULL CHECK (latency_ns >= 0)
);

CREATE INDEX IF NOT EXISTS idx_detections_run_decision
    ON detection_results (run_id, decision);
CREATE INDEX IF NOT EXISTS idx_detections_record
    ON detection_results (record_id);
CREATE INDEX IF NOT EXISTS idx_detections_bundle
    ON detection_results (bundle_id);

CREATE TABLE IF NOT EXISTS drift_events (
    drift_id TEXT PRIMARY KEY,
    run_id TEXT,
    bundle_id TEXT NOT NULL,
    seq_start INTEGER NOT NULL,
    seq_end INTEGER NOT NULL,
    detector_params_json TEXT NOT NULL,
    statistics_json TEXT NOT NULL,
    detected_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_drifts_run_seq
    ON drift_events (run_id, seq_end);

CREATE TABLE IF NOT EXISTS update_events (
    update_id TEXT PRIMARY KEY,
    run_id TEXT,
    drift_id TEXT,
    old_bundle_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    status TEXT NOT NULL,
    validation_summary_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_updates_run_status
    ON update_events (run_id, status);

CREATE TABLE IF NOT EXISTS explanations (
    explanation_id TEXT PRIMARY KEY,
    result_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    method TEXT NOT NULL,
    reference_id TEXT NOT NULL,
    contributions_json TEXT NOT NULL,
    status TEXT NOT NULL,
    completed_at TEXT,
    duration_ns INTEGER
);

CREATE INDEX IF NOT EXISTS idx_explanations_result
    ON explanations (result_id);
CREATE INDEX IF NOT EXISTS idx_explanations_status
    ON explanations (status);
"""


def _to_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _from_iso(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _dumps(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)


class SQLiteRepository:
    """Transactional SQLite WAL store for all M03-M07 system events and M11 runs."""

    def __init__(self, db_path: Path | str) -> None:
        self._raw_path = str(db_path)
        self.is_memory = self._raw_path == ":memory:"
        self.db_path = Path(self._raw_path) if not self.is_memory else Path(":memory:")
        if not self.is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self._raw_path, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()
        self.initialize()

    def _configure_connection(self) -> None:
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA busy_timeout = 5000;")
        if not self.is_memory:
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")

    def initialize(self) -> None:
        """Create schema idempotently and record schema version."""
        with self._conn:
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")

    @property
    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    @property
    def schema_version(self) -> int:
        row = self._conn.execute("PRAGMA user_version;").fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SQLiteRepository":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Experiment runs (M11)
    # ------------------------------------------------------------------
    def save_run(
        self,
        run: ExperimentRun,
        *,
        bundle_id: str | None = None,
        created_at: datetime | None = None,
    ) -> None:
        ts = _to_iso(created_at or datetime.now(timezone.utc))
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, bundle_id, config_hash, seed,
                    data_manifest_json, environment_json, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    bundle_id,
                    run.config_hash,
                    int(run.seed),
                    _dumps(run.data_manifest),
                    _dumps(run.environment),
                    _dumps(run.metrics),
                    ts,
                ),
            )

    def get_run(self, run_id: str) -> ExperimentRun | None:
        row = self._conn.execute(
            "SELECT * FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        return ExperimentRun(
            run_id=str(row["run_id"]),
            data_manifest=json.loads(row["data_manifest_json"]),
            config_hash=str(row["config_hash"]),
            seed=int(row["seed"]),
            environment=json.loads(row["environment_json"]),
            metrics=json.loads(row["metrics_json"]),
        )

    def list_runs(self, *, limit: int = 100) -> list[ExperimentRun]:
        rows = self._conn.execute(
            "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return [
            ExperimentRun(
                run_id=str(r["run_id"]),
                data_manifest=json.loads(r["data_manifest_json"]),
                config_hash=str(r["config_hash"]),
                seed=int(r["seed"]),
                environment=json.loads(r["environment_json"]),
                metrics=json.loads(r["metrics_json"]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Detection results (M03 / M06)
    # ------------------------------------------------------------------
    @staticmethod
    def _detection_row_tuple(result: DetectionResult) -> tuple[Any, ...]:
        if not (isfinite(result.score) and isfinite(result.threshold)):
            raise ValueError(f"DetectionResult {result.result_id} has non-finite score or threshold")
        return (
            result.result_id,
            result.run_id,
            result.record_id,
            result.bundle_id,
            float(result.score),
            float(result.threshold),
            result.decision,
            _to_iso(result.decision_at),
            int(result.latency_ns),
        )

    def save_detection(self, result: DetectionResult) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO detection_results (
                    result_id, run_id, record_id, bundle_id,
                    score, threshold, decision, decision_at, latency_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._detection_row_tuple(result),
            )

    def save_detections(self, results: Sequence[DetectionResult]) -> int:
        if not results:
            return 0
        rows = [self._detection_row_tuple(item) for item in results]
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO detection_results (
                    result_id, run_id, record_id, bundle_id,
                    score, threshold, decision, decision_at, latency_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    @staticmethod
    def _row_to_detection(row: sqlite3.Row) -> DetectionResult:
        return DetectionResult(
            result_id=str(row["result_id"]),
            run_id=str(row["run_id"]),
            record_id=str(row["record_id"]),
            bundle_id=str(row["bundle_id"]),
            score=float(row["score"]),
            threshold=float(row["threshold"]),
            decision=row["decision"],
            decision_at=_from_iso(str(row["decision_at"])),
            latency_ns=int(row["latency_ns"]),
        )

    def get_detection(self, result_id: str) -> DetectionResult | None:
        row = self._conn.execute(
            "SELECT * FROM detection_results WHERE result_id = ?", (result_id,)
        ).fetchone()
        return self._row_to_detection(row) if row is not None else None

    def query_detections(
        self,
        *,
        run_id: str | None = None,
        decision: str | None = None,
        bundle_id: str | None = None,
        record_id: str | None = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[DetectionResult]:
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if decision is not None:
            clauses.append("decision = ?")
            params.append(decision)
        if bundle_id is not None:
            clauses.append("bundle_id = ?")
            params.append(bundle_id)
        if record_id is not None:
            clauses.append("record_id = ?")
            params.append(record_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM detection_results {where_sql} "
            "ORDER BY rowid ASC LIMIT ? OFFSET ?"
        )
        params.extend([int(limit), int(offset)])
        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_detection(r) for r in rows]

    # ------------------------------------------------------------------
    # Drift events (M04)
    # ------------------------------------------------------------------
    def save_drift_event(self, event: DriftEvent, *, run_id: str | None = None) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO drift_events (
                    drift_id, run_id, bundle_id, seq_start, seq_end,
                    detector_params_json, statistics_json, detected_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.drift_id,
                    run_id,
                    event.bundle_id,
                    int(event.seq_start),
                    int(event.seq_end),
                    _dumps(event.detector_params),
                    _dumps(event.statistics),
                    _to_iso(event.detected_at),
                ),
            )

    def list_drift_events(
        self,
        *,
        run_id: str | None = None,
        bundle_id: str | None = None,
    ) -> list[DriftEvent]:
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if bundle_id is not None:
            clauses.append("bundle_id = ?")
            params.append(bundle_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM drift_events {where_sql} ORDER BY seq_end ASC, rowid ASC",
            params,
        ).fetchall()
        return [
            DriftEvent(
                drift_id=str(r["drift_id"]),
                bundle_id=str(r["bundle_id"]),
                seq_start=int(r["seq_start"]),
                seq_end=int(r["seq_end"]),
                detector_params=json.loads(r["detector_params_json"]),
                statistics=json.loads(r["statistics_json"]),
                detected_at=_from_iso(str(r["detected_at"])),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Update events (M05)
    # ------------------------------------------------------------------
    def save_update_event(self, event: UpdateEvent, *, run_id: str | None = None) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO update_events (
                    update_id, run_id, drift_id, old_bundle_id,
                    candidate_id, status, validation_summary_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.update_id,
                    run_id,
                    event.drift_id,
                    event.old_bundle_id,
                    event.candidate_id,
                    event.status,
                    _dumps(event.validation_summary),
                    _to_iso(event.updated_at),
                ),
            )

    def list_update_events(
        self,
        *,
        run_id: str | None = None,
        status: str | None = None,
    ) -> list[UpdateEvent]:
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM update_events {where_sql} ORDER BY rowid ASC",
            params,
        ).fetchall()
        return [
            UpdateEvent(
                update_id=str(r["update_id"]),
                drift_id=str(r["drift_id"]) if r["drift_id"] is not None else None,
                old_bundle_id=str(r["old_bundle_id"]),
                candidate_id=str(r["candidate_id"]),
                status=str(r["status"]),
                validation_summary=json.loads(r["validation_summary_json"]),
                updated_at=_from_iso(str(r["updated_at"])),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Explanations (M07)
    # ------------------------------------------------------------------
    @staticmethod
    def _explanation_row_tuple(exp: Explanation) -> tuple[Any, ...]:
        return (
            exp.explanation_id,
            exp.result_id,
            exp.model_id,
            exp.method,
            exp.reference_id,
            _dumps(exp.contributions),
            exp.status,
            _to_iso(exp.completed_at) if exp.completed_at is not None else None,
            int(exp.duration_ns) if exp.duration_ns is not None else None,
        )

    def save_explanation(self, explanation: Explanation) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO explanations (
                    explanation_id, result_id, model_id, method, reference_id,
                    contributions_json, status, completed_at, duration_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._explanation_row_tuple(explanation),
            )

    def save_explanations(self, explanations: Sequence[Explanation]) -> int:
        if not explanations:
            return 0
        rows = [self._explanation_row_tuple(exp) for exp in explanations]
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO explanations (
                    explanation_id, result_id, model_id, method, reference_id,
                    contributions_json, status, completed_at, duration_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    @staticmethod
    def _row_to_explanation(row: sqlite3.Row) -> Explanation:
        return Explanation(
            explanation_id=str(row["explanation_id"]),
            result_id=str(row["result_id"]),
            model_id=str(row["model_id"]),
            method=str(row["method"]),
            reference_id=str(row["reference_id"]),
            contributions=json.loads(row["contributions_json"]),
            status=str(row["status"]),
            completed_at=_from_iso(str(row["completed_at"])) if row["completed_at"] else None,
            duration_ns=int(row["duration_ns"]) if row["duration_ns"] is not None else None,
        )

    def get_explanation(self, explanation_id: str) -> Explanation | None:
        row = self._conn.execute(
            "SELECT * FROM explanations WHERE explanation_id = ?", (explanation_id,)
        ).fetchone()
        return self._row_to_explanation(row) if row is not None else None

    def get_explanation_by_result(self, result_id: str) -> Explanation | None:
        row = self._conn.execute(
            "SELECT * FROM explanations WHERE result_id = ? ORDER BY rowid DESC LIMIT 1",
            (result_id,),
        ).fetchone()
        return self._row_to_explanation(row) if row is not None else None

    def list_explanations(
        self,
        *,
        result_id: str | None = None,
        status: str | None = None,
        limit: int = 1000,
    ) -> list[Explanation]:
        clauses: list[str] = []
        params: list[Any] = []
        if result_id is not None:
            clauses.append("result_id = ?")
            params.append(result_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        rows = self._conn.execute(
            f"SELECT * FROM explanations {where_sql} ORDER BY rowid ASC LIMIT ?",
            params,
        ).fetchall()
        return [self._row_to_explanation(r) for r in rows]

    # ------------------------------------------------------------------
    # Aggregated run summary
    # ------------------------------------------------------------------
    def run_summary(self, run_id: str) -> dict[str, Any]:
        det_row = self._conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN decision = 'anomaly' THEN 1 ELSE 0 END) AS anomalies,
                SUM(CASE WHEN decision = 'normal' THEN 1 ELSE 0 END) AS normals,
                AVG(score) AS mean_score,
                MAX(score) AS max_score,
                AVG(latency_ns) AS mean_latency_ns,
                MAX(latency_ns) AS max_latency_ns
            FROM detection_results
            WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()

        drift_count = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM drift_events WHERE run_id = ?", (run_id,)
            ).fetchone()[0]
        )

        update_rows = self._conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM update_events WHERE run_id = ? GROUP BY status",
            (run_id,),
        ).fetchall()
        updates_by_status = {str(r["status"]): int(r["cnt"]) for r in update_rows}

        exp_count = int(
            self._conn.execute(
                """
                SELECT COUNT(*)
                FROM explanations e
                INNER JOIN detection_results d ON e.result_id = d.result_id
                WHERE d.run_id = ?
                """,
                (run_id,),
            ).fetchone()[0]
        )

        total = int(det_row["total"] or 0)
        anomalies = int(det_row["anomalies"] or 0)
        normals = int(det_row["normals"] or 0)

        return {
            "run_id": run_id,
            "total_detections": total,
            "anomaly_count": anomalies,
            "normal_count": normals,
            "anomaly_rate": (anomalies / total) if total > 0 else 0.0,
            "mean_score": float(det_row["mean_score"]) if det_row["mean_score"] is not None else None,
            "max_score": float(det_row["max_score"]) if det_row["max_score"] is not None else None,
            "mean_latency_ns": float(det_row["mean_latency_ns"]) if det_row["mean_latency_ns"] is not None else None,
            "max_latency_ns": int(det_row["max_latency_ns"]) if det_row["max_latency_ns"] is not None else None,
            "drift_count": drift_count,
            "updates_by_status": updates_by_status,
            "explanation_count": exp_count,
        }
