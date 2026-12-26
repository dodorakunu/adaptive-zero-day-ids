"""Framework-independent data & control service backing the M09 Streamlit dashboard."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import psutil

from src.contracts import UpdateEvent
from src.explainability.integrated_gradients import group_contributions, top_contributing_features
from src.registry.bundle_store import BundleStore
from src.repository.exporter import export_detections_csv, export_run_json
from src.repository.sqlite_repository import SQLiteRepository


class DashboardService:
    """Query SQLite WAL telemetry, inspect XAI attributions, manage rollback, and export safely."""

    def __init__(
        self,
        *,
        db_path: Path | str,
        artifacts_root: Path | str = Path("artifacts"),
        experiments_root: Path | str = Path("experiments"),
    ) -> None:
        self.db_path = Path(db_path)
        self.artifacts_root = Path(artifacts_root)
        self.experiments_root = Path(experiments_root)
        self.bundle_store = BundleStore(self.artifacts_root)

    def _open_repo(self) -> SQLiteRepository:
        return SQLiteRepository(self.db_path)

    def list_runs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        if not self.db_path.is_file():
            return []
        with self._open_repo() as repo:
            runs = repo.list_runs(limit=limit)
            items = []
            for run in runs:
                summary = repo.run_summary(run.run_id)
                items.append(
                    {
                        "run_id": run.run_id,
                        "seed": run.seed,
                        "config_hash": run.config_hash,
                        "data_manifest": run.data_manifest,
                        "total_detections": summary["total_detections"],
                        "anomaly_count": summary["anomaly_count"],
                        "anomaly_rate": summary["anomaly_rate"],
                        "drift_count": summary["drift_count"],
                        "explanation_count": summary["explanation_count"],
                    }
                )
            return items

    def get_run_overview(self, run_id: str) -> dict[str, Any]:
        with self._open_repo() as repo:
            run = repo.get_run(run_id)
            summary = repo.run_summary(run_id)
            return {
                "run": (
                    {
                        "run_id": run.run_id,
                        "seed": run.seed,
                        "config_hash": run.config_hash,
                        "data_manifest": run.data_manifest,
                        "environment": run.environment,
                        "metrics": run.metrics,
                    }
                    if run is not None
                    else None
                ),
                "summary": summary,
            }

    def get_detections(
        self,
        run_id: str,
        *,
        decision: str | None = None,
        with_explanation_only: bool = False,
        limit: int = 500,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        with self._open_repo() as repo:
            rows = repo.query_detections(
                run_id=run_id,
                decision=decision,
                limit=limit if not with_explanation_only else max(limit * 4, 2000),
                offset=offset,
            )
            results = []
            for r in rows:
                exp = repo.get_explanation_by_result(r.result_id) if decision == "anomaly" else None
                has_exp = exp is not None
                if with_explanation_only and not has_exp:
                    continue
                results.append(
                    {
                        "result_id": r.result_id,
                        "record_id": r.record_id,
                        "bundle_id": r.bundle_id,
                        "score": r.score,
                        "threshold": r.threshold,
                        "decision": r.decision,
                        "decision_at": r.decision_at.isoformat(),
                        "latency_ms": r.latency_ns / 1e6,
                        "has_xai": has_exp,
                    }
                )
                if len(results) >= limit:
                    break
            return results

    def get_anomaly_explanation(self, result_id: str, *, top_k: int = 8) -> dict[str, Any] | None:
        with self._open_repo() as repo:
            det = repo.get_detection(result_id)
            if det is None:
                return None
            exp = repo.get_explanation_by_result(result_id)
            if exp is None:
                return {
                    "detection": {
                        "result_id": det.result_id,
                        "record_id": det.record_id,
                        "bundle_id": det.bundle_id,
                        "score": det.score,
                        "threshold": det.threshold,
                        "decision": det.decision,
                    },
                    "explanation": None,
                }

            feature_groups = None
            try:
                loaded = self.bundle_store.load_bundle(det.bundle_id, device="cpu")
                feature_groups = loaded.transformer.feature_groups
            except Exception:
                feature_groups = None

            grouped = group_contributions(exp.contributions, feature_groups)
            return {
                "detection": {
                    "result_id": det.result_id,
                    "record_id": det.record_id,
                    "bundle_id": det.bundle_id,
                    "score": det.score,
                    "threshold": det.threshold,
                    "decision": det.decision,
                },
                "explanation": {
                    "explanation_id": exp.explanation_id,
                    "model_id": exp.model_id,
                    "method": exp.method,
                    "reference_id": exp.reference_id,
                    "status": exp.status,
                    "duration_ms": (exp.duration_ns / 1e6) if exp.duration_ns is not None else None,
                    "raw_contributions": exp.contributions,
                    "grouped_contributions": grouped,
                    "top_features": top_contributing_features(grouped, top_k=top_k),
                },
            }

    def get_drift_and_updates(self, run_id: str) -> dict[str, Any]:
        with self._open_repo() as repo:
            drifts = repo.list_drift_events(run_id=run_id)
            updates = repo.list_update_events(run_id=run_id)
            return {
                "drift_events": [
                    {
                        "drift_id": ev.drift_id,
                        "bundle_id": ev.bundle_id,
                        "seq_start": ev.seq_start,
                        "seq_end": ev.seq_end,
                        "detected_at": ev.detected_at.isoformat(),
                        "statistics": ev.statistics,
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
                        "reason": ev.validation_summary.get("reason"),
                        "updated_at": ev.updated_at.isoformat(),
                        "validation_summary": ev.validation_summary,
                    }
                    for ev in updates
                ],
            }

    def get_bundle_registry_state(self) -> dict[str, Any]:
        pointer = self.bundle_store._read_pointer()
        if not pointer or not pointer.get("active_bundle_id"):
            return {"has_active_bundle": False, "history": [], "can_rollback": False}

        active_id = str(pointer["active_bundle_id"])
        history = list(pointer.get("history", []))
        info: dict[str, Any] = {
            "has_active_bundle": True,
            "active_bundle_id": active_id,
            "history": history,
            "can_rollback": len(history) > 0,
            "updated_at": pointer.get("updated_at"),
        }
        try:
            loaded = self.bundle_store.load_bundle(active_id, device="cpu")
            info.update(
                {
                    "model_id": loaded.bundle.model_id,
                    "preprocessing_id": loaded.bundle.preprocessing_id,
                    "threshold_id": loaded.bundle.threshold_id,
                    "threshold": loaded.decider.threshold,
                    "tiered_thresholds": loaded.decider.tiered_thresholds,
                    "feature_profile": loaded.transformer.feature_profile,
                    "numeric_transform": loaded.transformer.numeric_transform,
                    "input_dim": loaded.model.input_dim,
                    "latent_dim": loaded.model.latent_dim,
                }
            )
        except Exception as exc:
            info["load_error"] = str(exc)
        return info

    def rollback_active_bundle(
        self,
        *,
        reason: str = "dashboard_operator_rollback",
        run_id: str | None = None,
    ) -> dict[str, Any]:
        pointer_before = self.bundle_store._read_pointer()
        old_id = str(pointer_before["active_bundle_id"]) if pointer_before else "unknown"
        reverted = self.bundle_store.rollback_active_bundle(device="cpu")

        if self.db_path.is_file() and run_id:
            event = UpdateEvent(
                update_id=f"upd-{uuid4().hex[:12]}",
                drift_id=None,
                old_bundle_id=old_id,
                candidate_id=reverted.bundle.bundle_id,
                status="rolled_back",
                validation_summary={"reason": reason},
                updated_at=datetime.now(timezone.utc),
            )
            with self._open_repo() as repo:
                repo.save_update_event(event, run_id=run_id)

        return {
            "previous_bundle_id": old_id,
            "active_bundle_id": reverted.bundle.bundle_id,
            "model_id": reverted.bundle.model_id,
            "threshold": reverted.decider.threshold,
        }

    def export_csv(
        self,
        output_path: Path | str,
        *,
        run_id: str,
        decision: str | None = None,
    ) -> int:
        with self._open_repo() as repo:
            return export_detections_csv(repo, output_path, run_id=run_id, decision=decision)

    def export_json(
        self,
        output_path: Path | str,
        *,
        run_id: str,
        anomalies_only: bool = False,
    ) -> Path:
        with self._open_repo() as repo:
            return export_run_json(repo, output_path, run_id=run_id, anomalies_only=anomalies_only)

    @staticmethod
    def get_system_resources() -> dict[str, Any]:
        proc = psutil.Process()
        vm = psutil.virtual_memory()
        return {
            "cpu_percent": float(psutil.cpu_percent(interval=None)),
            "ram_percent": float(vm.percent),
            "ram_used_gb": round(vm.used / (1024**3), 2),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "process_rss_mb": round(proc.memory_info().rss / (1024**2), 2),
        }

    def list_experiment_reports(self) -> list[dict[str, Any]]:
        reports_dir = self.experiments_root / "reports"
        if not reports_dir.is_dir():
            return []
        entries = []
        for subdir in sorted(p for p in reports_dir.iterdir() if p.is_dir()):
            md_path = subdir / "report.md"
            metrics_path = subdir / "metrics.json"
            figures = sorted(subdir.rglob("*.png"))
            metrics = None
            if metrics_path.is_file():
                try:
                    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                except Exception:
                    metrics = None
            entries.append(
                {
                    "name": subdir.name,
                    "report_markdown": md_path.read_text(encoding="utf-8") if md_path.is_file() else None,
                    "metrics": metrics,
                    "figures": [str(f) for f in figures],
                }
            )
        return entries
