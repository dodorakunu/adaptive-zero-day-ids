"""Framework-independent data & control service backing the M09 Streamlit dashboard."""

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any
from uuid import uuid4

import numpy as np
import psutil

from src.contracts import UpdateEvent
from src.explainability.integrated_gradients import group_contributions, top_contributing_features
from src.registry.bundle_store import BundleStore, LoadedBundle
from src.repository.exporter import export_detections_csv, export_run_json
from src.repository.sqlite_repository import SQLiteRepository

RISK_TIER_ORDER: tuple[str, ...] = (
    "Güvenli",
    "Sarı · İzleme",
    "Turuncu · Yüksek",
    "Kırmızı · Anomali",
)


def classify_risk_tier(
    score: float,
    threshold: float,
    decision: str,
    *,
    tiered_thresholds: dict[str, Any] | None = None,
    confidence_threshold_q95: float | None = None,
) -> str:
    """Classify a single reconstruction score into 4 model-calibrated risk tiers."""
    if decision == "anomaly":
        return "Kırmızı · Anomali"

    if tiered_thresholds is not None:
        tau_high = float(tiered_thresholds["tau_high"])
        tau_mid = float(tiered_thresholds["tau_mid"])
        tau_low = float(tiered_thresholds["tau_low"])
        if score >= tau_high:
            return "Kırmızı · Anomali"
        if score >= tau_mid:
            return "Turuncu · Yüksek"
        if score >= tau_low:
            return "Sarı · İzleme"
        return "Güvenli"

    tau = max(float(threshold), 1e-12)
    if (
        confidence_threshold_q95 is not None
        and 0.0 < float(confidence_threshold_q95) < 0.70 * tau
    ):
        low_cut = float(confidence_threshold_q95)
    else:
        low_cut = 0.25 * tau
    mid_cut = min(0.95 * tau, max(low_cut * 1.5, 0.70 * tau))

    if score >= tau:
        return "Kırmızı · Anomali"
    if score >= mid_cut:
        return "Turuncu · Yüksek"
    if score >= low_cut:
        return "Sarı · İzleme"
    return "Güvenli"


def _format_seq_compact(seq: int) -> str:
    if seq >= 1_000_000:
        return f"#{seq / 1_000_000:.2f}M"
    if seq >= 1_000:
        return f"#{seq / 1_000:.1f}K"
    return f"#{seq}"


def _build_tier_rows(counts: dict[str, int], total: int) -> list[dict[str, Any]]:
    rows = []
    denom = max(total, 1)
    for tier in RISK_TIER_ORDER:
        cnt = int(counts.get(tier, 0))
        rows.append(
            {
                "tier": tier,
                "count": cnt,
                "share_pct": round((cnt / denom) * 100.0, 2) if total > 0 else 0.0,
            }
        )
    return rows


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
        self._bundle_meta_cache: dict[str, dict[str, Any]] = {}
        self._loaded_bundle_cache: dict[str, LoadedBundle] = {}
        self._cached_eval_matrix: tuple[np.ndarray, np.ndarray | None] | None = None
        self._eval_matrix_checked: bool = False

    def _open_repo(self) -> SQLiteRepository:
        return SQLiteRepository(self.db_path)

    # ------------------------------------------------------------------
    # Fast bundle metadata & registry helpers
    # ------------------------------------------------------------------
    def get_bundle_metadata(self, bundle_id: str) -> dict[str, Any]:
        """Read bundle/model/preprocessing/threshold JSON metadata without loading weights."""
        if bundle_id in self._bundle_meta_cache:
            return dict(self._bundle_meta_cache[bundle_id])

        meta: dict[str, Any] = {
            "bundle_id": bundle_id,
            "model_id": bundle_id,
            "preprocessing_id": None,
            "threshold_id": None,
            "threshold": None,
            "initial_threshold": None,
            "quantile": None,
            "confidence_threshold_q95": None,
            "tiered_thresholds": None,
            "threshold_mode": "single",
            "feature_profile": "unknown",
            "numeric_transform": "unknown",
            "input_dim": None,
            "hidden_dims": None,
            "latent_dim": None,
            "valid_from_seq": 0,
            "created_at": None,
            "available_on_disk": False,
        }
        manifest_path = self.bundle_store.bundles_dir / bundle_id / "bundle_manifest.json"
        if not manifest_path.is_file():
            self._bundle_meta_cache[bundle_id] = dict(meta)
            return meta

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            model_id = str(manifest.get("model_id", bundle_id))
            prep_id = str(manifest.get("preprocessing_id", ""))
            thr_id = str(manifest.get("threshold_id", ""))
            meta.update(
                {
                    "model_id": model_id,
                    "preprocessing_id": prep_id or None,
                    "threshold_id": thr_id or None,
                    "valid_from_seq": int(manifest.get("valid_from_seq", 0)),
                    "created_at": manifest.get("created_at"),
                    "available_on_disk": True,
                }
            )

            model_manifest_path = self.bundle_store.models_dir / model_id / "model_manifest.json"
            if model_manifest_path.is_file():
                mm = json.loads(model_manifest_path.read_text(encoding="utf-8"))
                arch = mm.get("architecture") or {}
                meta["input_dim"] = arch.get("input_dim")
                meta["hidden_dims"] = arch.get("hidden_dims")
                meta["latent_dim"] = arch.get("latent_dim")

            prep_path = self.bundle_store.preprocessing_dir / prep_id / "preprocessing.json"
            if prep_path.is_file():
                pp = json.loads(prep_path.read_text(encoding="utf-8"))
                meta["feature_profile"] = pp.get("feature_profile", "baseline")
                meta["numeric_transform"] = pp.get("numeric_transform", "none")

            thr_path = self.bundle_store.thresholds_dir / thr_id / "threshold.json"
            if thr_path.is_file():
                tt = json.loads(thr_path.read_text(encoding="utf-8"))
                meta["threshold"] = float(tt["threshold"]) if tt.get("threshold") is not None else None
                meta["initial_threshold"] = (
                    float(tt["initial_threshold"]) if tt.get("initial_threshold") is not None else None
                )
                meta["quantile"] = float(tt["quantile"]) if tt.get("quantile") is not None else None
                meta["confidence_threshold_q95"] = (
                    float(tt["confidence_threshold_q95"])
                    if tt.get("confidence_threshold_q95") is not None
                    else None
                )
                if tt.get("tiered_thresholds"):
                    meta["tiered_thresholds"] = tt["tiered_thresholds"]
                    meta["threshold_mode"] = "3-tier"
        except Exception:
            pass

        self._bundle_meta_cache[bundle_id] = dict(meta)
        return meta

    def list_registered_bundles(self) -> list[dict[str, Any]]:
        """List all immutable bundles stored in the registry with metadata and active flag."""
        if not self.bundle_store.bundles_dir.is_dir():
            return []
        pointer = self.bundle_store._read_pointer() or {}
        active_id = pointer.get("active_bundle_id")

        bundles: list[dict[str, Any]] = []
        for entry in sorted(self.bundle_store.bundles_dir.iterdir()):
            if not entry.is_dir():
                continue
            if not (entry / "bundle_manifest.json").is_file():
                continue
            info = self.get_bundle_metadata(entry.name)
            info["is_active"] = entry.name == active_id
            bundles.append(info)

        bundles.sort(
            key=lambda b: (not b["is_active"], str(b.get("created_at") or "")),
            reverse=False,
        )
        # Keep active first, rest newest-first
        active_items = [b for b in bundles if b["is_active"]]
        other_items = sorted(
            [b for b in bundles if not b["is_active"]],
            key=lambda b: str(b.get("created_at") or ""),
            reverse=True,
        )
        return active_items + other_items

    def activate_bundle(self, bundle_id: str) -> dict[str, Any]:
        """Verify and switch the active bundle pointer atomically."""
        loaded = self.bundle_store.activate_bundle(bundle_id, device="cpu")
        self._bundle_meta_cache.pop(bundle_id, None)
        return {
            "active_bundle_id": loaded.bundle.bundle_id,
            "model_id": loaded.bundle.model_id,
            "threshold": loaded.decider.threshold,
        }

    # ------------------------------------------------------------------
    # Run listing & overview
    # ------------------------------------------------------------------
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

    def get_run_models(self, run_id: str) -> list[dict[str, Any]]:
        """Return chronological per-model telemetry summaries observed in a run."""
        if not self.db_path.is_file():
            return []
        with self._open_repo() as repo:
            rows = repo._conn.execute(
                """
                SELECT
                    bundle_id,
                    MIN(rowid) AS first_rowid,
                    MAX(rowid) AS last_rowid,
                    COUNT(*) AS total_count,
                    SUM(CASE WHEN decision = 'anomaly' THEN 1 ELSE 0 END) AS anomaly_count,
                    SUM(CASE WHEN decision = 'normal' THEN 1 ELSE 0 END) AS normal_count,
                    AVG(score) AS mean_score,
                    MAX(score) AS max_score,
                    MIN(threshold) AS min_threshold,
                    MAX(threshold) AS max_threshold,
                    AVG(latency_ns) AS mean_latency_ns
                FROM detection_results
                WHERE run_id = ?
                GROUP BY bundle_id
                ORDER BY first_rowid ASC
                """,
                (run_id,),
            ).fetchall()

        models: list[dict[str, Any]] = []
        running_start = 1
        for r in rows:
            bid = str(r["bundle_id"])
            total = int(r["total_count"] or 0)
            anom = int(r["anomaly_count"] or 0)
            norm = int(r["normal_count"] or 0)
            meta = self.get_bundle_metadata(bid)
            models.append(
                {
                    "bundle_id": bid,
                    "model_id": meta["model_id"],
                    "feature_profile": meta["feature_profile"],
                    "numeric_transform": meta["numeric_transform"],
                    "input_dim": meta["input_dim"],
                    "latent_dim": meta["latent_dim"],
                    "threshold_mode": meta["threshold_mode"],
                    "tiered_thresholds": meta["tiered_thresholds"],
                    "confidence_threshold_q95": meta["confidence_threshold_q95"],
                    "seq_start": running_start,
                    "seq_end": running_start + total - 1,
                    "total_count": total,
                    "anomaly_count": anom,
                    "normal_count": norm,
                    "anomaly_rate": (anom / total) if total > 0 else 0.0,
                    "anomaly_rate_pct": round((anom / total) * 100.0, 3) if total > 0 else 0.0,
                    "mean_score": float(r["mean_score"] or 0.0),
                    "max_score": float(r["max_score"] or 0.0),
                    "threshold": float(r["max_threshold"] or meta.get("threshold") or 0.0),
                    "min_threshold": float(r["min_threshold"] or 0.0),
                    "max_threshold": float(r["max_threshold"] or 0.0),
                    "mean_latency_ms": float(r["mean_latency_ns"] or 0.0) / 1e6,
                }
            )
            running_start += total
        return models

    def get_run_stream_bounds(
        self,
        run_id: str,
        *,
        bundle_id: str | None = None,
    ) -> dict[str, Any]:
        """Fast lightweight lookup of total records and model transition indices for stream controls."""
        if not self.db_path.is_file():
            return {"total_available": 0, "model_transitions": []}
        with self._open_repo() as repo:
            clauses = ["run_id = ?"]
            params: list[Any] = [run_id]
            if bundle_id is not None:
                clauses.append("bundle_id = ?")
                params.append(bundle_id)
            rows = repo._conn.execute(
                f"""
                SELECT bundle_id, MIN(rowid) AS first_rowid, COUNT(*) AS cnt, MAX(threshold) AS thr
                FROM detection_results
                WHERE {' AND '.join(clauses)}
                GROUP BY bundle_id
                ORDER BY first_rowid ASC
                """,
                params,
            ).fetchall()

        total = 0
        transitions: list[dict[str, Any]] = []
        running_idx = 1
        for r in rows:
            cnt = int(r["cnt"] or 0)
            bid = str(r["bundle_id"])
            if running_idx > 1:
                meta = self.get_bundle_metadata(bid)
                transitions.append(
                    {
                        "seq": running_idx,
                        "bundle_id": bid,
                        "model_id": meta["model_id"],
                        "threshold": float(r["thr"] or 0.0),
                    }
                )
            total += cnt
            running_idx += cnt
        return {"total_available": total, "model_transitions": transitions}

    # ------------------------------------------------------------------
    # Reactive streaming snapshot for circular & sliding bar charts
    # ------------------------------------------------------------------
    def get_streaming_snapshot(
        self,
        run_id: str,
        *,
        bundle_id: str | None = None,
        up_to_index: int | None = None,
        window_records: int = 3000,
        num_buckets: int = 24,
        tail_records: int = 60,
    ) -> dict[str, Any]:
        """Compute model-aware circular distributions and sliding-window bar buckets from SQLite WAL."""
        window_records = max(20, int(window_records))
        num_buckets = max(4, min(60, int(num_buckets)))
        tail_records = max(10, min(200, int(tail_records)))

        empty_payload: dict[str, Any] = {
            "source": "sqlite",
            "run_id": run_id,
            "filter_bundle_id": bundle_id,
            "total_available": 0,
            "cursor": 0,
            "window_start": 0,
            "window_end": 0,
            "active_model": None,
            "cumulative": {
                "total_detections": 0,
                "anomaly_count": 0,
                "normal_count": 0,
                "anomaly_rate": 0.0,
                "mean_score": 0.0,
                "max_score": 0.0,
                "mean_latency_ms": 0.0,
                "drift_count": 0,
                "activated_count": 0,
                "rejected_count": 0,
                "rolled_back_count": 0,
                "explanation_count": 0,
            },
            "window_summary": {
                "record_count": 0,
                "anomaly_count": 0,
                "normal_count": 0,
                "anomaly_rate": 0.0,
                "mean_score": 0.0,
                "p95_score": 0.0,
                "max_score": 0.0,
                "mean_latency_ms": 0.0,
                "latest_score": 0.0,
                "latest_threshold": 0.0,
                "latest_decision": "normal",
                "latest_record_id": None,
                "latest_decision_at": None,
            },
            "model_breakdown": [],
            "risk_tiers_window": _build_tier_rows({}, 0),
            "risk_tiers_cumulative": _build_tier_rows({}, 0),
            "sliding_buckets": [],
            "recent_flows": [],
            "model_transitions": [],
        }
        if not self.db_path.is_file():
            return empty_payload

        with self._open_repo() as repo:
            conn = repo._conn
            where_clauses = ["run_id = ?"]
            base_params: list[Any] = [run_id]
            if bundle_id is not None:
                where_clauses.append("bundle_id = ?")
                base_params.append(bundle_id)
            where_sql = " AND ".join(where_clauses)

            count_row = conn.execute(
                f"SELECT COUNT(*) AS cnt, MIN(rowid) AS min_id, MAX(rowid) AS max_id "
                f"FROM detection_results WHERE {where_sql}",
                base_params,
            ).fetchone()
            total_available = int(count_row["cnt"] or 0)
            if total_available == 0:
                return empty_payload

            if up_to_index is None or int(up_to_index) >= total_available:
                cursor = total_available
                cutoff_rowid = int(count_row["max_id"])
            else:
                cursor = max(1, int(up_to_index))
                cutoff_row = conn.execute(
                    f"SELECT rowid FROM detection_results WHERE {where_sql} "
                    f"ORDER BY rowid ASC LIMIT 1 OFFSET ?",
                    [*base_params, cursor - 1],
                ).fetchone()
                cutoff_rowid = int(cutoff_row["rowid"]) if cutoff_row else int(count_row["max_id"])

            # 1) Cumulative aggregates & per-model breakdown up to cutoff_rowid
            model_rows = conn.execute(
                f"""
                SELECT
                    bundle_id,
                    MIN(rowid) AS first_rowid,
                    MAX(rowid) AS last_rowid,
                    COUNT(*) AS cnt,
                    SUM(CASE WHEN decision = 'anomaly' THEN 1 ELSE 0 END) AS anom,
                    SUM(CASE WHEN decision = 'normal' THEN 1 ELSE 0 END) AS norm,
                    SUM(score) AS sum_score,
                    MAX(score) AS max_score,
                    MAX(threshold) AS max_threshold,
                    SUM(latency_ns) AS sum_latency_ns
                FROM detection_results
                WHERE {where_sql} AND rowid <= ?
                GROUP BY bundle_id
                ORDER BY first_rowid ASC
                """,
                [*base_params, cutoff_rowid],
            ).fetchall()

            cum_total = 0
            cum_anom = 0
            cum_norm = 0
            cum_sum_score = 0.0
            cum_max_score = 0.0
            cum_sum_lat_ns = 0.0
            model_breakdown: list[dict[str, Any]] = []
            model_transitions: list[dict[str, Any]] = []
            running_idx = 1
            seen_bundles: set[str] = set()

            for mr in model_rows:
                bid = str(mr["bundle_id"])
                seen_bundles.add(bid)
                cnt = int(mr["cnt"] or 0)
                anom = int(mr["anom"] or 0)
                norm = int(mr["norm"] or 0)
                s_score = float(mr["sum_score"] or 0.0)
                m_score = float(mr["max_score"] or 0.0)
                m_thr = float(mr["max_threshold"] or 0.0)
                s_lat = float(mr["sum_latency_ns"] or 0.0)
                meta = self.get_bundle_metadata(bid)

                cum_total += cnt
                cum_anom += anom
                cum_norm += norm
                cum_sum_score += s_score
                cum_max_score = max(cum_max_score, m_score)
                cum_sum_lat_ns += s_lat

                model_breakdown.append(
                    {
                        "bundle_id": bid,
                        "model_id": meta["model_id"],
                        "feature_profile": meta["feature_profile"],
                        "threshold_mode": meta["threshold_mode"],
                        "seq_start": running_idx,
                        "seq_end": running_idx + cnt - 1,
                        "total_count": cnt,
                        "anomaly_count": anom,
                        "normal_count": norm,
                        "anomaly_rate": (anom / cnt) if cnt > 0 else 0.0,
                        "anomaly_rate_pct": round((anom / cnt) * 100.0, 3) if cnt > 0 else 0.0,
                        "mean_score": (s_score / cnt) if cnt > 0 else 0.0,
                        "max_score": m_score,
                        "threshold": m_thr if m_thr > 0 else float(meta.get("threshold") or 0.0),
                        "mean_latency_ms": (s_lat / cnt) / 1e6 if cnt > 0 else 0.0,
                        "share_pct": 0.0,  # populated once cum_total is known
                    }
                )
                if running_idx > 1:
                    model_transitions.append(
                        {
                            "seq": running_idx,
                            "bundle_id": bid,
                            "model_id": meta["model_id"],
                            "threshold": m_thr,
                        }
                    )
                running_idx += cnt

            for mb in model_breakdown:
                mb["share_pct"] = round((mb["total_count"] / max(cum_total, 1)) * 100.0, 2)

            # 2) Fetch sliding window ending at cutoff_rowid using rowid B-tree backwards scan
            win_limit = min(window_records, cursor)
            min_rowid = int(count_row["min_id"])
            if bundle_id is None:
                win_rows_desc = conn.execute(
                    """
                    SELECT rowid, result_id, record_id, bundle_id, score, threshold,
                           decision, decision_at, latency_ns
                    FROM detection_results
                    WHERE rowid BETWEEN ? AND ? AND +run_id = ?
                    ORDER BY rowid DESC
                    LIMIT ?
                    """,
                    (min_rowid, cutoff_rowid, run_id, win_limit),
                ).fetchall()
            else:
                win_rows_desc = conn.execute(
                    """
                    SELECT rowid, result_id, record_id, bundle_id, score, threshold,
                           decision, decision_at, latency_ns
                    FROM detection_results
                    WHERE rowid BETWEEN ? AND ? AND +run_id = ? AND +bundle_id = ?
                    ORDER BY rowid DESC
                    LIMIT ?
                    """,
                    (min_rowid, cutoff_rowid, run_id, bundle_id, win_limit),
                ).fetchall()
            win_rows = list(reversed(win_rows_desc))
            window_end = cursor
            window_start = max(1, cursor - len(win_rows) + 1)

            # Determine active model at the leading edge of the stream
            latest_row = win_rows[-1]
            active_bid = str(latest_row["bundle_id"])
            active_meta = self.get_bundle_metadata(active_bid)
            active_threshold = float(latest_row["threshold"])
            active_model_info = {
                **active_meta,
                "threshold": active_threshold,
            }

            # 3) Cumulative risk tiers (SQL-aggregated using each bundle's model thresholds)
            cum_tier_counts: dict[str, int] = {k: 0 for k in RISK_TIER_ORDER}
            for mb in model_breakdown:
                bid = mb["bundle_id"]
                bmeta = self.get_bundle_metadata(bid)
                b_tiered = bmeta.get("tiered_thresholds")
                b_conf = bmeta.get("confidence_threshold_q95")
                b_thr = max(float(mb["threshold"]), 1e-12)
                if b_tiered:
                    low_cut = float(b_tiered["tau_low"])
                    mid_cut = float(b_tiered["tau_mid"])
                    high_cut = float(b_tiered["tau_high"])
                else:
                    low_cut = (
                        float(b_conf)
                        if (b_conf is not None and 0.0 < float(b_conf) < 0.70 * b_thr)
                        else 0.25 * b_thr
                    )
                    mid_cut = min(0.95 * b_thr, max(low_cut * 1.5, 0.70 * b_thr))
                    high_cut = b_thr

                tier_row = conn.execute(
                    """
                    SELECT
                        SUM(CASE WHEN decision = 'anomaly' OR score >= ? THEN 1 ELSE 0 END) AS t_red,
                        SUM(CASE WHEN decision != 'anomaly' AND score < ? AND score >= ? THEN 1 ELSE 0 END) AS t_orange,
                        SUM(CASE WHEN decision != 'anomaly' AND score < ? AND score >= ? THEN 1 ELSE 0 END) AS t_yellow,
                        SUM(CASE WHEN decision != 'anomaly' AND score < ? THEN 1 ELSE 0 END) AS t_safe
                    FROM detection_results
                    WHERE run_id = ? AND bundle_id = ? AND rowid <= ?
                    """,
                    (high_cut, high_cut, mid_cut, mid_cut, low_cut, low_cut, run_id, bid, cutoff_rowid),
                ).fetchone()
                cum_tier_counts["Kırmızı · Anomali"] += int(tier_row["t_red"] or 0)
                cum_tier_counts["Turuncu · Yüksek"] += int(tier_row["t_orange"] or 0)
                cum_tier_counts["Sarı · İzleme"] += int(tier_row["t_yellow"] or 0)
                cum_tier_counts["Güvenli"] += int(tier_row["t_safe"] or 0)

            # 4) Drift & update events up to cursor
            all_drifts = repo.list_drift_events(run_id=run_id, bundle_id=bundle_id)
            if bundle_id is None:
                active_drifts = [d for d in all_drifts if d.seq_end < cursor]
            else:
                active_drifts = all_drifts
            drift_seq_map = {d.drift_id: d.seq_end for d in all_drifts}

            all_updates = repo.list_update_events(run_id=run_id)
            activated_count = 0
            rejected_count = 0
            rolled_back_count = 0
            for upd in all_updates:
                in_scope = True
                if bundle_id is not None:
                    in_scope = upd.old_bundle_id == bundle_id or upd.candidate_id == bundle_id
                elif upd.drift_id and upd.drift_id in drift_seq_map:
                    in_scope = drift_seq_map[upd.drift_id] < cursor
                elif upd.status == "activated":
                    in_scope = upd.candidate_id in seen_bundles
                if not in_scope:
                    continue
                if upd.status == "activated":
                    activated_count += 1
                elif upd.status == "rejected":
                    rejected_count += 1
                elif upd.status == "rolled_back":
                    rolled_back_count += 1

            d_clauses = ["d.run_id = ?"]
            if bundle_id is not None:
                d_clauses.append("d.bundle_id = ?")
            d_where_sql = " AND ".join(d_clauses)
            exp_count = int(
                conn.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM explanations e
                    INNER JOIN detection_results d ON e.result_id = d.result_id
                    WHERE {d_where_sql} AND d.rowid <= ?
                    """,
                    [*base_params, cutoff_rowid],
                ).fetchone()[0]
            )

        # 5) Process sliding window buckets & recent flows in Python/NumPy
        win_n = len(win_rows)
        win_scores = np.array([float(r["score"]) for r in win_rows], dtype=np.float64)
        win_lat_ms = np.array([float(r["latency_ns"]) / 1e6 for r in win_rows], dtype=np.float64)
        win_anom_count = sum(1 for r in win_rows if r["decision"] == "anomaly")

        win_tier_counts: dict[str, int] = {k: 0 for k in RISK_TIER_ORDER}
        win_row_tiers: list[str] = []
        for r in win_rows:
            rmeta = self.get_bundle_metadata(str(r["bundle_id"]))
            tier = classify_risk_tier(
                float(r["score"]),
                float(r["threshold"]),
                str(r["decision"]),
                tiered_thresholds=rmeta.get("tiered_thresholds"),
                confidence_threshold_q95=rmeta.get("confidence_threshold_q95"),
            )
            win_tier_counts[tier] += 1
            win_row_tiers.append(tier)

        # Build sliding micro-batch buckets
        actual_buckets = min(num_buckets, win_n)
        idx_splits = np.array_split(np.arange(win_n), actual_buckets)
        sliding_buckets: list[dict[str, Any]] = []
        prev_dom_bundle: str | None = None
        drift_positions = [d.seq_end + 1 for d in active_drifts]

        for slot_idx, idxs in enumerate(idx_splits, start=1):
            if idxs.size == 0:
                continue
            i0 = int(idxs[0])
            i1 = int(idxs[-1])
            b_rows = win_rows[i0 : i1 + 1]
            b_tiers = win_row_tiers[i0 : i1 + 1]
            b_scores = win_scores[i0 : i1 + 1]
            b_lats = win_lat_ms[i0 : i1 + 1]

            seq_s = window_start + i0
            seq_e = window_start + i1
            rec_cnt = len(b_rows)
            b_anom = sum(1 for r in b_rows if r["decision"] == "anomaly")
            b_norm = rec_cnt - b_anom

            bundle_counts: dict[str, int] = defaultdict(int)
            for r in b_rows:
                bundle_counts[str(r["bundle_id"])] += 1
            dom_bundle = max(bundle_counts.items(), key=lambda kv: kv[1])[0]
            dom_meta = self.get_bundle_metadata(dom_bundle)
            b_thr = float(b_rows[-1]["threshold"])
            b_mean = float(np.mean(b_scores))
            b_p95 = float(np.percentile(b_scores, 95))
            b_max = float(np.max(b_scores))
            b_lat = float(np.mean(b_lats))

            b_drifts = sum(1 for dp in drift_positions if seq_s <= dp <= seq_e)
            model_changed = prev_dom_bundle is not None and dom_bundle != prev_dom_bundle
            prev_dom_bundle = dom_bundle

            b_safe = sum(1 for t in b_tiers if t == "Güvenli")
            b_yel = sum(1 for t in b_tiers if t == "Sarı · İzleme")
            b_ora = sum(1 for t in b_tiers if t == "Turuncu · Yüksek")
            b_red = sum(1 for t in b_tiers if t == "Kırmızı · Anomali")

            sliding_buckets.append(
                {
                    "slot": slot_idx,
                    "label": _format_seq_compact(seq_e),
                    "range_label": f"#{seq_s:,} – #{seq_e:,}",
                    "seq_start": seq_s,
                    "seq_end": seq_e,
                    "record_count": rec_cnt,
                    "normal_count": b_norm,
                    "anomaly_count": b_anom,
                    "anomaly_rate_pct": round((b_anom / rec_cnt) * 100.0, 2) if rec_cnt else 0.0,
                    "mean_score": b_mean,
                    "p95_score": b_p95,
                    "max_score": b_max,
                    "threshold": b_thr,
                    "score_ratio_pct": round((b_p95 / max(b_thr, 1e-12)) * 100.0, 1),
                    "mean_latency_ms": round(b_lat, 4),
                    "dominant_bundle_id": dom_bundle,
                    "dominant_model_id": dom_meta["model_id"],
                    "risk_safe": b_safe,
                    "risk_yellow": b_yel,
                    "risk_orange": b_ora,
                    "risk_red": b_red,
                    "drift_count": b_drifts,
                    "model_transition": model_changed,
                }
            )

        # Build latest individual flows tail
        tail_start_offset = max(0, win_n - tail_records)
        recent_flows: list[dict[str, Any]] = []
        for idx in range(tail_start_offset, win_n):
            r = win_rows[idx]
            sc = float(r["score"])
            thr = max(float(r["threshold"]), 1e-12)
            seq_num = window_start + idx
            recent_flows.append(
                {
                    "seq": seq_num,
                    "seq_label": f"#{seq_num:,}",
                    "result_id": str(r["result_id"]),
                    "record_id": str(r["record_id"]),
                    "bundle_id": str(r["bundle_id"]),
                    "score": sc,
                    "threshold": thr,
                    "ratio_pct": round((sc / thr) * 100.0, 1),
                    "decision": str(r["decision"]),
                    "risk_tier": win_row_tiers[idx],
                    "latency_ms": round(float(r["latency_ns"]) / 1e6, 4),
                    "decision_at": str(r["decision_at"]),
                }
            )

        return {
            "source": "sqlite",
            "run_id": run_id,
            "filter_bundle_id": bundle_id,
            "total_available": total_available,
            "cursor": cursor,
            "window_start": window_start,
            "window_end": window_end,
            "active_model": active_model_info,
            "cumulative": {
                "total_detections": cum_total,
                "anomaly_count": cum_anom,
                "normal_count": cum_norm,
                "anomaly_rate": (cum_anom / cum_total) if cum_total > 0 else 0.0,
                "mean_score": (cum_sum_score / cum_total) if cum_total > 0 else 0.0,
                "max_score": cum_max_score,
                "mean_latency_ms": (cum_sum_lat_ns / cum_total) / 1e6 if cum_total > 0 else 0.0,
                "drift_count": len(active_drifts),
                "activated_count": activated_count,
                "rejected_count": rejected_count,
                "rolled_back_count": rolled_back_count,
                "explanation_count": exp_count,
            },
            "window_summary": {
                "record_count": win_n,
                "anomaly_count": win_anom_count,
                "normal_count": win_n - win_anom_count,
                "anomaly_rate": (win_anom_count / win_n) if win_n > 0 else 0.0,
                "mean_score": float(np.mean(win_scores)),
                "p95_score": float(np.percentile(win_scores, 95)),
                "max_score": float(np.max(win_scores)),
                "mean_latency_ms": float(np.mean(win_lat_ms)),
                "latest_score": float(latest_row["score"]),
                "latest_threshold": active_threshold,
                "latest_decision": str(latest_row["decision"]),
                "latest_record_id": str(latest_row["record_id"]),
                "latest_decision_at": str(latest_row["decision_at"]),
            },
            "model_breakdown": model_breakdown,
            "risk_tiers_window": _build_tier_rows(win_tier_counts, win_n),
            "risk_tiers_cumulative": _build_tier_rows(cum_tier_counts, cum_total),
            "sliding_buckets": sliding_buckets,
            "recent_flows": recent_flows,
            "model_transitions": model_transitions,
        }

    # ------------------------------------------------------------------
    # Live PyTorch model scoring simulator (non-destructive, model-specific)
    # ------------------------------------------------------------------
    def _load_bundle_cached(self, bundle_id: str) -> LoadedBundle:
        if bundle_id not in self._loaded_bundle_cache:
            self._loaded_bundle_cache[bundle_id] = self.bundle_store.load_bundle(
                bundle_id, device="cpu"
            )
        return self._loaded_bundle_cache[bundle_id]

    def _get_cached_eval_matrix(self) -> tuple[np.ndarray, np.ndarray | None] | None:
        if self._eval_matrix_checked:
            return self._cached_eval_matrix
        self._eval_matrix_checked = True
        npz_path = self.artifacts_root / "experiments" / "m05_e6_conn_hist_log1p_matrices.npz"
        if npz_path.is_file():
            try:
                data = np.load(npz_path)
                if "ref" in data.files:
                    ref_mat = np.asarray(data["ref"], dtype=np.float32)
                    labels = (
                        np.asarray(data["ref_labels"])
                        if "ref_labels" in data.files
                        else None
                    )
                    self._cached_eval_matrix = (ref_mat, labels)
            except Exception:
                self._cached_eval_matrix = None
        return self._cached_eval_matrix

    def score_live_model_batch(
        self,
        bundle_id: str,
        *,
        offset: int = 0,
        batch_size: int = 40,
        attack_rate: float = 0.10,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Score an incoming batch of network traffic live using any registered bundle's Autoencoder."""
        batch_size = max(5, min(500, int(batch_size)))
        loaded = self._load_bundle_cached(bundle_id)
        input_dim = loaded.model.input_dim
        used_source = "synthetic_stream"
        true_labels: list[str] = []

        eval_pair = self._get_cached_eval_matrix()
        if eval_pair is not None and eval_pair[0].shape[1] == input_dim and eval_pair[0].shape[0] > 0:
            ref_mat, labels_arr = eval_pair
            n_ref = int(ref_mat.shape[0])
            # Pick chronological slice wrapping smoothly around reference traffic
            indices = (np.arange(batch_size) + int(offset)) % n_ref
            batch_mat = ref_mat[indices]
            used_source = "cicids2017_ref_stream"
            if labels_arr is not None:
                true_labels = [str(labels_arr[i]) for i in indices]
            else:
                true_labels = ["UNKNOWN"] * batch_size
        else:
            rng = np.random.default_rng(int(seed) + int(offset))
            ref_vec = np.asarray(loaded.transformer.reference_vector, dtype=np.float32)
            batch_mat = ref_vec + rng.normal(0.0, 0.35, size=(batch_size, input_dim)).astype(np.float32)
            n_attack = max(0, int(round(batch_size * float(attack_rate))))
            attack_mask = np.zeros(batch_size, dtype=bool)
            if n_attack > 0:
                atk_idx = rng.choice(batch_size, size=min(n_attack, batch_size), replace=False)
                attack_mask[atk_idx] = True
                # Inject realistic zero-day burst perturbation
                batch_mat[atk_idx] += rng.uniform(1.8, 4.5, size=(atk_idx.size, input_dim)).astype(np.float32)
            true_labels = ["ZERO_DAY_SIM" if flag else "BENIGN_SIM" for flag in attack_mask]

        t0 = perf_counter_ns()
        scores = loaded.scorer.score_batch(batch_mat, batch_size=min(128, batch_size))
        elapsed_ns = max(1, perf_counter_ns() - t0)
        per_flow_ms = (elapsed_ns / batch_size) / 1e6

        threshold = float(loaded.decider.threshold)
        tiered = loaded.decider.tiered_thresholds
        conf_q95 = float(loaded.decider.confidence_threshold_q95)
        now_iso = datetime.now(timezone.utc).isoformat()

        flows: list[dict[str, Any]] = []
        for i in range(batch_size):
            sc = float(scores[i])
            decision = loaded.decider.classify(sc)
            tier = classify_risk_tier(
                sc,
                threshold,
                decision,
                tiered_thresholds=tiered,
                confidence_threshold_q95=conf_q95,
            )
            seq_num = int(offset) + i + 1
            flows.append(
                {
                    "seq": seq_num,
                    "seq_label": f"#{seq_num:,}",
                    "result_id": f"live-{bundle_id[:8]}-{seq_num}",
                    "record_id": f"{used_source}:{seq_num} ({true_labels[i]})",
                    "bundle_id": bundle_id,
                    "model_id": loaded.bundle.model_id,
                    "score": sc,
                    "threshold": threshold,
                    "ratio_pct": round((sc / max(threshold, 1e-12)) * 100.0, 1),
                    "decision": decision,
                    "risk_tier": tier,
                    "latency_ms": round(per_flow_ms, 4),
                    "decision_at": now_iso,
                }
            )

        return {
            "bundle_id": bundle_id,
            "model_id": loaded.bundle.model_id,
            "source_kind": used_source,
            "flows": flows,
        }

    def build_snapshot_from_live_buffer(
        self,
        bundle_id: str,
        flows: list[dict[str, Any]],
        *,
        window_records: int = 480,
        num_buckets: int = 20,
        tail_records: int = 55,
    ) -> dict[str, Any]:
        """Convert an in-memory live-scored flow buffer into the unified dashboard snapshot schema."""
        meta = self.get_bundle_metadata(bundle_id)
        total = len(flows)
        if total == 0:
            return {
                "source": "live_model",
                "run_id": f"live:{bundle_id}",
                "filter_bundle_id": bundle_id,
                "total_available": 0,
                "cursor": 0,
                "window_start": 0,
                "window_end": 0,
                "active_model": meta,
                "cumulative": {
                    "total_detections": 0,
                    "anomaly_count": 0,
                    "normal_count": 0,
                    "anomaly_rate": 0.0,
                    "mean_score": 0.0,
                    "max_score": 0.0,
                    "mean_latency_ms": 0.0,
                    "drift_count": 0,
                    "activated_count": 0,
                    "rejected_count": 0,
                    "rolled_back_count": 0,
                    "explanation_count": 0,
                },
                "window_summary": {
                    "record_count": 0,
                    "anomaly_count": 0,
                    "normal_count": 0,
                    "anomaly_rate": 0.0,
                    "mean_score": 0.0,
                    "p95_score": 0.0,
                    "max_score": 0.0,
                    "mean_latency_ms": 0.0,
                    "latest_score": 0.0,
                    "latest_threshold": float(meta.get("threshold") or 0.0),
                    "latest_decision": "normal",
                    "latest_record_id": None,
                    "latest_decision_at": None,
                },
                "model_breakdown": [],
                "risk_tiers_window": _build_tier_rows({}, 0),
                "risk_tiers_cumulative": _build_tier_rows({}, 0),
                "sliding_buckets": [],
                "recent_flows": [],
                "model_transitions": [],
            }

        all_scores = np.array([float(f["score"]) for f in flows], dtype=np.float64)
        all_lats = np.array([float(f["latency_ms"]) for f in flows], dtype=np.float64)
        cum_anom = sum(1 for f in flows if f["decision"] == "anomaly")
        cum_tiers: dict[str, int] = {k: 0 for k in RISK_TIER_ORDER}
        by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for f in flows:
            cum_tiers[f["risk_tier"]] = cum_tiers.get(f["risk_tier"], 0) + 1
            by_model[str(f["bundle_id"])].append(f)

        model_breakdown = []
        for bid, grp in by_model.items():
            bmeta = self.get_bundle_metadata(bid)
            cnt = len(grp)
            anom = sum(1 for g in grp if g["decision"] == "anomaly")
            g_scores = [float(g["score"]) for g in grp]
            g_lats = [float(g["latency_ms"]) for g in grp]
            model_breakdown.append(
                {
                    "bundle_id": bid,
                    "model_id": bmeta["model_id"],
                    "feature_profile": bmeta["feature_profile"],
                    "threshold_mode": bmeta["threshold_mode"],
                    "seq_start": int(grp[0]["seq"]),
                    "seq_end": int(grp[-1]["seq"]),
                    "total_count": cnt,
                    "anomaly_count": anom,
                    "normal_count": cnt - anom,
                    "anomaly_rate": (anom / cnt) if cnt else 0.0,
                    "anomaly_rate_pct": round((anom / cnt) * 100.0, 3) if cnt else 0.0,
                    "mean_score": float(np.mean(g_scores)),
                    "max_score": float(np.max(g_scores)),
                    "threshold": float(grp[-1]["threshold"]),
                    "mean_latency_ms": float(np.mean(g_lats)),
                    "share_pct": round((cnt / total) * 100.0, 2),
                }
            )

        win_flows = flows[-max(10, int(window_records)) :]
        win_n = len(win_flows)
        win_scores = np.array([float(f["score"]) for f in win_flows], dtype=np.float64)
        win_lats = np.array([float(f["latency_ms"]) for f in win_flows], dtype=np.float64)
        win_anom = sum(1 for f in win_flows if f["decision"] == "anomaly")
        win_tiers: dict[str, int] = {k: 0 for k in RISK_TIER_ORDER}
        for f in win_flows:
            win_tiers[f["risk_tier"]] = win_tiers.get(f["risk_tier"], 0) + 1

        actual_buckets = min(max(4, int(num_buckets)), win_n)
        idx_splits = np.array_split(np.arange(win_n), actual_buckets)
        sliding_buckets = []
        prev_dom: str | None = None
        for slot_idx, idxs in enumerate(idx_splits, start=1):
            if idxs.size == 0:
                continue
            b_items = [win_flows[int(i)] for i in idxs]
            b_sc = win_scores[idxs]
            b_lt = win_lats[idxs]
            seq_s = int(b_items[0]["seq"])
            seq_e = int(b_items[-1]["seq"])
            rec_cnt = len(b_items)
            b_anom = sum(1 for it in b_items if it["decision"] == "anomaly")
            dom_bid = str(b_items[-1]["bundle_id"])
            dom_meta = self.get_bundle_metadata(dom_bid)
            b_thr = float(b_items[-1]["threshold"])
            b_p95 = float(np.percentile(b_sc, 95))
            sliding_buckets.append(
                {
                    "slot": slot_idx,
                    "label": _format_seq_compact(seq_e),
                    "range_label": f"#{seq_s:,} – #{seq_e:,}",
                    "seq_start": seq_s,
                    "seq_end": seq_e,
                    "record_count": rec_cnt,
                    "normal_count": rec_cnt - b_anom,
                    "anomaly_count": b_anom,
                    "anomaly_rate_pct": round((b_anom / rec_cnt) * 100.0, 2) if rec_cnt else 0.0,
                    "mean_score": float(np.mean(b_sc)),
                    "p95_score": b_p95,
                    "max_score": float(np.max(b_sc)),
                    "threshold": b_thr,
                    "score_ratio_pct": round((b_p95 / max(b_thr, 1e-12)) * 100.0, 1),
                    "mean_latency_ms": round(float(np.mean(b_lt)), 4),
                    "dominant_bundle_id": dom_bid,
                    "dominant_model_id": dom_meta["model_id"],
                    "risk_safe": sum(1 for it in b_items if it["risk_tier"] == "Güvenli"),
                    "risk_yellow": sum(1 for it in b_items if it["risk_tier"] == "Sarı · İzleme"),
                    "risk_orange": sum(1 for it in b_items if it["risk_tier"] == "Turuncu · Yüksek"),
                    "risk_red": sum(1 for it in b_items if it["risk_tier"] == "Kırmızı · Anomali"),
                    "drift_count": 0,
                    "model_transition": prev_dom is not None and dom_bid != prev_dom,
                }
            )
            prev_dom = dom_bid

        latest = flows[-1]
        active_meta = self.get_bundle_metadata(str(latest["bundle_id"]))
        active_meta["threshold"] = float(latest["threshold"])

        return {
            "source": "live_model",
            "run_id": f"live:{bundle_id}",
            "filter_bundle_id": bundle_id,
            "total_available": total,
            "cursor": total,
            "window_start": int(win_flows[0]["seq"]),
            "window_end": int(win_flows[-1]["seq"]),
            "active_model": active_meta,
            "cumulative": {
                "total_detections": total,
                "anomaly_count": cum_anom,
                "normal_count": total - cum_anom,
                "anomaly_rate": cum_anom / total,
                "mean_score": float(np.mean(all_scores)),
                "max_score": float(np.max(all_scores)),
                "mean_latency_ms": float(np.mean(all_lats)),
                "drift_count": 0,
                "activated_count": 0,
                "rejected_count": 0,
                "rolled_back_count": 0,
                "explanation_count": 0,
            },
            "window_summary": {
                "record_count": win_n,
                "anomaly_count": win_anom,
                "normal_count": win_n - win_anom,
                "anomaly_rate": win_anom / win_n,
                "mean_score": float(np.mean(win_scores)),
                "p95_score": float(np.percentile(win_scores, 95)),
                "max_score": float(np.max(win_scores)),
                "mean_latency_ms": float(np.mean(win_lats)),
                "latest_score": float(latest["score"]),
                "latest_threshold": float(latest["threshold"]),
                "latest_decision": str(latest["decision"]),
                "latest_record_id": str(latest["record_id"]),
                "latest_decision_at": str(latest["decision_at"]),
            },
            "model_breakdown": model_breakdown,
            "risk_tiers_window": _build_tier_rows(win_tiers, win_n),
            "risk_tiers_cumulative": _build_tier_rows(cum_tiers, total),
            "sliding_buckets": sliding_buckets,
            "recent_flows": flows[-max(10, int(tail_records)) :],
            "model_transitions": [],
        }

    # ------------------------------------------------------------------
    # Detections & XAI queries
    # ------------------------------------------------------------------
    def get_detections(
        self,
        run_id: str,
        *,
        decision: str | None = None,
        bundle_id: str | None = None,
        with_explanation_only: bool = False,
        limit: int = 500,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        with self._open_repo() as repo:
            rows = repo.query_detections(
                run_id=run_id,
                decision=decision,
                bundle_id=bundle_id,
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

    def get_model_xai_summary(
        self,
        run_id: str,
        *,
        bundle_id: str | None = None,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Aggregate Integrated Gradients contributions across explained anomalies in a run/model."""
        if not self.db_path.is_file():
            return {"explanation_count": 0, "features": []}

        with self._open_repo() as repo:
            clauses = ["d.run_id = ?", "e.status = 'completed'"]
            params: list[Any] = [run_id]
            if bundle_id is not None:
                clauses.append("d.bundle_id = ?")
                params.append(bundle_id)
            where_sql = " AND ".join(clauses)
            rows = repo._conn.execute(
                f"""
                SELECT e.contributions_json, d.bundle_id
                FROM explanations e
                INNER JOIN detection_results d ON e.result_id = d.result_id
                WHERE {where_sql}
                ORDER BY e.rowid DESC
                LIMIT 500
                """,
                params,
            ).fetchall()

        if not rows:
            return {"explanation_count": 0, "features": []}

        feature_groups_cache: dict[str, dict[str, list[str]] | None] = {}
        sums: dict[str, float] = defaultdict(float)
        abs_sums: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)

        for r in rows:
            bid = str(r["bundle_id"])
            if bid not in feature_groups_cache:
                fg = None
                meta = self.get_bundle_metadata(bid)
                prep_id = meta.get("preprocessing_id")
                if prep_id:
                    prep_path = self.bundle_store.preprocessing_dir / str(prep_id) / "preprocessing.json"
                    if prep_path.is_file():
                        try:
                            fg = json.loads(prep_path.read_text(encoding="utf-8")).get("feature_groups")
                        except Exception:
                            fg = None
                feature_groups_cache[bid] = fg

            raw_contrib = json.loads(r["contributions_json"])
            grouped = group_contributions(raw_contrib, feature_groups_cache[bid])
            for feat, val in grouped.items():
                fval = float(val)
                sums[feat] += fval
                abs_sums[feat] += abs(fval)
                counts[feat] += 1

        ranked = sorted(
            (
                {
                    "feature": feat,
                    "mean_contribution": sums[feat] / counts[feat],
                    "mean_abs_contribution": abs_sums[feat] / counts[feat],
                    "samples": counts[feat],
                }
                for feat in counts
            ),
            key=lambda item: item["mean_abs_contribution"],
            reverse=True,
        )[:top_k]

        return {"explanation_count": len(rows), "features": ranked}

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
        self._bundle_meta_cache.clear()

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

    # ------------------------------------------------------------------
    # Structured latest-model & False Positive benchmark loader
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_eval_entry(
        key: str,
        label: str,
        entry: dict[str, Any],
        *,
        short_name: str | None = None,
        description: str = "",
        is_latest: bool = False,
        dataset_name: str = "CICIDS2017",
    ) -> dict[str, Any] | None:
        ref = entry.get("reference_validation")
        if not isinstance(ref, dict):
            return None
        pzt = entry.get("previous_distribution_test") or {}
        cm = ref.get("confusion_matrix") or {}
        pzt_cm = pzt.get("confusion_matrix") or {}

        tp = int(cm.get("tp", 0))
        fp = int(cm.get("fp", 0))
        tn = int(cm.get("tn", 0))
        fn = int(cm.get("fn", 0))
        total_flagged = tp + fp

        pzt_fp = int(pzt_cm.get("fp", 0))
        pzt_tn = int(pzt_cm.get("tn", 0))
        pzt_total = int(pzt.get("total_records", pzt_fp + pzt_tn))
        pzt_fpr_pct = (
            float(pzt["false_positive_rate"]) * 100.0
            if pzt.get("false_positive_rate") is not None
            else ((pzt_fp / pzt_total) * 100.0 if pzt_total > 0 else 0.0)
        )

        # Normalize alarm tier breakdown
        tier_labels = (
            ("red", "Kırmızı · Kritik"),
            ("orange", "Turuncu · Kaynak Burst"),
            ("orange_ddos", "Turuncu · DDoS Burst"),
            ("yellow", "Sarı · Yoğun Burst"),
            ("normal", "Normal (Alarm Yok)"),
        )
        raw_tiers = ref.get("tier_breakdown") or {}
        tier_rows: list[dict[str, Any]] = []
        for tkey, tlbl in tier_labels:
            tinfo = raw_tiers.get(tkey)
            if not isinstance(tinfo, dict):
                continue
            t_tot = int(tinfo.get("total", 0))
            if tkey == "normal":
                # In evaluator JSON, under "normal", tp=missed attacks (FN) and fp=true normals (TN)
                t_tp = 0
                t_fp = 0
                t_missed = int(tinfo.get("tp", 0))
                t_tn = int(tinfo.get("fp", 0))
                tier_rows.append(
                    {
                        "tier_key": tkey,
                        "tier": tlbl,
                        "total": t_tot,
                        "tp": t_tp,
                        "fp": t_fp,
                        "tn": t_tn,
                        "missed": t_missed,
                        "fp_share_pct": 0.0,
                    }
                )
            else:
                t_tp = int(tinfo.get("tp", 0))
                t_fp = int(tinfo.get("fp", 0))
                tier_rows.append(
                    {
                        "tier_key": tkey,
                        "tier": tlbl,
                        "total": t_tot,
                        "tp": t_tp,
                        "fp": t_fp,
                        "tn": 0,
                        "missed": 0,
                        "fp_share_pct": round((t_fp / t_tot) * 100.0, 2) if t_tot > 0 else 0.0,
                    }
                )

        # Normalize attack-type breakdown
        attack_rows: list[dict[str, Any]] = []
        for atk_name, ainfo in (ref.get("attack_type_results") or {}).items():
            if not isinstance(ainfo, dict):
                continue
            a_tot = int(ainfo.get("total", 0))
            a_det = int(ainfo.get("detected", 0))
            a_miss = int(ainfo.get("missed", max(0, a_tot - a_det)))
            a_rate = float(ainfo.get("detection_rate", (a_det / a_tot) if a_tot > 0 else 0.0)) * 100.0
            attack_rows.append(
                {
                    "attack_type": str(atk_name),
                    "total": a_tot,
                    "detected": a_det,
                    "missed": a_miss,
                    "detection_rate_pct": round(a_rate, 2),
                }
            )
        attack_rows.sort(key=lambda r: r["total"], reverse=True)

        thresholds = (
            entry.get("thresholds_by_protocol")
            or entry.get("thresholds")
            or ref.get("final_thresholds")
            or ref.get("tiered_thresholds")
        )

        return {
            "key": key,
            "short_name": short_name or key,
            "name": label,
            "description": description,
            "dataset": dataset_name,
            "is_latest": is_latest,
            "total_records": int(ref.get("total_records", tp + fp + tn + fn)),
            "normal_records": int(ref.get("normal_records", tn + fp)),
            "attack_records": int(ref.get("attack_records", tp + fn)),
            "total_anomalies_flagged": total_flagged,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "pzt_total": pzt_total,
            "pzt_fp": pzt_fp,
            "pzt_tn": pzt_tn,
            "pzt_fpr_pct": round(pzt_fpr_pct, 3),
            "fpr_pct": round(float(ref.get("false_positive_rate") or 0.0) * 100.0, 3),
            "fnr_pct": round(float(ref.get("false_negative_rate") or 0.0) * 100.0, 3),
            "recall_pct": round(float(ref.get("recall") or 0.0) * 100.0, 2),
            "precision_pct": round(float(ref.get("precision") or 0.0) * 100.0, 2),
            "accuracy_pct": round(float(ref.get("accuracy") or 0.0) * 100.0, 3),
            "f1_score": round(float(ref.get("f1_score") or 0.0), 4),
            "roc_auc": round(float(ref.get("roc_auc") or 0.0), 4),
            "pr_auc": round(float(ref.get("pr_auc") or 0.0), 4),
            "activations": ref.get("activations"),
            "rejections": ref.get("rejections"),
            "burst_freezes": ref.get("burst_freezes"),
            "tiered_updates": ref.get("tiered_updates"),
            "stream_ms_per_record": ref.get("stream_ms_per_record"),
            "tier_breakdown": tier_rows,
            "attack_types": attack_rows,
            "thresholds": thresholds,
        }

    def get_model_benchmarks(self) -> dict[str, Any]:
        """Load structured evaluation metrics (anomalies, FP/FPR, F1, Recall, attack breakdown)."""
        reports_dir = self.experiments_root / "reports"
        studies: list[dict[str, Any]] = []

        # 1) Latest study: CICIDS2017 FPR Reduction (Method 2 — 4c Proto+SPOT+Mahal)
        fpr_path = reports_dir / "fpr_reduction_study" / "metrics.json"
        if fpr_path.is_file():
            try:
                raw = json.loads(fpr_path.read_text(encoding="utf-8"))
                name_map = [
                    (
                        "t4c_combo_all3",
                        "★ Üçlü Akıllı Koruma",
                        "En Son Model · Üçlü Akıllı Koruma",
                        "En güncel ve en dengeli güvenlik modelimiz. Farklı ağ bağlantı türlerini ayrı kurallarla inceler, nadir ani sıçramaları süzer ve normal trafiği derinlemesine tanır. Gerçek saldırıların neredeyse tamamını yakalarken yanlış alarmları yarıya yakın azaltır.",
                        True,
                    ),
                    (
                        "t4a_combo_proto_spot",
                        "Protokol + Uç Değer",
                        "Protokol ve Uç Değer Koruması",
                        "Her bağlantı türü için ayrı alarm sınırı belirler ve yalnızca gerçekten olağandışı yüksek hareketleri işaretler. Saldırı gününde en az yanlış alarm üreten modeldir.",
                        False,
                    ),
                    (
                        "t4b_combo_proto_dspot",
                        "Protokol + Kayan Sınır",
                        "Protokol ve Kayan Sınır Koruması",
                        "Bağlantı türüne özel kuralları, trafik değiştikçe kendi kendine esneyen bir alarm sınırıyla birleştirir. Sakin normal trafikte en düşük yanlış alarm sayısına ulaşır.",
                        False,
                    ),
                    (
                        "t1b_per_proto_floored",
                        "Güvenli Protokol Ayrımı",
                        "Güvenli Protokol Ayrımı",
                        "Web, ses/video ve diğer bağlantı türlerini aynı kefeye koymak yerine her birine ayrı alarm sınırı uygular ve aşırı hassaslaşmayı önleyen bir güvenlik tabanı kullanır.",
                        False,
                    ),
                    (
                        "t2b_dspot_1e4",
                        "Kayan Uç Değer",
                        "Kayan Uç Değer Koruması",
                        "Son gelen ağ trafiğine bakarak olağandışı ani sıçramalar için alarm sınırını sürekli yeniler. Saldırıların neredeyse tamamını yakalar.",
                        False,
                    ),
                    (
                        "t2a_spot_1e4",
                        "Sabit Uç Değer",
                        "Sabit Uç Değer Koruması",
                        "Normal trafikte çok nadir görülen en yüksek değerleri hesaplayarak sabit bir kritik alarm sınırı belirler.",
                        False,
                    ),
                    (
                        "baseline_static_mse",
                        "Sabit Temel Model",
                        "Sabit Temel Model",
                        "Başlangıçta öğrendiği normal trafik kurallarını hiç değiştirmeden kullanan temel karşılaştırma modelidir.",
                        False,
                    ),
                    (
                        "baseline_tam_adaptif",
                        "Tam Uyumlu Model",
                        "Ana Sistem · Tam Uyumlu Model",
                        "Ağ trafiği zamanla değiştiğinde kendini ve alarm sınırlarını otomatik güncelleyen ana modelimizdir. En yüksek saldırı yakalama oranlarından birine ulaşır.",
                        False,
                    ),
                    (
                        "t3a_mahal_mse_25",
                        "Derin Benzerlik Analizi",
                        "Derin Benzerlik ve Hata Analizi",
                        "Bir bağlantının hem dış değerlerine hem de yapay zekanın iç değerlendirmesindeki normalden uzaklığına bakarak şüpheli davranışları ayırt eder.",
                        False,
                    ),
                    (
                        "t3b_dagmm_gmm8",
                        "Çoklu Grup Analizi",
                        "Çoklu Trafik Grubu Analizi",
                        "Normal ağ trafiğini 8 farklı kullanım grubuna ayırarak inceler. En fazla saldırıyı yakalar ancak diğerlerine göre daha fazla yanlış alarm üretebilir.",
                        False,
                    ),
                    (
                        "t1a_per_proto_naive",
                        "Ham Protokol Ayrımı",
                        "Ham Protokol Ayrımı (Korumasız Deney)",
                        "Güvenlik tabanı olmadan her bağlantı türüne kendi sınırını veren test modelidir; alt sınır korumasının neden gerekli olduğunu gösterir.",
                        False,
                    ),
                ]
                models = []
                for k, short_lbl, full_lbl, desc, latest in name_map:
                    if k in raw:
                        norm = self._normalize_eval_entry(
                            k,
                            full_lbl,
                            raw[k],
                            short_name=short_lbl,
                            description=desc,
                            is_latest=latest,
                            dataset_name="CICIDS2017",
                        )
                        if norm:
                            models.append(norm)
                if models:
                    studies.append(
                        {
                            "study_id": "cicids2017_fpr",
                            "label": "CICIDS2017 · En Son Modeller (Yanlış Alarm Azaltma)",
                            "dataset": "CICIDS2017 (Salı · 445.892 kayıt)",
                            "default_model_key": models[0]["key"],
                            "models": models,
                        }
                    )
            except Exception:
                pass

        # 2) CICIDS2017 Adaptive Tiered Thresholds study
        att_path = reports_dir / "adaptive_tiered_thresholds" / "metrics.json"
        if att_path.is_file():
            try:
                raw = json.loads(att_path.read_text(encoding="utf-8"))
                att_labels = [
                    (
                        "tam_adapt_median",
                        "★ Tam Uyumlu (Orta Değer)",
                        "Ana Sistem · Tam Uyumlu Model",
                        "Ağ trafiği zamanla değiştikçe hem yapay zekayı hem de üç seviyeli alarm sınırlarını otomatik olarak yeniden ayarlayan ana sistemdir.",
                        True,
                    ),
                    (
                        "tam_adapt_hybrid",
                        "Tam Uyumlu (Karma)",
                        "Tam Uyumlu Model (Karma Sınır)",
                        "Alarm sınırlarını hem ortalama trafik eğilimine hem de en yüksek normal örneklere bakarak güncelleyen karma seçenektir.",
                        False,
                    ),
                    (
                        "tam_sabit",
                        "Tam Model (Sabit Sınır)",
                        "Tam Model (Sabit Alarm Sınırı)",
                        "Yapay zeka kendini yenilerken üç seviyeli alarm sınırlarını başlangıçtaki sabit düzeyde korur.",
                        False,
                    ),
                    (
                        "dengeli_adapt_median",
                        "Dengeli Uyumlu (Orta Değer)",
                        "Dengeli Uyumlu Model",
                        "Yanlış alarmları daha düşük tutmaya odaklanan, kendini otomatik güncelleyen dengeli güvenlik profilidir.",
                        False,
                    ),
                    (
                        "dengeli_adapt_hybrid",
                        "Dengeli Uyumlu (Karma)",
                        "Dengeli Uyumlu Model (Karma Sınır)",
                        "Yanlış alarmı azaltmayı hedefleyen karma güncellemeli dengeli güvenlik profilidir.",
                        False,
                    ),
                    (
                        "dengeli_sabit",
                        "Dengeli Model (Sabit Sınır)",
                        "Dengeli Model (Sabit Alarm Sınırı)",
                        "Daha temkinli ve sabit alarm sınırlarıyla çalışan dengeli karşılaştırma profilidir.",
                        False,
                    ),
                ]
                models = []
                for k, short_lbl, full_lbl, desc, latest in att_labels:
                    if k in raw:
                        norm = self._normalize_eval_entry(
                            k,
                            full_lbl,
                            raw[k],
                            short_name=short_lbl,
                            description=desc,
                            is_latest=latest,
                            dataset_name="CICIDS2017",
                        )
                        if norm:
                            models.append(norm)
                for k, v in raw.items():
                    if not any(m["key"] == k for m in models) and isinstance(v, dict):
                        readable = k.replace("_", " ").title()
                        norm = self._normalize_eval_entry(
                            k,
                            readable,
                            v,
                            short_name=readable,
                            description="Karşılaştırma amacıyla test edilmiş alternatif güvenlik profili.",
                            is_latest=False,
                            dataset_name="CICIDS2017",
                        )
                        if norm:
                            models.append(norm)
                if models:
                    studies.append(
                        {
                            "study_id": "cicids2017_adaptive",
                            "label": "CICIDS2017 · Kendini Güncelleyen Profiller",
                            "dataset": "CICIDS2017 (Salı · 445.892 kayıt)",
                            "default_model_key": models[0]["key"],
                            "models": models,
                        }
                    )
            except Exception:
                pass

        # 3) UNSW-NB15 2-day evaluation study
        unsw_path = reports_dir / "unsw_nb15_2days" / "metrics.json"
        if unsw_path.is_file():
            try:
                raw = json.loads(unsw_path.read_text(encoding="utf-8"))
                profs = raw.get("profiles") or {}
                unsw_labels = [
                    (
                        "tam_adaptif_median",
                        "★ Tam Uyumlu (İkinci Ağ)",
                        "Tam Uyumlu Model · UNSW-NB15",
                        "Farklı bir gerçek ağ veri setinde 9 ayrı saldırı türüne karşı test edilen, zamanla kendini güncelleyen ana güvenlik modelimizdir.",
                        True,
                    ),
                    (
                        "dengeli_adaptif_median",
                        "Dengeli Uyumlu (İkinci Ağ)",
                        "Dengeli Uyumlu Model · UNSW-NB15",
                        "İkinci ağ veri setinde yanlış alarmları daha düşük tutmaya odaklanan dengeli güvenlik modelidir.",
                        False,
                    ),
                    (
                        "uc_basamak_dengeli",
                        "Üç Kademeli Sabit (İkinci Ağ)",
                        "Üç Kademeli Sabit Model · UNSW-NB15",
                        "İkinci ağ veri setinde sabit üç seviyeli (Kırmızı/Turuncu/Sarı) alarm sistemiyle çalışan modeldir.",
                        False,
                    ),
                    (
                        "eski_m05",
                        "Tek Sınırlı Eski Model",
                        "Tek Sınırlı Eski Model · UNSW-NB15",
                        "Üç seviyeli onay mekanizması eklenmeden önceki tek alarmlı eski sistemin karşılaştırma sonucudur.",
                        False,
                    ),
                ]
                models = []
                for k, short_lbl, full_lbl, desc, latest in unsw_labels:
                    if k in profs:
                        norm = self._normalize_eval_entry(
                            k,
                            full_lbl,
                            profs[k],
                            short_name=short_lbl,
                            description=desc,
                            is_latest=latest,
                            dataset_name="UNSW-NB15",
                        )
                        if norm:
                            models.append(norm)
                if models:
                    studies.append(
                        {
                            "study_id": "unsw_nb15",
                            "label": "UNSW-NB15 · İkinci Ağ Veri Seti Testi",
                            "dataset": "UNSW-NB15 (2. Gün · 1.036.218 kayıt)",
                            "default_model_key": models[0]["key"],
                            "models": models,
                        }
                    )
            except Exception:
                pass

        latest_model = studies[0]["models"][0] if studies and studies[0]["models"] else None
        return {
            "has_benchmarks": len(studies) > 0,
            "latest_model": latest_model,
            "studies": studies,
        }

    def get_adaptive_threshold_profiles(self) -> dict[str, Any]:
        """Load step-by-step adaptive threshold histories and tier breakdowns for the UI module."""
        path = self.experiments_root / "reports" / "adaptive_tiered_thresholds" / "metrics.json"
        if not path.is_file():
            return {"has_data": False, "profiles": []}

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {"has_data": False, "profiles": []}

        reason_tr_map = {
            "initial": "Başlangıç Kalibrasyonu",
            "model_adaptation_recalibration": "Model Yenilendi · Sınırlar Güncellendi",
            "drift_tiered_threshold_adaptation": "Trafik Değişti · Sınırlar Uyarlandı",
        }

        profile_specs = [
            (
                "tam_adapt_median",
                "★ Tam Uyumlu (Orta Değer)",
                "Ana Sistem · Kendini Güncelleyen Üç Kademeli Alarm",
                "Ağ trafiği zamanla değiştiğinde hem yapay zekayı hem de Yeşil, Sarı, Turuncu ve Kırmızı alarm sınırlarını otomatik olarak yeniden ayarlar. Saldırı anında güncellemeyi dondurarak sistemin zehirlenmesini engeller.",
                True,
            ),
            (
                "dengeli_adapt_median",
                "Dengeli Uyumlu (Orta Değer)",
                "Dengeli Sistem · Düşük Yanlış Alarmlı Uyumlu Sınırlar",
                "Yanlış alarmları daha düşük tutmak için başlangıç sınırlarını biraz daha geniş tutar; trafik değiştikçe tüm renk sınırlarını dengeli biçimde günceller.",
                True,
            ),
            (
                "dengeli_only_thr",
                "Sadece Uyumlu Sınır",
                "Sabit Model · Sadece Kendini Güncelleyen Sınırlar",
                "Yapay zeka ağırlıklarını hiç değiştirmeden yalnızca Yeşil, Sarı, Turuncu ve Kırmızı alarm sınırlarını güncelleyerek ağ değişimine uyum sağlar.",
                True,
            ),
            (
                "tam_adapt_hybrid",
                "Tam Uyumlu (Karma)",
                "Karma Güncellemeli Üç Kademeli Alarm",
                "Alarm sınırlarını hem ortalama trafik eğilimine hem de en yüksek normal örneklere bakarak birlikte uyarlar.",
                True,
            ),
            (
                "dengeli_adapt_hybrid",
                "Dengeli Uyumlu (Karma)",
                "Dengeli Karma Güncellemeli Alarm",
                "Düşük yanlış alarm hedefli karma sınır güncelleme profilidir.",
                True,
            ),
            (
                "tam_sabit",
                "Tam Model (Sabit Sınır)",
                "Karşılaştırma · Hiç Değişmeyen Sabit Alarm Sınırları",
                "Alarm sınırlarının başlangıçtan sona hiç değişmediği sabit karşılaştırma profilidir; uyumlu sınırların farkını görmek için yer alır.",
                False,
            ),
            (
                "dengeli_sabit",
                "Dengeli Model (Sabit Sınır)",
                "Karşılaştırma · Sabit Dengeli Alarm Sınırları",
                "Sınırların sabit kaldığı dengeli karşılaştırma profilidir.",
                False,
            ),
        ]

        profiles: list[dict[str, Any]] = []
        for key, short_name, full_name, desc, is_adaptive in profile_specs:
            entry = raw.get(key)
            if not isinstance(entry, dict):
                continue

            splits_out: dict[str, Any] = {}
            for split_key, split_label in (
                ("reference_validation", "Salı · Saldırılı Gün (445.892 bağlantı)"),
                ("previous_distribution_test", "Pazartesi · Sakin Normal Gün (105.734 bağlantı)"),
            ):
                sp = entry.get(split_key)
                if not isinstance(sp, dict):
                    continue
                init_t = sp.get("initial_thresholds") or {}
                final_t = sp.get("final_thresholds") or {}
                init_h = float(init_t.get("tau_high") or 0.0)
                init_m = float(init_t.get("tau_mid") or 0.0)
                init_l = float(init_t.get("tau_low") or 0.0)

                hist_rows: list[dict[str, Any]] = []
                for idx, h in enumerate(sp.get("threshold_history") or []):
                    th = float(h.get("tau_high") or init_h)
                    tm = float(h.get("tau_mid") or init_m)
                    tl = float(h.get("tau_low") or init_l)
                    raw_reason = str(h.get("reason", "initial"))
                    hist_rows.append(
                        {
                            "step": idx,
                            "seq": int(h.get("seq", 0)),
                            "reason": raw_reason,
                            "reason_tr": reason_tr_map.get(raw_reason, raw_reason),
                            "tau_high": th,
                            "tau_mid": tm,
                            "tau_low": tl,
                            "rel_high_pct": round((th / max(init_h, 1e-12)) * 100.0, 2),
                            "rel_mid_pct": round((tm / max(init_m, 1e-12)) * 100.0, 2),
                            "rel_low_pct": round((tl / max(init_l, 1e-12)) * 100.0, 2),
                            "delta_high_pct": round(((th - init_h) / max(init_h, 1e-12)) * 100.0, 2),
                            "delta_mid_pct": round(((tm - init_m) / max(init_m, 1e-12)) * 100.0, 2),
                            "delta_low_pct": round(((tl - init_l) / max(init_l, 1e-12)) * 100.0, 2),
                        }
                    )

                tb = sp.get("tier_breakdown") or {}
                red_tot = int((tb.get("red") or {}).get("total", 0))
                ora_tot = int((tb.get("orange") or {}).get("total", 0)) + int(
                    (tb.get("orange_ddos") or {}).get("total", 0)
                )
                yel_tot = int((tb.get("yellow") or {}).get("total", 0))
                norm_tot = int((tb.get("normal") or {}).get("total", 0))
                cm = sp.get("confusion_matrix") or {}

                splits_out[split_key] = {
                    "split_key": split_key,
                    "label": split_label,
                    "total_records": int(sp.get("total_records", 0)),
                    "tp": int(cm.get("tp", 0)),
                    "fp": int(cm.get("fp", 0)),
                    "fn": int(cm.get("fn", 0)),
                    "tn": int(cm.get("tn", 0)),
                    "recall_pct": round(float(sp.get("recall") or 0.0) * 100.0, 2),
                    "fpr_pct": round(float(sp.get("false_positive_rate") or 0.0) * 100.0, 2),
                    "f1_score": round(float(sp.get("f1_score") or 0.0), 4),
                    "activations": int(sp.get("activations", 0)),
                    "rejections": int(sp.get("rejections", 0)),
                    "burst_freezes": int(sp.get("burst_freezes", 0)),
                    "tiered_updates": int(sp.get("tiered_updates", 0)),
                    "tiered_skips": int(sp.get("tiered_skips", 0)),
                    "initial_thresholds": {
                        "tau_high": init_h,
                        "tau_mid": init_m,
                        "tau_low": init_l,
                    },
                    "final_thresholds": {
                        "tau_high": float(final_t.get("tau_high") or init_h),
                        "tau_mid": float(final_t.get("tau_mid") or init_m),
                        "tau_low": float(final_t.get("tau_low") or init_l),
                    },
                    "zone_counts": {
                        "green": norm_tot,
                        "yellow": yel_tot,
                        "orange": ora_tot,
                        "red": red_tot,
                    },
                    "history": hist_rows,
                }

            if splits_out:
                profiles.append(
                    {
                        "key": key,
                        "short_name": short_name,
                        "name": full_name,
                        "description": desc,
                        "is_adaptive": is_adaptive,
                        "splits": splits_out,
                    }
                )

        return {"has_data": len(profiles) > 0, "profiles": profiles}
