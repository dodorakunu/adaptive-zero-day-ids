"""End-to-end unified IDS pipeline integrating M02-M08 and M10."""

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from hashlib import sha256
import json
import platform
import sys
from typing import Any
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from src.adaptation.model_adapter import AdaptationResult, ThresholdUpdateMode
from src.adaptation.validator import ValidationPolicy
from src.application.adaptive_model_pipeline import AdaptiveModelPipeline
from src.config_loader import validate_config
from src.contracts import ExperimentRun, FeatureVector, TrafficRecord
from src.explainability.integrated_gradients import IntegratedGradientsExplainer
from src.registry.bundle_store import BundleStore
from src.repository.sqlite_repository import SQLiteRepository
from src.threshold.adaptive_threshold import TieredAdaptationPolicy
from src.threshold.alarm_confirmation import (
    CausalTieredAlarmConfirmer,
    TieredConfirmationConfig,
)


def _config_sha256(config: Mapping[str, Any]) -> str:
    encoded = json.dumps(dict(config), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()


class UnifiedIDSPipeline:
    """Coordinate M02-M06 detection/adaptation, M07 XAI, M08 SQLite persistence, and M10 registry."""

    def __init__(
        self,
        *,
        bundle_store: BundleStore,
        repository: SQLiteRepository,
        config: Mapping[str, Any],
        run_id: str | None = None,
        bundle_id: str | None = None,
        policy: ValidationPolicy | None = None,
        threshold_mode: ThresholdUpdateMode = "recalibrated",
        adaptation_cooldown_records: int = 25_000,
        min_post_drift_samples: int | None = None,
        confidence_quantile: float | None = None,
        replay_mix_ratio: float = 1.5,
        alarm_confirmer: CausalTieredAlarmConfirmer | None = None,
        freeze_adaptation_on_confirmed_burst: bool | None = None,
        min_burst_alarms_to_freeze: int = 1,
        adaptive_tiered_thresholds: bool | None = None,
        tiered_policy: TieredAdaptationPolicy | None = None,
        explain_anomalies: bool = True,
        data_manifest: Mapping[str, Any] | None = None,
    ) -> None:
        validate_config(dict(config))
        self.config = dict(config)
        self.bundle_store = bundle_store
        self.repository = repository
        self.run_id = run_id or f"run-{uuid4().hex[:12]}"
        self.explain_anomalies = bool(explain_anomalies)
        self.data_manifest = dict(data_manifest) if data_manifest is not None else {}

        device = str(self.config["device"])
        loaded = (
            bundle_store.load_bundle(bundle_id, device=device)
            if bundle_id
            else bundle_store.load_active_bundle(device=device)
        )

        # Auto-activate 3-tier causal confirmer & burst freeze when bundle carries tiered_thresholds
        resolved_confirmer = alarm_confirmer
        if resolved_confirmer is None and loaded.decider.tiered_thresholds is not None:
            tier_cfg = TieredConfirmationConfig.from_threshold_metadata(loaded.decider.to_dict())
            resolved_confirmer = CausalTieredAlarmConfirmer(tier_cfg)

        if confidence_quantile is None:
            resolved_conf_q = float(loaded.decider.to_dict().get("confidence_quantile", 0.95))
        else:
            resolved_conf_q = float(confidence_quantile)

        if freeze_adaptation_on_confirmed_burst is None:
            resolved_freeze = resolved_confirmer is not None
        else:
            resolved_freeze = bool(freeze_adaptation_on_confirmed_burst)

        self.pipeline = AdaptiveModelPipeline(
            loaded_bundle=loaded,
            bundle_store=bundle_store,
            config=self.config,
            run_id=self.run_id,
            policy=policy,
            threshold_mode=threshold_mode,
            adaptation_cooldown_records=adaptation_cooldown_records,
            min_post_drift_samples=min_post_drift_samples,
            confidence_quantile=resolved_conf_q,
            replay_mix_ratio=replay_mix_ratio,
            alarm_confirmer=resolved_confirmer,
            freeze_adaptation_on_confirmed_burst=resolved_freeze,
            min_burst_alarms_to_freeze=min_burst_alarms_to_freeze,
            adaptive_tiered_thresholds=adaptive_tiered_thresholds,
            tiered_policy=tiered_policy,
        )
        self.explainer = IntegratedGradientsExplainer.from_loaded_bundle(
            self.pipeline.active_loaded, self.config
        )
        self.errors: list[dict[str, str]] = []
        self._register_run(metrics={})

    def _register_run(self, *, metrics: Mapping[str, Any]) -> None:
        env = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "device": str(self.config["device"]),
        }
        run = ExperimentRun(
            run_id=self.run_id,
            data_manifest=self.data_manifest,
            config_hash=_config_sha256(self.config),
            seed=int(self.config["seed"]),
            environment=env,
            metrics=dict(metrics),
        )
        self.repository.save_run(
            run,
            bundle_id=self.pipeline.active_loaded.bundle.bundle_id,
            created_at=datetime.now(timezone.utc),
        )

    def seed_replay_anchors(self, matrix: NDArray[np.floating]) -> int:
        return self.pipeline.seed_replay_anchors(matrix)

    def _refresh_explainer(self) -> None:
        self.explainer = IntegratedGradientsExplainer.from_loaded_bundle(
            self.pipeline.active_loaded, self.config
        )

    def process_records(
        self,
        records: Sequence[TrafficRecord],
        *,
        start_seq: int = 0,
        batch_flush_size: int = 500,
        max_explanations: int | None = None,
    ) -> dict[str, Any]:
        """Run M02-M08 chronologically over TrafficRecords with per-record error isolation."""
        det_buffer = []
        exp_buffer = []
        explanations_done = 0
        seq = start_seq

        for record in records:
            try:
                fvec = self.pipeline.active_loaded.transformer.transform_record(record)
            except ValueError as exc:
                self.errors.append(
                    {"record_id": record.record_id, "stage": "M02", "error": str(exc)}
                )
                continue

            out = self.pipeline.process_feature_vector(fvec, seq=seq)
            seq += 1

            det = out["detection"]
            det_buffer.append(det)

            if out["drift_event"] is not None:
                self.repository.save_drift_event(out["drift_event"], run_id=self.run_id)

            if out["update_event"] is not None:
                self.repository.save_update_event(out["update_event"], run_id=self.run_id)
                if out["update_event"].status == "activated":
                    self._refresh_explainer()

            if (
                det.decision == "anomaly"
                and self.explain_anomalies
                and self.explainer.enabled
                and (max_explanations is None or explanations_done < max_explanations)
            ):
                explanation = self.explainer.explain(fvec, result_id=det.result_id, fail_safe=True)
                exp_buffer.append(explanation)
                explanations_done += 1

            if len(det_buffer) >= batch_flush_size:
                self.repository.save_detections(det_buffer)
                det_buffer.clear()
            if len(exp_buffer) >= batch_flush_size:
                self.repository.save_explanations(exp_buffer)
                exp_buffer.clear()

        if det_buffer:
            self.repository.save_detections(det_buffer)
        if exp_buffer:
            self.repository.save_explanations(exp_buffer)

        summary = self.summary()
        self._register_run(metrics=summary)
        return summary

    def process_matrix(
        self,
        matrix: NDArray[np.floating],
        *,
        start_seq: int = 0,
        batch_size: int = 128,
        record_ids: Sequence[str] | None = None,
        max_explanations: int = 200,
        timestamps_us: Sequence[int] | NDArray[np.integer] | None = None,
        source_ips: Sequence[str] | NDArray[np.str_] | None = None,
        dst_ips: Sequence[str] | NDArray[np.str_] | None = None,
        dst_ports: Sequence[int] | NDArray[np.integer] | None = None,
        protocols: Sequence[int] | NDArray[np.integer] | None = None,
    ) -> dict[str, Any]:
        """Run causal micro-batched streaming and persist full telemetry + XAI to SQLite WAL."""
        stream_out = self.pipeline.process_matrix(
            matrix,
            start_seq=start_seq,
            batch_size=batch_size,
            record_ids=record_ids,
            keep_detections=True,
            timestamps_us=timestamps_us,
            source_ips=source_ips,
            dst_ips=dst_ips,
            dst_ports=dst_ports,
            protocols=protocols,
        )

        self.repository.save_detections(stream_out["detections"])
        for ev in stream_out["drift_events"]:
            self.repository.save_drift_event(ev, run_id=self.run_id)
        for upd in stream_out["update_events"]:
            self.repository.save_update_event(upd, run_id=self.run_id)

        # Refresh explainer to the latest active bundle and explain top anomalies up to cap
        self._refresh_explainer()
        if self.explain_anomalies and self.explainer.enabled and max_explanations > 0:
            arr = np.asarray(matrix, dtype=np.float32)
            anomaly_indices = np.flatnonzero(stream_out["decisions"])
            if anomaly_indices.size > 0:
                # Prioritize highest anomaly scores when capped
                if anomaly_indices.size > max_explanations:
                    top_order = np.argsort(stream_out["scores"][anomaly_indices])[::-1][:max_explanations]
                    selected_indices = np.sort(anomaly_indices[top_order])
                else:
                    selected_indices = anomaly_indices

                exp_buffer = []
                prep_id = self.pipeline.active_loaded.bundle.preprocessing_id
                feature_names = self.pipeline.active_loaded.transformer.feature_names
                for idx in selected_indices:
                    det = stream_out["detections"][int(idx)]
                    fvec = FeatureVector(
                        record_id=det.record_id,
                        preprocessing_id=prep_id,
                        feature_names=feature_names,
                        feature_values=arr[int(idx)],
                    )
                    exp_buffer.append(
                        self.explainer.explain(fvec, result_id=det.result_id, fail_safe=True)
                    )
                self.repository.save_explanations(exp_buffer)

        summary = self.summary()
        summary["inference_seconds"] = stream_out["inference_seconds"]
        summary["total_seconds"] = stream_out["total_seconds"]
        self._register_run(metrics=summary)
        return summary

    def rollback(self, *, reason: str = "operator_rollback") -> AdaptationResult:
        """Roll back active bundle atomically, persist UpdateEvent, and refresh XAI explainer."""
        result = self.pipeline.rollback(reason=reason)
        self.repository.save_update_event(result.event, run_id=self.run_id)
        self._refresh_explainer()
        return result

    def summary(self) -> dict[str, Any]:
        return {
            "pipeline": self.pipeline.summary(),
            "repository": self.repository.run_summary(self.run_id),
            "error_count": len(self.errors),
        }
