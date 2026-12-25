"""Unified chronological pipeline integrating M02, M03, M04, M05, M06, and M10."""

from collections.abc import Mapping, Sequence
from time import perf_counter_ns
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.adaptation.model_adapter import AdaptationResult, ModelAdapter, ThresholdUpdateMode
from src.adaptation.replay_buffer import ReplayBuffer
from src.adaptation.sample_pool import AdaptationSamplePool
from src.adaptation.validator import ValidationPolicy
from src.config_loader import validate_config
from src.contracts import DriftEvent, FeatureVector, TrafficRecord
from src.drift.adwin_detector import ADWINDetector
from src.registry.bundle_store import BundleStore, LoadedBundle
from src.threshold.alarm_confirmation import CausalTieredAlarmConfirmer
from src.threshold.sample_selector import ConfidenceSampleSelector


class AdaptiveModelPipeline:
    """Chronological anomaly detection with drift-triggered safe model adaptation (M03-M06, M10)."""

    def __init__(
        self,
        *,
        loaded_bundle: LoadedBundle,
        bundle_store: BundleStore,
        config: Mapping[str, Any],
        run_id: str = "run-adaptive-001",
        replay_buffer: ReplayBuffer | None = None,
        adapter: ModelAdapter | None = None,
        drift_detector: ADWINDetector | None = None,
        policy: ValidationPolicy | None = None,
        threshold_mode: ThresholdUpdateMode = "recalibrated",
        min_post_drift_samples: int | None = None,
        adaptation_cooldown_records: int = 25_000,
        rejection_cooldown_records: int | None = None,
        confidence_quantile: float = 0.95,
        replay_mix_ratio: float = 1.0,
        alarm_confirmer: CausalTieredAlarmConfirmer | None = None,
        freeze_adaptation_on_confirmed_burst: bool = False,
        min_burst_alarms_to_freeze: int = 1,
    ) -> None:
        validate_config(dict(config))
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if type(adaptation_cooldown_records) is not int or adaptation_cooldown_records < 0:
            raise ValueError("adaptation_cooldown_records must be a non-negative integer")

        self.config = dict(config)
        self.bundle_store = bundle_store
        self.active_loaded = loaded_bundle
        self.run_id = run_id

        self.min_post_drift_samples = (
            int(self.config["threshold_min_samples"])
            if min_post_drift_samples is None
            else int(min_post_drift_samples)
        )
        if self.min_post_drift_samples <= 0:
            raise ValueError("min_post_drift_samples must be a positive integer")

        self.adaptation_cooldown_records = adaptation_cooldown_records
        if rejection_cooldown_records is None:
            self.rejection_cooldown_records = min(adaptation_cooldown_records, 4096)
        else:
            if type(rejection_cooldown_records) is not int or rejection_cooldown_records < 0:
                raise ValueError("rejection_cooldown_records must be a non-negative integer")
            self.rejection_cooldown_records = rejection_cooldown_records

        self.replay_buffer = (
            replay_buffer
            if replay_buffer is not None
            else ReplayBuffer(
                capacity=int(self.config["replay_buffer_size"]),
                input_dim=loaded_bundle.model.input_dim,
                preprocessing_id=loaded_bundle.bundle.preprocessing_id,
                seed=int(self.config["seed"]),
            )
        )

        self.adapter = (
            adapter
            if adapter is not None
            else ModelAdapter(
                bundle_store=bundle_store,
                config=self.config,
                policy=policy,
                threshold_mode=threshold_mode,
                replay_mix_ratio=replay_mix_ratio,
                confidence_quantile=confidence_quantile,
            )
        )

        self.alarm_confirmer = alarm_confirmer
        self.freeze_adaptation_on_confirmed_burst = bool(freeze_adaptation_on_confirmed_burst)
        if type(min_burst_alarms_to_freeze) is not int or min_burst_alarms_to_freeze <= 0:
            raise ValueError("min_burst_alarms_to_freeze must be a positive integer")
        self.min_burst_alarms_to_freeze = min_burst_alarms_to_freeze
        self._window_burst_alarms = 0

        self.detector = (
            drift_detector
            if drift_detector is not None
            else self._create_detector(loaded_bundle)
        )
        self.selector = self._create_selector(loaded_bundle)
        self.sample_pool = self._create_sample_pool(loaded_bundle, self.selector)

        self.pending_drift: DriftEvent | None = None
        self.last_seq: int | None = None
        self.cooldown_until_seq: int = 0

        self.total_records = 0
        self.total_anomalies = 0
        self.total_drifts = 0
        self.total_cooldown_skips = 0
        self.total_burst_freezes = 0
        self.total_activations = 0
        self.total_rejections = 0
        self.total_skips = 0
        self.total_rollbacks = 0

    def _create_detector(self, loaded: LoadedBundle) -> ADWINDetector:
        return ADWINDetector(
            bundle_id=loaded.bundle.bundle_id,
            upper_bound=loaded.decider.adwin_scale_upper_bound,
            delta=float(self.config["drift_delta"]),
            min_records=int(self.config["drift_min_records"]),
        )

    @staticmethod
    def _create_selector(loaded: LoadedBundle) -> ConfidenceSampleSelector:
        return ConfidenceSampleSelector(
            confidence_threshold=loaded.decider.confidence_threshold_q95,
            anomaly_threshold=loaded.decider.threshold,
        )

    def _create_sample_pool(
        self, loaded: LoadedBundle, selector: ConfidenceSampleSelector
    ) -> AdaptationSamplePool:
        max_samples = max(
            int(self.config["threshold_window_size"]),
            self.min_post_drift_samples,
        )
        return AdaptationSamplePool(
            selector=selector,
            max_samples=max_samples,
            input_dim=loaded.model.input_dim,
            preprocessing_id=loaded.bundle.preprocessing_id,
        )

    def _refresh_components(self, loaded: LoadedBundle) -> None:
        self.active_loaded = loaded
        self.detector = self._create_detector(loaded)
        self.selector = self._create_selector(loaded)
        self.sample_pool = self._create_sample_pool(loaded, self.selector)

    def seed_replay_anchors(
        self,
        matrix: NDArray[np.floating],
        *,
        preprocessing_id: str | None = None,
    ) -> int:
        """Seed ReplayBuffer anchors from verified initial normal traffic."""
        prep_id = (
            self.active_loaded.bundle.preprocessing_id
            if preprocessing_id is None
            else preprocessing_id
        )
        return self.replay_buffer.seed_anchor(matrix, preprocessing_id=prep_id)

    def process_record(self, record: TrafficRecord, *, seq: int) -> dict[str, Any]:
        """Transform one TrafficRecord with active M02 transformer and process chronologically."""
        feature_vector = self.active_loaded.transformer.transform_record(record)
        return self.process_feature_vector(feature_vector, seq=seq)

    def process_vector(
        self,
        vector: NDArray[np.floating],
        *,
        seq: int,
        record_id: str,
    ) -> dict[str, Any]:
        """Process a pre-transformed numeric feature vector chronologically."""
        arr = np.asarray(vector, dtype=np.float32)
        feature_vector = FeatureVector(
            record_id=record_id,
            preprocessing_id=self.active_loaded.bundle.preprocessing_id,
            feature_names=self.active_loaded.transformer.feature_names,
            feature_values=arr,
        )
        return self.process_feature_vector(feature_vector, seq=seq)

    def _process_scored_vector(
        self,
        vector_values: NDArray[np.float32],
        *,
        score: float,
        seq: int,
        record_id: str,
        preprocessing_id: str,
        latency_ns: int,
        emit_detection: bool = True,
        timestamp_us: int | None = None,
        source_ip: str | None = None,
        dst_ip: str | None = None,
        dst_port: int | None = None,
        protocol: int | None = None,
    ) -> dict[str, Any]:
        """Run M06 classify (+ optional 3-tier causal confirmation), M04 drift, M05 adaptation."""
        if type(seq) is not int or seq < 0:
            raise ValueError("seq must be a non-negative integer")
        if seq < self.active_loaded.bundle.valid_from_seq:
            raise ValueError("Active bundle is not valid for this sequence number")
        if self.last_seq is not None and seq != self.last_seq + 1:
            raise ValueError("seq must be consecutive")
        if preprocessing_id != self.active_loaded.bundle.preprocessing_id:
            raise ValueError("FeatureVector preprocessing_id does not match active bundle")

        if emit_detection:
            detection = self.active_loaded.decider.decide(
                score,
                run_id=self.run_id,
                record_id=record_id,
                bundle_id=self.active_loaded.bundle.bundle_id,
                latency_ns=latency_ns,
            )
            decision = detection.decision
        else:
            detection = None
            decision = self.active_loaded.decider.classify(score)

        alarm_tier = "red" if decision == "anomaly" else "normal"
        burst_confirmed = False
        if self.alarm_confirmer is not None and timestamp_us is not None and source_ip is not None:
            tiered = self.alarm_confirmer.evaluate(
                score,
                timestamp_us=timestamp_us,
                source_ip=source_ip,
                dst_ip=dst_ip,
                dst_port=dst_port,
                protocol=protocol,
            )
            decision = "anomaly" if tiered.is_anomaly else "normal"
            alarm_tier = tiered.tier
            burst_confirmed = tiered.is_burst_confirmed
            if detection is not None and detection.decision != decision:
                from dataclasses import replace

                detection = replace(detection, decision=decision)

        self.total_records += 1
        if decision == "anomaly":
            self.total_anomalies += 1
        self.last_seq = seq

        drift_event = self.detector.update(score, seq=seq)
        adaptation_result: AdaptationResult | None = None

        if drift_event is not None:
            self.total_drifts += 1
            if bool(self.config["model_adaptation"]):
                if seq < self.cooldown_until_seq:
                    self.total_cooldown_skips += 1
                else:
                    self.sample_pool.clear()
                    self._window_burst_alarms = 0
                    self.pending_drift = drift_event

        elif self.pending_drift is not None:
            if burst_confirmed:
                self._window_burst_alarms += 1
            self.sample_pool.observe(
                vector_values,
                score,
                preprocessing_id=preprocessing_id,
            )

            if self.sample_pool.is_window_ready(self.min_post_drift_samples):
                if (
                    self.freeze_adaptation_on_confirmed_burst
                    and self._window_burst_alarms >= self.min_burst_alarms_to_freeze
                ):
                    from datetime import datetime, timezone
                    from uuid import uuid4
                    from src.contracts import UpdateEvent

                    self.total_burst_freezes += 1
                    self.total_rejections += 1
                    self.cooldown_until_seq = seq + 1 + self.rejection_cooldown_records
                    freeze_event = UpdateEvent(
                        update_id=f"upd-{uuid4().hex[:12]}",
                        drift_id=self.pending_drift.drift_id,
                        old_bundle_id=self.active_loaded.bundle.bundle_id,
                        candidate_id=f"bundle-frozen-{uuid4().hex[:8]}",
                        status="rejected",
                        validation_summary={
                            "reason": "confirmed_attack_burst_freeze",
                            "confirmed_burst_alarms_in_window": self._window_burst_alarms,
                        },
                        updated_at=datetime.now(timezone.utc),
                    )
                    adaptation_result = AdaptationResult(
                        event=freeze_event,
                        loaded_bundle=None,
                        activated=False,
                    )
                else:
                    accepted_vectors = self.sample_pool.snapshot_vectors()
                    window_stats = self.sample_pool.stats()
                    adaptation_result = self.adapter.adapt(
                        active_loaded=self.active_loaded,
                        post_drift_vectors=accepted_vectors,
                        window_stats=window_stats,
                        replay_buffer=self.replay_buffer,
                        valid_from_seq=seq + 1,
                        drift_event=self.pending_drift,
                    )

                    if adaptation_result.activated and adaptation_result.loaded_bundle is not None:
                        self.total_activations += 1
                        if accepted_vectors.shape[0] > 0:
                            self.replay_buffer.add_batch(
                                accepted_vectors,
                                preprocessing_id=self.active_loaded.bundle.preprocessing_id,
                            )
                        self._refresh_components(adaptation_result.loaded_bundle)
                        self.cooldown_until_seq = seq + 1 + self.adaptation_cooldown_records
                    elif adaptation_result.event.status == "skipped":
                        self.total_skips += 1
                    else:
                        self.total_rejections += 1
                        self.cooldown_until_seq = seq + 1 + self.rejection_cooldown_records

                self.pending_drift = None
                self.sample_pool.clear()
                self._window_burst_alarms = 0

        else:
            selection = self.selector.select(score)
            if selection.accepted and not burst_confirmed:
                self.replay_buffer.add(
                    vector_values,
                    preprocessing_id=preprocessing_id,
                )

        return {
            "seq": seq,
            "decision": decision,
            "alarm_tier": alarm_tier,
            "burst_confirmed": burst_confirmed,
            "detection": detection,
            "drift_event": drift_event,
            "update_event": adaptation_result.event if adaptation_result is not None else None,
            "adaptation_pending": self.pending_drift is not None,
            "active_bundle_id": self.active_loaded.bundle.bundle_id,
            "replay_size": self.replay_buffer.size,
            "pool_seen": self.sample_pool.total_seen,
            "pool_accepted": self.sample_pool.accepted_size,
        }

    def process_feature_vector(
        self,
        feature_vector: FeatureVector,
        *,
        seq: int,
    ) -> dict[str, Any]:
        """Score, classify, detect drift, collect post-drift samples, and safely adapt."""
        started_ns = perf_counter_ns()
        score = self.active_loaded.scorer.score_vector(feature_vector)
        latency_ns = max(1, perf_counter_ns() - started_ns)
        return self._process_scored_vector(
            feature_vector.feature_values,
            score=score,
            seq=seq,
            record_id=feature_vector.record_id,
            preprocessing_id=feature_vector.preprocessing_id,
            latency_ns=latency_ns,
            emit_detection=True,
        )

    def process_matrix(
        self,
        matrix: NDArray[np.floating],
        *,
        start_seq: int = 0,
        batch_size: int = 128,
        record_ids: Sequence[str] | None = None,
        keep_detections: bool = False,
        timestamps_us: Sequence[int] | NDArray[np.integer] | None = None,
        source_ips: Sequence[str] | NDArray[np.str_] | None = None,
        dst_ips: Sequence[str] | NDArray[np.str_] | None = None,
        dst_ports: Sequence[int] | NDArray[np.integer] | None = None,
        protocols: Sequence[int] | NDArray[np.integer] | None = None,
    ) -> dict[str, Any]:
        """Process a chronological 2D feature matrix via causal micro-batches (SDD 4.7).

        Whenever an adaptation activates a new bundle mid-batch, scoring restarts
        immediately on the next record with the newly activated model so decisions
        remain strictly causal and equivalent to single-record streaming.
        """
        if type(start_seq) is not int or start_seq < 0:
            raise ValueError("start_seq must be a non-negative integer")
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        array = np.asarray(matrix, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != self.active_loaded.model.input_dim:
            raise ValueError(
                f"Expected 2D matrix with width {self.active_loaded.model.input_dim}, got {array.shape}"
            )
        if record_ids is not None and len(record_ids) != array.shape[0]:
            raise ValueError("record_ids length must match matrix row count")

        n = int(array.shape[0])
        has_meta = timestamps_us is not None and source_ips is not None
        has_dst_meta = has_meta and dst_ips is not None and dst_ports is not None and protocols is not None
        if has_meta and (len(timestamps_us) != n or len(source_ips) != n):
            raise ValueError("timestamps_us and source_ips must match matrix row count")

        scores = np.empty(n, dtype=np.float64)
        thresholds = np.empty(n, dtype=np.float64)
        decisions = np.empty(n, dtype=np.bool_)
        alarm_tiers = np.empty(n, dtype="<U12")
        drift_events: list[DriftEvent] = []
        update_events = []
        detections = []
        bundle_transitions: list[tuple[int, str]] = [
            (start_seq, self.active_loaded.bundle.bundle_id)
        ]

        total_started_ns = perf_counter_ns()
        inference_ns = 0
        pos = 0
        while pos < n:
            stop = min(pos + batch_size, n)
            chunk = array[pos:stop]
            t0 = perf_counter_ns()
            chunk_scores = self.active_loaded.scorer.score_batch(chunk, batch_size=batch_size)
            chunk_ns = perf_counter_ns() - t0
            inference_ns += chunk_ns
            per_item_ns = max(1, chunk_ns // (stop - pos))

            prep_id = self.active_loaded.bundle.preprocessing_id
            bundle_before = self.active_loaded.bundle.bundle_id
            advanced = 0
            for i in range(stop - pos):
                idx = pos + i
                seq = start_seq + idx
                rec_id = record_ids[idx] if record_ids is not None else f"seq:{seq}"
                sc = float(chunk_scores[i])
                thr = self.active_loaded.decider.threshold
                out = self._process_scored_vector(
                    chunk[i],
                    score=sc,
                    seq=seq,
                    record_id=rec_id,
                    preprocessing_id=prep_id,
                    latency_ns=per_item_ns,
                    emit_detection=keep_detections,
                    timestamp_us=int(timestamps_us[idx]) if has_meta else None,
                    source_ip=str(source_ips[idx]) if has_meta else None,
                    dst_ip=str(dst_ips[idx]) if has_dst_meta else None,
                    dst_port=int(dst_ports[idx]) if has_dst_meta else None,
                    protocol=int(protocols[idx]) if has_dst_meta else None,
                )
                scores[idx] = sc
                thresholds[idx] = thr
                decisions[idx] = out["decision"] == "anomaly"
                alarm_tiers[idx] = out["alarm_tier"]
                if keep_detections:
                    detections.append(out["detection"])
                if out["drift_event"] is not None:
                    drift_events.append(out["drift_event"])
                if out["update_event"] is not None:
                    update_events.append(out["update_event"])
                advanced = i + 1
                if self.active_loaded.bundle.bundle_id != bundle_before:
                    bundle_transitions.append((seq + 1, self.active_loaded.bundle.bundle_id))
                    break
            pos += advanced

        total_seconds = (perf_counter_ns() - total_started_ns) / 1e9
        inference_seconds = inference_ns / 1e9

        return {
            "scores": scores,
            "thresholds": thresholds,
            "decisions": decisions,
            "alarm_tiers": alarm_tiers,
            "drift_events": drift_events,
            "update_events": update_events,
            "detections": detections,
            "bundle_transitions": bundle_transitions,
            "inference_seconds": inference_seconds,
            "total_seconds": total_seconds,
            "summary": self.summary(),
        }

    def rollback(self, *, reason: str = "operator_rollback") -> AdaptationResult:
        """Roll back active bundle atomically and reset stream state to the reverted bundle."""
        result = self.adapter.rollback(
            current_bundle_id=self.active_loaded.bundle.bundle_id,
            reason=reason,
            drift_id=self.pending_drift.drift_id if self.pending_drift is not None else None,
        )
        if result.loaded_bundle is not None:
            self._refresh_components(result.loaded_bundle)
            self.pending_drift = None
            self.cooldown_until_seq = 0
            self.total_rollbacks += 1
        return result

    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "active_bundle_id": self.active_loaded.bundle.bundle_id,
            "active_model_id": self.active_loaded.bundle.model_id,
            "active_threshold": self.active_loaded.decider.threshold,
            "total_records": self.total_records,
            "total_anomalies": self.total_anomalies,
            "total_drifts": self.total_drifts,
            "total_cooldown_skips": self.total_cooldown_skips,
            "total_burst_freezes": self.total_burst_freezes,
            "total_activations": self.total_activations,
            "total_rejections": self.total_rejections,
            "total_skips": self.total_skips,
            "total_rollbacks": self.total_rollbacks,
            "adaptation_pending": self.pending_drift is not None,
            "cooldown_until_seq": self.cooldown_until_seq,
            "replay_buffer": self.replay_buffer.summary(),
        }
