
"""Chronological adaptive threshold pipeline (M04/M06)."""

from typing import Any

from src.config_loader import validate_config
from src.drift.adwin_detector import ADWINDetector
from src.threshold.decider import ThresholdDecider
from src.threshold.sample_selector import (
    ConfidenceSampleSelector,
)
from src.threshold.score_buffer import ScoreBuffer
from src.threshold.adaptive_threshold import (
    AdaptiveThresholdManager,
    AdaptiveTieredThresholdManager,
    TieredAdaptationPolicy,
)
from src.threshold.alarm_confirmation import CausalTieredAlarmConfirmer


class AdaptiveThresholdPipeline:
    """Integrate drift detection and adaptive threshold updates."""

    def __init__(
        self,
        *,
        decider: ThresholdDecider,
        bundle_id: str,
        config: dict[str, Any],
        drift_detector=None,
        alarm_confirmer: CausalTieredAlarmConfirmer | None = None,
        tiered_policy: TieredAdaptationPolicy | None = None,
    ) -> None:

        validate_config(config)

        self.active_decider = decider
        self.bundle_id = bundle_id

        self.manager = (
            AdaptiveThresholdManager.from_config(config)
        )
        self.alarm_confirmer = alarm_confirmer
        self.tiered_manager: AdaptiveTieredThresholdManager | None = None
        self._tiered_state: dict[str, Any] | None = None
        self._window_burst_alarms = 0
        self.total_tiered_updates = 0
        self.total_tiered_skips = 0
        if self.alarm_confirmer is not None:
            policy = (
                tiered_policy
                if tiered_policy is not None
                else TieredAdaptationPolicy.from_config(config)
            )
            self.tiered_manager = AdaptiveTieredThresholdManager(policy)
            cfg_tiered = self.alarm_confirmer.config.to_tiered_dict()
            decider_tiered = decider.tiered_thresholds or {}
            self._tiered_state = self.tiered_manager.build_initial_state(
                tau_high=float(cfg_tiered["tau_high"]),
                tau_mid=float(cfg_tiered["tau_mid"]),
                tau_low=float(cfg_tiered["tau_low"]),
                quantiles=cfg_tiered.get("quantiles") or decider_tiered.get("quantiles"),
                initial_thresholds={
                    "tau_high": decider_tiered.get("initial_tau_high", cfg_tiered["tau_high"]),
                    "tau_mid": decider_tiered.get("initial_tau_mid", cfg_tiered["tau_mid"]),
                    "tau_low": decider_tiered.get("initial_tau_low", cfg_tiered["tau_low"]),
                },
                allowed_ranges=decider_tiered.get("allowed_ranges"),
            )

        self.detector = (
            drift_detector
            if drift_detector is not None
            else ADWINDetector(
                bundle_id=bundle_id,
                upper_bound=decider.adwin_scale_upper_bound,
                delta=config["drift_delta"],
                min_records=config["drift_min_records"],
            )
        )

        capacity = config["threshold_window_size"]

        self.raw_buffer = ScoreBuffer(
            capacity=capacity
        )

        self.confidence_buffer = ScoreBuffer(
            capacity=capacity
        )

        self.selector = self._create_selector()

        self.last_seq: int | None = None
        self.pending_drift_seq: int | None = None

        self.total_records = 0
        self.total_drifts = 0
        self.total_updates = 0
        self.total_skipped_updates = 0

    def _create_selector(
        self,
    ) -> ConfidenceSampleSelector:

        return ConfidenceSampleSelector(
            confidence_threshold=(
                self.active_decider.confidence_threshold_q95
            ),
            anomaly_threshold=(
                self.active_decider.threshold
            ),
        )

    def _clear_buffers(self) -> None:

        self.raw_buffer.clear()
        self.confidence_buffer.clear()

    @property
    def current_threshold(self) -> float:

        return self.active_decider.threshold

    def process(
        self,
        score: float,
        *,
        seq: int,
        timestamp_us: int | None = None,
        source_ip: str | None = None,
        dst_ip: str | None = None,
        dst_port: int | None = None,
        protocol: int | None = None,
    ) -> dict[str, Any]:

        if type(seq) is not int or seq < 0:
            raise ValueError(
                "seq must be a non-negative integer"
            )

        if seq < self.active_decider.valid_from_seq:
            raise ValueError(
                "Threshold is not valid for this sequence"
            )

        if (
            self.last_seq is not None
            and seq != self.last_seq + 1
        ):
            raise ValueError(
                "seq must be consecutive"
            )

        # 1. Sample confidence
        selection = self.selector.select(score)
        score = selection.score

        # 2. Classification with the current threshold (+ optional 3-tier causal confirmer)
        threshold_used = self.current_threshold

        threshold_id_used = (
            self.active_decider.threshold_id
        )

        decision = self.active_decider.classify(score)
        alarm_tier = "red" if decision == "anomaly" else "normal"
        burst_confirmed = False
        if (
            self.alarm_confirmer is not None
            and timestamp_us is not None
            and source_ip is not None
        ):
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

        # 3. Concept drift detection
        drift_event = self.detector.update(
            score,
            seq=seq,
        )

        self.total_records += 1
        self.last_seq = seq

        update_result = None
        tiered_update_result = None

        # 4. Start collecting post-drift samples
        if drift_event is not None:

            self.total_drifts += 1

            if self.manager.enabled or (
                self.tiered_manager is not None
                and self.tiered_manager.policy.enabled
            ):

                self._clear_buffers()
                self._window_burst_alarms = 0

                self.pending_drift_seq = seq

        # 5. Collect scores after the drift
        elif self.pending_drift_seq is not None:
            if burst_confirmed:
                self._window_burst_alarms += 1

            self.raw_buffer.append(score)

            if selection.accepted:

                self.confidence_buffer.append(score)

            # 6. Evaluate the update when enough data is available
            if self.raw_buffer.is_ready(
                self.manager.min_samples
            ):
                snapshot_scores = self.raw_buffer.snapshot()
                update_result = (
                    self.manager.propose_update(
                        self.active_decider,
                        snapshot_scores,
                        drift_detected=True,
                        valid_from_seq=seq + 1,
                    )
                )

                update_result["drift_seq"] = (
                    self.pending_drift_seq
                )

                update_result["selected_count"] = (
                    self.confidence_buffer.size
                )

                # 7. Activate the proposed threshold
                if update_result["status"] == "proposed":

                    self.active_decider = ThresholdDecider(
                        update_result["artifact"]
                    )

                    self.selector = (
                        self._create_selector()
                    )

                    self.total_updates += 1

                else:

                    self.total_skipped_updates += 1

                # 7b. Evaluate adaptive tiered thresholds if confirmer is active
                if (
                    self.alarm_confirmer is not None
                    and self.tiered_manager is not None
                    and self._tiered_state is not None
                ):
                    tiered_update_result = self.tiered_manager.propose_update(
                        self.active_decider,
                        self._tiered_state,
                        snapshot_scores,
                        drift_detected=True,
                        valid_from_seq=seq + 1,
                        confirmed_burst_alarms=self._window_burst_alarms,
                    )
                    tiered_update_result["drift_seq"] = self.pending_drift_seq
                    if tiered_update_result["status"] == "proposed":
                        self._tiered_state = dict(tiered_update_result["tiered_state"])
                        self.alarm_confirmer.update_thresholds(
                            tau_high=float(self._tiered_state["tau_high"]),
                            tau_mid=float(self._tiered_state["tau_mid"]),
                            tau_low=float(self._tiered_state["tau_low"]),
                            seq=seq + 1,
                            reason="drift_tiered_threshold_adaptation",
                        )
                        self.total_tiered_updates += 1
                    else:
                        self.total_tiered_skips += 1

                # 8. Complete the current adaptation cycle
                self.pending_drift_seq = None
                self._window_burst_alarms = 0

                self._clear_buffers()

        return {
            "seq": seq,
            "score": score,
            "decision": decision,
            "alarm_tier": alarm_tier,
            "burst_confirmed": burst_confirmed,
            "threshold_used": threshold_used,
            "threshold_id_used": threshold_id_used,
            "current_threshold": self.current_threshold,
            "sample_category": selection.category,
            "sample_accepted": selection.accepted,
            "drift_event": drift_event,
            "update_result": update_result,
            "tiered_update_result": tiered_update_result,
            "adaptation_pending": (
                self.pending_drift_seq is not None
            ),
            "raw_buffer_size": self.raw_buffer.size,
            "confidence_buffer_size": (
                self.confidence_buffer.size
            ),
        }
