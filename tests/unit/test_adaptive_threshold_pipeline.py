
import numpy as np
import pytest

from src.config_loader import load_config
from src.threshold.calibrator import (
    calibrate_initial_threshold,
)
from src.threshold.decider import ThresholdDecider
from src.application.adaptive_threshold_pipeline import (
    AdaptiveThresholdPipeline,
)


class FakeDriftDetector:

    def __init__(self, drift_positions):

        self.drift_positions = set(
            drift_positions
        )

    def update(self, score, *, seq):

        if seq in self.drift_positions:

            return {"seq_end": seq}

        return None


def create_pipeline(
    drift_positions,
    enabled=True,
):

    config = load_config()

    config["threshold_window_size"] = 4
    config["threshold_min_samples"] = 4
    config["threshold_adaptation"] = enabled

    artifact = calibrate_initial_threshold(
        np.linspace(0.01, 0.99, 10001),
        model_id="model-001",
    )

    decider = ThresholdDecider(artifact)

    return AdaptiveThresholdPipeline(
        decider=decider,
        bundle_id="bundle-001",
        config=config,
        drift_detector=FakeDriftDetector(
            drift_positions
        ),
    )


def test_no_drift_preserves_threshold():

    pipeline = create_pipeline([])

    initial = pipeline.current_threshold

    for seq in range(10):

        result = pipeline.process(
            0.50,
            seq=seq,
        )

        assert result["update_result"] is None

    assert pipeline.current_threshold == initial
    assert pipeline.total_updates == 0


def test_drift_starts_collection():

    pipeline = create_pipeline([0])

    result = pipeline.process(
        0.50,
        seq=0,
    )

    assert result["drift_event"] is not None

    assert result["adaptation_pending"] is True

    assert pipeline.raw_buffer.size == 0

    assert pipeline.pending_drift_seq == 0


def test_waits_for_minimum_samples():

    pipeline = create_pipeline([0])

    pipeline.process(0.50, seq=0)

    for seq in range(1, 4):

        result = pipeline.process(
            0.60,
            seq=seq,
        )

        assert result["update_result"] is None

    assert pipeline.raw_buffer.size == 3

    assert pipeline.total_updates == 0


def test_successful_threshold_update():

    pipeline = create_pipeline([0])

    initial = pipeline.current_threshold

    pipeline.process(0.50, seq=0)

    for seq, score in enumerate(
        [0.50, 0.55, 0.65, 0.70],
        start=1,
    ):

        result = pipeline.process(
            score,
            seq=seq,
        )

    assert result["update_result"]["status"] == (
        "proposed"
    )

    assert pipeline.current_threshold > initial

    assert pipeline.total_updates == 1

    assert pipeline.raw_buffer.size == 0

    assert pipeline.confidence_buffer.size == 0


def test_threshold_applies_to_next_record():

    pipeline = create_pipeline([0])

    initial = pipeline.current_threshold

    pipeline.process(0.50, seq=0)

    for seq in range(1, 5):

        result = pipeline.process(
            0.60,
            seq=seq,
        )

    assert result["threshold_used"] == initial

    assert pipeline.active_decider.valid_from_seq == 5

    updated = pipeline.current_threshold

    next_result = pipeline.process(
        0.60,
        seq=5,
    )

    assert next_result["threshold_used"] == updated


def test_attack_heavy_window_rejects_update():

    pipeline = create_pipeline([0])

    initial = pipeline.current_threshold

    pipeline.process(0.50, seq=0)

    for seq, score in enumerate(
        [0.20, 0.30, 5.0, 10.0],
        start=1,
    ):

        result = pipeline.process(
            score,
            seq=seq,
        )

    assert result["update_result"]["status"] == (
        "skipped"
    )

    assert result["update_result"]["reason"] == (
        "high_anomaly_ratio"
    )

    assert pipeline.current_threshold == initial

    assert pipeline.total_updates == 0


def test_disabled_adaptation():

    pipeline = create_pipeline(
        [0],
        enabled=False,
    )

    initial = pipeline.current_threshold

    for seq in range(10):

        result = pipeline.process(
            0.60,
            seq=seq,
        )

        assert result["update_result"] is None

    assert pipeline.current_threshold == initial

    assert pipeline.total_drifts == 1

    assert pipeline.pending_drift_seq is None


def test_new_drift_restarts_collection():

    pipeline = create_pipeline([0, 3])

    pipeline.process(0.50, seq=0)
    pipeline.process(0.60, seq=1)
    pipeline.process(0.60, seq=2)

    assert pipeline.raw_buffer.size == 2

    pipeline.process(0.60, seq=3)

    assert pipeline.pending_drift_seq == 3

    assert pipeline.raw_buffer.size == 0


def test_non_consecutive_sequences():

    pipeline = create_pipeline([])

    pipeline.process(0.50, seq=0)

    with pytest.raises(
        ValueError,
        match="consecutive",
    ):

        pipeline.process(0.50, seq=2)
