
"""Unit tests for ADWIN concept drift detection."""

import pytest

from src.contracts import DriftEvent
from src.drift.adwin_detector import ADWINDetector


def make_detector():
    return ADWINDetector(
        bundle_id="test-bundle",
        upper_bound=1.0,
        delta=0.002,
        min_records=1024,
    )


def test_stable_stream_has_no_drift():
    detector = make_detector()

    for seq in range(4096):
        event = detector.update(0.1, seq=seq)
        assert event is None

    assert detector.drift_count == 0
    assert detector.records_seen == 4096


@pytest.mark.parametrize(
    "before, after",
    [
        (0.1, 0.9),
        (0.9, 0.1),
    ],
)
def test_detects_abrupt_drift(before, after):
    detector = make_detector()

    for seq in range(2048):
        assert detector.update(before, seq=seq) is None

    detected_event = None

    for seq in range(2048, 3072):
        event = detector.update(after, seq=seq)

        if event is not None:
            detected_event = event
            break

    assert isinstance(detected_event, DriftEvent)
    assert detected_event.bundle_id == "test-bundle"

    assert 2048 <= detected_event.seq_end < 3072

    assert (
        0 <= detected_event.seq_start
        <= detected_event.seq_end
    )

    assert detector.drift_count == 1

    assert (
        detected_event.statistics["normalized_score"]
        == pytest.approx(after)
    )


def test_minimum_records():
    detector = make_detector()

    for seq in range(1023):
        score = 0.1 if seq < 512 else 0.9
        assert detector.update(score, seq=seq) is None

    assert detector.drift_count == 0


def test_reset_after_drift():
    detector = make_detector()

    for seq in range(2048):
        detector.update(0.1, seq=seq)

    event = None

    for seq in range(2048, 3072):
        event = detector.update(0.9, seq=seq)

        if event is not None:
            break

    assert event is not None

    start = event.seq_end + 1

    for seq in range(start, start + 1023):
        assert detector.update(0.9, seq=seq) is None

    assert detector.drift_count == 1


@pytest.mark.parametrize(
    "score",
    [-1.0, float("nan"), float("inf")],
)
def test_rejects_invalid_scores(score):
    detector = make_detector()

    with pytest.raises(ValueError):
        detector.update(score, seq=0)

    assert detector.records_seen == 0
    assert detector.last_seq is None


@pytest.mark.parametrize("seq", [0, 2, -1, True])
def test_rejects_invalid_sequence(seq):
    detector = make_detector()

    detector.update(0.1, seq=0)

    with pytest.raises(ValueError):
        detector.update(0.1, seq=seq)

    assert detector.records_seen == 1
    assert detector.last_seq == 0
