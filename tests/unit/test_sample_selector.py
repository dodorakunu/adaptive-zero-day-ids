
import pytest

from src.threshold.sample_selector import (
    ConfidenceSampleSelector,
)


@pytest.fixture
def selector():
    return ConfidenceSampleSelector(
        confidence_threshold=0.03,
        anomaly_threshold=0.05,
    )


@pytest.mark.parametrize(
    "score, expected_category, expected_accepted",
    [
        (0.0, "high_confidence_normal", True),
        (0.02, "high_confidence_normal", True),
        (0.03, "high_confidence_normal", True),
        (0.031, "uncertain_normal", False),
        (0.04, "uncertain_normal", False),
        (0.05, "uncertain_normal", False),
        (0.051, "anomaly", False),
        (0.10, "anomaly", False),
    ],
)
def test_sample_selection(
    selector,
    score,
    expected_category,
    expected_accepted,
):
    result = selector.select(score)

    assert result.score == score
    assert result.category == expected_category
    assert result.accepted is expected_accepted


@pytest.mark.parametrize(
    "invalid_score",
    [
        -0.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "0.02",
        None,
    ],
)
def test_rejects_invalid_scores(
    selector,
    invalid_score,
):
    with pytest.raises(ValueError):
        selector.select(invalid_score)


@pytest.mark.parametrize(
    "confidence_threshold, anomaly_threshold",
    [
        (-0.01, 0.05),
        (0.03, -0.05),
        (0.03, 0.0),
        (float("nan"), 0.05),
        (0.03, float("inf")),
        (True, 0.05),
        (0.03, False),
    ],
)
def test_rejects_invalid_thresholds(
    confidence_threshold,
    anomaly_threshold,
):
    with pytest.raises(ValueError):
        ConfidenceSampleSelector(
            confidence_threshold=confidence_threshold,
            anomaly_threshold=anomaly_threshold,
        )


def test_effective_confidence_threshold():
    selector = ConfidenceSampleSelector(
        confidence_threshold=0.06,
        anomaly_threshold=0.05,
    )

    assert (
        selector.effective_confidence_threshold
        == pytest.approx(0.05)
    )

    assert selector.select(0.05).accepted is True
    assert selector.select(0.051).accepted is False


def test_zero_confidence_threshold():
    selector = ConfidenceSampleSelector(
        confidence_threshold=0.0,
        anomaly_threshold=0.05,
    )

    assert selector.select(0.0).accepted is True
    assert selector.select(0.01).accepted is False
