
import pytest

from src.config_loader import (
    load_config,
    validate_config,
)
from src.threshold.adaptive_threshold import (
    AdaptiveThresholdManager,
)


def test_default_threshold_configuration():

    config = load_config()

    assert config["threshold_window_size"] == 4096
    assert config["threshold_min_samples"] == 1024
    assert config["threshold_min_confidence_ratio"] == 0.80
    assert config["threshold_max_anomaly_ratio"] == 0.05


def test_manager_from_config():

    config = load_config()

    manager = AdaptiveThresholdManager.from_config(
        config
    )

    assert manager.smoothing_alpha == config[
        "threshold_smoothing_alpha"
    ]

    assert manager.min_samples == config[
        "threshold_min_samples"
    ]

    assert manager.min_confidence_ratio == config[
        "threshold_min_confidence_ratio"
    ]

    assert manager.max_anomaly_ratio == config[
        "threshold_max_anomaly_ratio"
    ]

    assert manager.enabled == config[
        "threshold_adaptation"
    ]


def test_adaptation_disabled_from_config():

    config = load_config()

    config["threshold_adaptation"] = False

    manager = AdaptiveThresholdManager.from_config(
        config
    )

    assert manager.enabled is False


@pytest.mark.parametrize(
    "field, value",
    [
        ("threshold_window_size", 0),
        ("threshold_window_size", -1),
        ("threshold_window_size", True),
        ("threshold_min_samples", 0),
        ("threshold_min_samples", -1),
        ("threshold_min_confidence_ratio", 0),
        ("threshold_min_confidence_ratio", 1.5),
        ("threshold_max_anomaly_ratio", -0.1),
        ("threshold_max_anomaly_ratio", 1),
    ],
)
def test_invalid_threshold_configuration(
    field,
    value,
):

    config = load_config()

    config[field] = value

    with pytest.raises(ValueError):
        validate_config(config)


def test_min_samples_exceeds_window():

    config = load_config()

    config["threshold_window_size"] = 100
    config["threshold_min_samples"] = 200

    with pytest.raises(
        ValueError,
        match="threshold_min_samples",
    ):
        validate_config(config)


def test_min_samples_equals_window():

    config = load_config()

    config["threshold_window_size"] = 1024
    config["threshold_min_samples"] = 1024

    validate_config(config)
