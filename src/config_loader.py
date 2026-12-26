
"""Central configuration loading and validation."""

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.json"
MAIN_CONFIG_PATH = PROJECT_ROOT / "config" / "tam_adaptif.json"


def load_config(
    path: str | Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:

    config_path = Path(path)

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    validate_config(config)

    return config


def validate_config(config: dict[str, Any]) -> None:

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object.")

    allowed_fields = {
        "device",
        "model_adaptation",
        "threshold_adaptation",
        "xai_enabled",
        "train_batch_size",
        "max_epochs",
        "early_stopping_patience",
        "drift_min_records",
        "replay_buffer_size",
        "adapt_max_epochs",
        "ig_steps",
        "learning_rate",
        "adapt_lr",
        "drift_delta",
        "threshold_quantile",
        "threshold_smoothing_alpha",
        "threshold_window_size",
        "threshold_min_samples",
        "threshold_min_confidence_ratio",
        "threshold_max_anomaly_ratio",
        "seed",
    }

    unknown_fields = sorted(set(config) - allowed_fields)
    if unknown_fields:
        raise ValueError(
            f"Unknown configuration fields: {', '.join(unknown_fields)}"
        )

    if config.get("device") not in ("cpu", "cuda"):
        raise ValueError("Invalid device.")

    boolean_fields = (
        "model_adaptation",
        "threshold_adaptation",
        "xai_enabled",
    )

    for key in boolean_fields:
        if type(config.get(key)) is not bool:
            raise ValueError(f"{key} must be a boolean.")

    integer_fields = (
        "train_batch_size",
        "max_epochs",
        "early_stopping_patience",
        "drift_min_records",
        "replay_buffer_size",
        "adapt_max_epochs",
        "ig_steps",
        "threshold_window_size",
        "threshold_min_samples",
    )

    for key in integer_fields:
        value = config.get(key)

        if type(value) is not int or value <= 0:
            raise ValueError(
                f"{key} must be a positive integer."
            )

    positive_fields = (
        "learning_rate",
        "adapt_lr",
    )

    for key in positive_fields:
        value = config.get(key)

        if type(value) not in (int, float) or not (
            0 < value < float("inf")
        ):
            raise ValueError(
                f"{key} must be a finite positive number."
            )

    probability_fields = (
        "drift_delta",
        "threshold_quantile",
        "threshold_smoothing_alpha",
        "threshold_min_confidence_ratio",
        "threshold_max_anomaly_ratio",
    )

    for key in probability_fields:
        value = config.get(key)

        if type(value) not in (int, float) or not (
            0 < value < 1
        ):
            raise ValueError(
                f"{key} must be between 0 and 1."
            )

    # Adaptive threshold window consistency
    if (
        config["threshold_min_samples"]
        > config["threshold_window_size"]
    ):
        raise ValueError(
            "threshold_min_samples cannot exceed "
            "threshold_window_size."
        )

    seed = config.get("seed")

    if type(seed) is not int or seed < 0:
        raise ValueError(
            "Seed must be a non-negative integer."
        )
