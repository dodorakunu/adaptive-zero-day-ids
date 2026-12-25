import pytest

from src.config_loader import (
    load_config,
    validate_config,
)


def test_load_config():

    config = load_config()

    assert isinstance(config, dict)
    assert config["device"] == "cpu"
    assert config["seed"] == 42


def test_default_parameters():

    config = load_config()

    assert config["learning_rate"] == 0.001
    assert config["train_batch_size"] == 256
    assert config["threshold_quantile"] == 0.995


@pytest.mark.parametrize(
    "key,value",
    [
        ("learning_rate", -0.01),
        ("train_batch_size", 0),
        ("threshold_quantile", 1.5),
        ("device", "invalid"),
        ("model_adaptation", "true"),
        ("drift_delta", -0.002),
        ("ig_steps", 0),
        ("seed", -1),
    ],
)
def test_invalid_parameters(key, value):

    config = load_config()
    config[key] = value

    with pytest.raises(ValueError):
        validate_config(config)


def test_missing_parameter():

    config = load_config()
    del config["learning_rate"]

    with pytest.raises(ValueError):
        validate_config(config)


def test_unknown_parameter():

    config = load_config()
    config["unknown_option"] = 123

    with pytest.raises(ValueError, match="Unknown configuration fields"):
        validate_config(config)


def test_missing_config_file(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.json")