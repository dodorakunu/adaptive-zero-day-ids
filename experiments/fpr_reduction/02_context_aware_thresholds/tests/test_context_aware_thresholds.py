import numpy as np
from importlib import import_module

_runner = import_module("experiments.fpr_reduction.02_context_aware_thresholds.run_context_aware_thresholds")
calibration_thresholds = _runner.calibration_thresholds
context_key = _runner.context_key
protocol_context = _runner.protocol_context
service_context = _runner.service_context
strictly_ordered = _runner.strictly_ordered


def test_protocol_zero_is_unknown_and_keeps_a_context_key():
    assert protocol_context(0) == "UNKNOWN"
    assert context_key("protocol", 0, 443) == "protocol=UNKNOWN"


def test_service_and_combined_context_keys_are_stable():
    assert service_context(22) == "ssh"
    assert context_key("service", 6, 22) == "service=ssh"
    assert context_key("protocol_service", 17, 53) == "protocol=UDP|service=dns"


def test_small_calibration_groups_fall_back_to_global_and_order_is_strict():
    scores = np.arange(1000, dtype=float) + 1.0
    keys = np.array(["big"] * 990 + ["small"] * 10)
    global_values, groups, counts, fallbacks = calibration_thresholds(
        scores, keys, {"low": .89, "mid": .98, "high": .9995}, minimum=100
    )
    assert "big" in groups
    assert "small" not in groups
    assert fallbacks["small"] == 10
    assert counts["small"] == 10
    assert global_values[0] < global_values[1] < global_values[2]
    assert strictly_ordered((1.0, 1.0, 1.0))[0] < strictly_ordered((1.0, 1.0, 1.0))[1] < strictly_ordered((1.0, 1.0, 1.0))[2]
