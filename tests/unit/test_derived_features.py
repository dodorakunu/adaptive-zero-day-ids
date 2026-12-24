"""Unit tests for derived directional traffic features."""

import pytest

from src.preprocessing.derived_features import (
    DERIVED_FEATURE_NAMES,
    derive_directional_features,
    safe_divide,
    safe_sum,
)


def test_directional_features():
    cleaned = {
        "fwd_packets": 80,
        "bwd_packets": 20,
        "fwd_bytes": 8000,
        "bwd_bytes": 4000,
    }

    result = derive_directional_features(cleaned)

    assert result["bwd_packet_fraction"] == pytest.approx(0.2)
    assert result["bwd_byte_fraction"] == pytest.approx(1 / 3)
    assert result["fwd_mean_packet_size"] == pytest.approx(100)
    assert result["bwd_mean_packet_size"] == pytest.approx(200)


def test_zero_traffic():
    cleaned = {
        "fwd_packets": 0,
        "bwd_packets": 0,
        "fwd_bytes": 0,
        "bwd_bytes": 0,
    }

    result = derive_directional_features(cleaned)

    assert all(value is None for value in result.values())


def test_unidirectional_traffic():
    cleaned = {
        "fwd_packets": 10,
        "bwd_packets": 0,
        "fwd_bytes": 1000,
        "bwd_bytes": 0,
    }

    result = derive_directional_features(cleaned)

    assert result["bwd_packet_fraction"] == 0
    assert result["bwd_byte_fraction"] == 0
    assert result["fwd_mean_packet_size"] == 100
    assert result["bwd_mean_packet_size"] is None


def test_missing_values():
    cleaned = {
        "fwd_packets": None,
        "bwd_packets": 20,
        "fwd_bytes": None,
        "bwd_bytes": 4000,
    }

    result = derive_directional_features(cleaned)

    assert result["bwd_packet_fraction"] is None
    assert result["bwd_byte_fraction"] is None
    assert result["fwd_mean_packet_size"] is None
    assert result["bwd_mean_packet_size"] == 200


def test_feature_names():
    cleaned = {
        "fwd_packets": 10,
        "bwd_packets": 5,
        "fwd_bytes": 1000,
        "bwd_bytes": 500,
    }

    result = derive_directional_features(cleaned)

    assert tuple(result.keys()) == DERIVED_FEATURE_NAMES


def test_original_features_are_not_modified():
    cleaned = {
        "fwd_packets": 80,
        "bwd_packets": 20,
        "fwd_bytes": 8000,
        "bwd_bytes": 4000,
    }

    original = cleaned.copy()

    derive_directional_features(cleaned)

    assert cleaned == original


@pytest.mark.parametrize(
    "numerator,denominator,expected",
    [
        (10, 2, 5),
        (0, 10, 0),
        (10, 0, None),
        (10, -1, None),
        (None, 10, None),
        (10, None, None),
    ],
)
def test_safe_divide(numerator, denominator, expected):

    assert safe_divide(
        numerator,
        denominator,
    ) == expected


@pytest.mark.parametrize(
    "first,second,expected",
    [
        (10, 20, 30),
        (0, 0, 0),
        (None, 20, None),
        (10, None, None),
    ],
)
def test_safe_sum(first, second, expected):

    assert safe_sum(first, second) == expected