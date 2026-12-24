"""Derived directional traffic features for static IDS."""

from math import isfinite

from src.preprocessing.temporal_features import (
    TEMPORAL_FEATURE_NAMES,
)

from src.preprocessing.connection_history import (
    CONNECTION_HISTORY_FEATURE_NAMES,
)

DERIVED_FEATURE_NAMES = (
    "bwd_packet_fraction",
    "bwd_byte_fraction",
    "fwd_mean_packet_size",
    "bwd_mean_packet_size",
)


def safe_divide(numerator, denominator):
    """Return a valid ratio or None for missing values."""

    if numerator is None or denominator is None:
        return None

    if denominator <= 0:
        return None

    result = numerator / denominator

    return result if isfinite(result) else None


def safe_sum(first, second):
    """Return the sum when both measurements are available."""

    if first is None or second is None:
        return None

    result = first + second

    return result if isfinite(result) else None


def derive_directional_features(cleaned):
    """Calculate additional features from cleaned traffic."""

    fwd_packets = cleaned["fwd_packets"]
    bwd_packets = cleaned["bwd_packets"]

    fwd_bytes = cleaned["fwd_bytes"]
    bwd_bytes = cleaned["bwd_bytes"]

    total_packets = safe_sum(
        fwd_packets,
        bwd_packets,
    )

    total_bytes = safe_sum(
        fwd_bytes,
        bwd_bytes,
    )

    return {
        "bwd_packet_fraction": safe_divide(
            bwd_packets,
            total_packets,
        ),

        "bwd_byte_fraction": safe_divide(
            bwd_bytes,
            total_bytes,
        ),

        "fwd_mean_packet_size": safe_divide(
            fwd_bytes,
            fwd_packets,
        ),

        "bwd_mean_packet_size": safe_divide(
            bwd_bytes,
            bwd_packets,
        ),
    }

SUPPORTED_FEATURE_PROFILES = (
    "baseline",
    "directional_v1",
    "temporal_v1",
    "extended_v1",
    "extended_window_v1",
    "connection_history_v1",
)

def apply_feature_profile(
    cleaned,
    feature_profile,
    *,
    temporal_values=None,
):
    """Apply the selected feature engineering profile."""

    if feature_profile == "baseline":
        return cleaned

    if feature_profile == "directional_v1":
        return {
            **cleaned,
            **derive_directional_features(cleaned),
        }

    if feature_profile == "temporal_v1":

        if temporal_values is None:
            raise ValueError(
                "Temporal features are required"
            )

        features = {}

        for name in TEMPORAL_FEATURE_NAMES:

            if name not in temporal_values:
                raise ValueError(
                    f"Missing temporal feature: {name}"
                )

            value = temporal_values[name]

            if value is not None:
                value = float(value)

                if not isfinite(value) or value < 0:
                    raise ValueError(
                        f"Invalid temporal feature: {name}"
                    )

            features[name] = value

        return {
            **cleaned,
            **features,
        }


    if feature_profile in (
        "extended_v1",
        "extended_window_v1",
    ):
        return cleaned

    if feature_profile == "connection_history_v1":

        if temporal_values is None:

            raise ValueError(
                "Connection history features are required"
            )

        features = {}

        for name in CONNECTION_HISTORY_FEATURE_NAMES:

            if name not in temporal_values:

                raise ValueError(
                    f"Missing connection history feature: {name}"
                )

            value = temporal_values[name]

            if isinstance(value, bool) or value is None:

                raise ValueError(
                    f"Invalid connection history feature: {name}"
                )

            try:

                value = float(value)

            except (TypeError, ValueError, OverflowError) as error:

                raise ValueError(
                    f"Invalid connection history feature: {name}"
                ) from error

            if (
                not isfinite(value)
                or value < 0
                or not value.is_integer()
            ):

                raise ValueError(
                    f"Invalid connection history feature: {name}"
                )

            features[name] = value

        return {
            **cleaned,
            **features,
        }
    
    raise ValueError(
        f"Unsupported feature profile: {feature_profile}"
    )