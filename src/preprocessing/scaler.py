"""Fit median imputation and standardization on cleaned numeric training rows."""

import numpy as np
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler


def fit_numeric_parameters(
    matrix: NDArray[np.float64], feature_names: tuple[str, ...],
) -> tuple[dict, dict]:
    if matrix.ndim != 2 or matrix.shape[1] != len(feature_names) or matrix.shape[0] == 0:
        raise ValueError("Expected a nonempty training matrix matching the numeric features")
    if np.isinf(matrix).any():
        raise ValueError("Clean infinite values before fitting numeric parameters")

    missing = np.isnan(matrix)
    missing_counts = missing.sum(axis=0)
    available = missing_counts < len(matrix)
    if not available.any():
        raise ValueError("No observed numeric training values")

    observed = matrix[:, available]
    observed_missing_counts = missing_counts[available]
    medians = np.nanmedian(observed, axis=0)
    imputed = np.where(missing[:, available], medians, observed)
    scaler = StandardScaler().fit(imputed)

    fitted = {}
    dropped = {
        name: {"reason": "all_missing", "missing_before_imputation": len(matrix)}
        for name, usable in zip(feature_names, available, strict=True) if not usable
    }
    for index, name in enumerate(np.asarray(feature_names)[available].tolist()):
        statistics = {
            "median": float(medians[index]),
            "mean": float(scaler.mean_[index]),
            "variance": float(scaler.var_[index]),
            "missing_before_imputation": int(observed_missing_counts[index]),
        }
        if scaler.var_[index] == 0:
            dropped[name] = {"reason": "zero_variance", **statistics}
        else:
            fitted[name] = {**statistics, "scale": float(scaler.scale_[index])}
    if not fitted:
        raise ValueError("All numeric training features are missing or constant")
    return fitted, dropped
