"""Explainable AI (M07): Integrated Gradients attributions for anomaly detection."""

from src.explainability.integrated_gradients import (
    METHOD_NAME,
    IntegratedGradientsExplainer,
    group_contributions,
    top_contributing_features,
)

__all__ = [
    "IntegratedGradientsExplainer",
    "METHOD_NAME",
    "group_contributions",
    "top_contributing_features",
]
