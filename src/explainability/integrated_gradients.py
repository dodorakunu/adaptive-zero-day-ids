"""PyTorch Autograd Integrated Gradients explainability for Autoencoder MSE scores (M07)."""

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from math import isfinite
from time import perf_counter_ns
from typing import Any
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
import torch

from src.contracts import Explanation, FeatureVector
from src.detection.autoencoder import SymmetricAutoencoder
from src.registry.bundle_store import LoadedBundle

METHOD_NAME = "integrated_gradients"


def group_contributions(
    contributions: Mapping[str, float],
    feature_groups: Mapping[str, Sequence[str]] | None,
) -> dict[str, float]:
    """Aggregate one-hot encoded feature contributions into logical feature groups."""
    if not feature_groups:
        return {str(name): float(val) for name, val in contributions.items()}

    grouped: dict[str, float] = {}
    consumed: set[str] = set()

    for group_name, members in feature_groups.items():
        present = [member for member in members if member in contributions]
        if present:
            grouped[str(group_name)] = float(sum(contributions[member] for member in present))
            consumed.update(present)

    for name, val in contributions.items():
        if name not in consumed:
            grouped[str(name)] = float(val)

    return grouped


def top_contributing_features(
    contributions: Mapping[str, float],
    *,
    top_k: int = 5,
    by_abs: bool = True,
) -> list[tuple[str, float]]:
    """Return top-k features ordered by absolute (or signed) attribution magnitude."""
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    key_fn = (lambda item: abs(item[1])) if by_abs else (lambda item: item[1])
    ordered = sorted(
        ((str(k), float(v)) for k, v in contributions.items()),
        key=key_fn,
        reverse=True,
    )
    return ordered[:top_k]


class IntegratedGradientsExplainer:
    """Compute Integrated Gradients attributions for SymmetricAutoencoder reconstruction MSE."""

    def __init__(
        self,
        model: SymmetricAutoencoder,
        *,
        model_id: str,
        feature_names: Sequence[str],
        reference_vector: NDArray[np.floating],
        reference_id: str,
        feature_groups: Mapping[str, Sequence[str]] | None = None,
        steps: int = 32,
        enabled: bool = True,
        device: str = "cpu",
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(reference_id, str) or not reference_id.strip():
            raise ValueError("reference_id must be a non-empty string")
        if type(steps) is not int or steps <= 0:
            raise ValueError("steps must be a positive integer")
        if type(enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested for XAI, but CUDA is not available")

        names = tuple(str(name) for name in feature_names)
        if len(names) != model.input_dim or len(set(names)) != len(names):
            raise ValueError(
                f"feature_names must contain {model.input_dim} unique names, got {len(names)}"
            )

        ref = np.asarray(reference_vector, dtype=np.float32)
        if ref.ndim != 1 or ref.shape[0] != model.input_dim:
            raise ValueError(
                f"reference_vector must be 1D with length {model.input_dim}, got shape {ref.shape}"
            )
        if not np.isfinite(ref).all():
            raise ValueError("reference_vector contains non-finite values")

        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.model_id = model_id
        self.feature_names = names
        self.reference_id = reference_id
        self.feature_groups: dict[str, tuple[str, ...]] = (
            {str(k): tuple(str(c) for c in cols) for k, cols in feature_groups.items()}
            if feature_groups
            else {}
        )
        self.steps = steps
        self.enabled = enabled

        self._reference_np = ref.copy()
        self._reference_np.setflags(write=False)
        self._reference_tensor = torch.from_numpy(ref.copy()).to(self.device)

    @classmethod
    def from_loaded_bundle(
        cls,
        loaded: LoadedBundle,
        config: Mapping[str, Any],
    ) -> "IntegratedGradientsExplainer":
        """Construct an explainer directly from an active LoadedBundle and central config."""
        return cls(
            loaded.model,
            model_id=loaded.bundle.model_id,
            feature_names=loaded.transformer.feature_names,
            reference_vector=loaded.transformer.reference_vector,
            reference_id=loaded.transformer.preprocessing_id,
            feature_groups=loaded.transformer.feature_groups,
            steps=int(config["ig_steps"]),
            enabled=bool(config["xai_enabled"]),
            device=str(config["device"]),
        )

    @property
    def reference_vector(self) -> NDArray[np.float32]:
        return self._reference_np

    def _compute_attributions(
        self, values: NDArray[np.float32]
    ) -> tuple[NDArray[np.float64], dict[str, float]]:
        """Compute midpoint-rule Integrated Gradients in a single batched autograd pass."""
        self.model.eval()
        x = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).to(self.device)
        baseline = self._reference_tensor
        diff = x - baseline

        # Midpoint Riemann rule: alpha_k = (k + 0.5) / steps for k = 0..steps-1
        alphas = (
            (torch.arange(self.steps, dtype=torch.float32, device=self.device) + 0.5)
            / float(self.steps)
        ).unsqueeze(1)
        interpolated = (baseline.unsqueeze(0) + alphas * diff.unsqueeze(0)).detach().requires_grad_(True)

        with torch.enable_grad():
            step_scores = self.model.reconstruction_error(interpolated)
            grads = torch.autograd.grad(
                outputs=step_scores.sum(),
                inputs=interpolated,
                create_graph=False,
                retain_graph=False,
            )[0]

        avg_grads = grads.mean(dim=0)
        attributions = (diff * avg_grads).detach().cpu().numpy().astype(np.float64)
        if not np.isfinite(attributions).all():
            raise ValueError("Integrated Gradients produced non-finite attributions")

        with torch.no_grad():
            input_score = float(self.model.reconstruction_error(x.unsqueeze(0)).item())
            baseline_score = float(self.model.reconstruction_error(baseline.unsqueeze(0)).item())

        score_delta = input_score - baseline_score
        attribution_sum = float(np.sum(attributions))
        completeness_delta = abs(attribution_sum - score_delta)
        if not (isfinite(input_score) and isfinite(baseline_score) and isfinite(completeness_delta)):
            raise ValueError("Non-finite score encountered during completeness verification")

        diagnostics = {
            "input_score": input_score,
            "baseline_score": baseline_score,
            "score_delta": score_delta,
            "attribution_sum": attribution_sum,
            "completeness_delta": completeness_delta,
        }
        return attributions, diagnostics

    def explain_with_diagnostics(
        self,
        feature_vector: FeatureVector,
        *,
        result_id: str,
        explanation_id: str | None = None,
        fail_safe: bool = False,
    ) -> tuple[Explanation, dict[str, Any]]:
        """Explain one FeatureVector and return both Explanation contract and diagnostics."""
        if not isinstance(result_id, str) or not result_id.strip():
            raise ValueError("result_id must be a non-empty string")

        resolved_id = explanation_id or f"exp-{uuid4().hex[:12]}"

        if not self.enabled:
            exp = Explanation(
                explanation_id=resolved_id,
                result_id=result_id,
                model_id=self.model_id,
                method=METHOD_NAME,
                reference_id=self.reference_id,
                contributions={},
                status="disabled",
                completed_at=datetime.now(timezone.utc),
                duration_ns=0,
            )
            return exp, {"enabled": False}

        started_ns = perf_counter_ns()
        try:
            if feature_vector.preprocessing_id != self.reference_id:
                raise ValueError(
                    f"Preprocessing mismatch: expected {self.reference_id!r}, "
                    f"got {feature_vector.preprocessing_id!r}"
                )
            if tuple(feature_vector.feature_names) != self.feature_names:
                raise ValueError("FeatureVector feature_names do not match explainer schema")

            values = np.asarray(feature_vector.feature_values, dtype=np.float32)
            if values.ndim != 1 or values.shape[0] != self.model.input_dim:
                raise ValueError(
                    f"Expected 1D feature vector of length {self.model.input_dim}, got shape {values.shape}"
                )
            if not np.isfinite(values).all():
                raise ValueError("FeatureVector contains non-finite values")

            attributions, diagnostics = self._compute_attributions(values)
            duration_ns = max(1, perf_counter_ns() - started_ns)
            contributions = {
                name: float(val) for name, val in zip(self.feature_names, attributions, strict=True)
            }
            exp = Explanation(
                explanation_id=resolved_id,
                result_id=result_id,
                model_id=self.model_id,
                method=METHOD_NAME,
                reference_id=self.reference_id,
                contributions=contributions,
                status="completed",
                completed_at=datetime.now(timezone.utc),
                duration_ns=duration_ns,
            )
            grouped = group_contributions(contributions, self.feature_groups)
            diagnostics["grouped_contributions"] = grouped
            diagnostics["top_features"] = top_contributing_features(grouped, top_k=5)
            return exp, diagnostics
        except Exception as exc:
            if not fail_safe:
                raise
            duration_ns = max(1, perf_counter_ns() - started_ns)
            failed = Explanation(
                explanation_id=resolved_id,
                result_id=result_id,
                model_id=self.model_id,
                method=METHOD_NAME,
                reference_id=self.reference_id,
                contributions={},
                status="failed",
                completed_at=datetime.now(timezone.utc),
                duration_ns=duration_ns,
            )
            return failed, {"error": str(exc)}

    def explain(
        self,
        feature_vector: FeatureVector,
        *,
        result_id: str,
        explanation_id: str | None = None,
        fail_safe: bool = False,
    ) -> Explanation:
        """Compute Integrated Gradients Explanation contract for one FeatureVector."""
        explanation, _ = self.explain_with_diagnostics(
            feature_vector,
            result_id=result_id,
            explanation_id=explanation_id,
            fail_safe=fail_safe,
        )
        return explanation

    def explain_batch(
        self,
        feature_vectors: Sequence[FeatureVector],
        *,
        result_ids: Sequence[str],
        fail_safe: bool = False,
    ) -> list[Explanation]:
        """Compute Integrated Gradients explanations for a sequence of FeatureVectors."""
        if len(feature_vectors) != len(result_ids):
            raise ValueError("feature_vectors and result_ids must have equal length")
        return [
            self.explain(vec, result_id=rid, fail_safe=fail_safe)
            for vec, rid in zip(feature_vectors, result_ids, strict=True)
        ]
