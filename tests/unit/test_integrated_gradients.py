from datetime import datetime, timezone

import numpy as np
import pytest

from src.application.static_pipeline import train_initial_bundle
from src.config_loader import load_config
from src.contracts import FeatureVector
from src.explainability import (
    METHOD_NAME,
    IntegratedGradientsExplainer,
    group_contributions,
    top_contributing_features,
)
from src.ingestion.feature_mapper import map_flow_record


def _make_normal_records(count: int, seed: int, seq_start: int = 1):
    rng = np.random.default_rng(seed)
    records = []
    for offset in range(count):
        row = {
            "Protocol": "6" if offset % 3 else "17",
            "Flow Duration": float(max(10.0, 1000.0 + rng.normal(0.0, 20.0))),
            "Total Fwd Packets": int(max(1, round(10 + rng.normal(0.0, 1.0)))),
            "Total Backward Packets": int(max(1, round(8 + rng.normal(0.0, 1.0)))),
            "Total Length of Fwd Packets": float(max(1.0, 600.0 + rng.normal(0.0, 15.0))),
            "Total Length of Bwd Packets": float(max(1.0, 450.0 + rng.normal(0.0, 12.0))),
            "Flow Packets/s": float(max(1.0, 18.0 + rng.normal(0.0, 0.5))),
            "Flow Bytes/s": float(max(1.0, 1050.0 + rng.normal(0.0, 25.0))),
            "Packet Length Mean": float(max(1.0, 65.0 + rng.normal(0.0, 2.0))),
            "Flow IAT Mean": float(max(1.0, 55.0 + rng.normal(0.0, 2.0))),
        }
        records.append(
            map_flow_record(
                row,
                source_id="Monday.csv",
                seq=seq_start + offset,
                event_time=None,
                received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
            )
        )
    return records


def _train_bundle(tmp_path):
    config = load_config()
    config["max_epochs"] = 18
    config["train_batch_size"] = 64
    config["threshold_quantile"] = 0.99
    loaded = train_initial_bundle(
        _make_normal_records(240, seed=1, seq_start=1),
        _make_normal_records(60, seed=2, seq_start=1001),
        _make_normal_records(100, seed=3, seq_start=2001),
        config=config,
        artifacts_root=tmp_path / "artifacts",
        bundle_id="bundle-xai-test",
    )
    return loaded, config


def test_integrated_gradients_completeness_baseline_and_localization(tmp_path):
    loaded, config = _train_bundle(tmp_path)
    config["ig_steps"] = 64
    explainer = IntegratedGradientsExplainer.from_loaded_bundle(loaded, config)

    # 1. Baseline input -> all contributions identically zero
    baseline_vec = FeatureVector(
        record_id="baseline:0",
        preprocessing_id=loaded.transformer.preprocessing_id,
        feature_names=loaded.transformer.feature_names,
        feature_values=loaded.transformer.reference_vector.copy(),
    )
    base_exp, base_diag = explainer.explain_with_diagnostics(baseline_vec, result_id="res-base")
    assert base_exp.status == "completed"
    assert base_exp.method == METHOD_NAME
    assert base_exp.duration_ns is not None and base_exp.duration_ns > 0
    assert all(abs(v) < 1e-9 for v in base_exp.contributions.values())
    assert base_diag["completeness_delta"] < 1e-6

    # 2. Perturb a single feature strongly -> completeness holds & perturbed feature dominates
    perturbed = loaded.transformer.reference_vector.copy()
    target_idx = loaded.transformer.feature_names.index("fwd_packets")
    perturbed[target_idx] += 12.0
    anom_vec = FeatureVector(
        record_id="attack:1",
        preprocessing_id=loaded.transformer.preprocessing_id,
        feature_names=loaded.transformer.feature_names,
        feature_values=perturbed,
    )
    exp, diag = explainer.explain_with_diagnostics(anom_vec, result_id="res-atk")

    assert exp.status == "completed"
    assert exp.model_id == loaded.bundle.model_id
    assert exp.reference_id == loaded.transformer.preprocessing_id
    assert diag["score_delta"] > 1.0
    # Midpoint Riemann completeness tolerance (< 3% of score delta for 64 steps on ReLU AE)
    assert diag["completeness_delta"] < 0.03 * abs(diag["score_delta"]) + 1e-3

    # Perturbed feature must be the #1 driver
    ranked = top_contributing_features(exp.contributions, top_k=3)
    assert ranked[0][0] == "fwd_packets"
    assert ranked[0][1] > 0.0

    # Grouping preserves total attribution sum
    grouped = group_contributions(exp.contributions, loaded.transformer.feature_groups)
    assert "protocol" in grouped
    assert sum(grouped.values()) == pytest.approx(sum(exp.contributions.values()), rel=1e-6)

    # Model state untouched: still eval() and no parameter gradients allocated
    assert not loaded.model.training
    assert all(param.grad is None for param in loaded.model.parameters())


def test_integrated_gradients_disabled_and_fail_safe_modes(tmp_path):
    loaded, config = _train_bundle(tmp_path)
    disabled_cfg = dict(config)
    disabled_cfg["xai_enabled"] = False
    disabled_explainer = IntegratedGradientsExplainer.from_loaded_bundle(loaded, disabled_cfg)

    vec = FeatureVector(
        record_id="r:1",
        preprocessing_id=loaded.transformer.preprocessing_id,
        feature_names=loaded.transformer.feature_names,
        feature_values=loaded.transformer.reference_vector.copy(),
    )
    exp_disabled = disabled_explainer.explain(vec, result_id="res-dis")
    assert exp_disabled.status == "disabled"
    assert exp_disabled.contributions == {}
    assert exp_disabled.duration_ns == 0

    # Strict mode raises on preprocessing mismatch; fail_safe returns failed Explanation
    explainer = IntegratedGradientsExplainer.from_loaded_bundle(loaded, config)
    wrong_vec = FeatureVector(
        record_id="r:bad",
        preprocessing_id="prep-wrong",
        feature_names=loaded.transformer.feature_names,
        feature_values=loaded.transformer.reference_vector.copy(),
    )
    with pytest.raises(ValueError, match="Preprocessing mismatch"):
        explainer.explain(wrong_vec, result_id="res-bad", fail_safe=False)

    exp_failed = explainer.explain(wrong_vec, result_id="res-bad", fail_safe=True)
    assert exp_failed.status == "failed"
    assert exp_failed.contributions == {}

    # Batch explanation works cleanly
    batch = explainer.explain_batch([vec, vec], result_ids=["res-b1", "res-b2"])
    assert len(batch) == 2
    assert all(item.status == "completed" for item in batch)
