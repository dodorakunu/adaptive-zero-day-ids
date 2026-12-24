"""End-to-end adaptation safety, rollback, and latency budget scenarios (QA-14, PR-08)."""

from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import torch

from src.adaptation.validator import ValidationPolicy
from src.application.static_pipeline import train_initial_bundle
from src.application.unified_pipeline import UnifiedIDSPipeline
from src.config_loader import load_config
from src.contracts import DriftEvent
from src.explainability import IntegratedGradientsExplainer
from src.ingestion.feature_mapper import map_flow_record
from src.registry.bundle_store import BundleStore
from src.repository import SQLiteRepository
from src.ui import DashboardService


class _TriggeredDrift:
    def __init__(self, seqs: set[int]) -> None:
        self._seqs = set(seqs)

    def update(self, score: float, *, seq: int) -> DriftEvent | None:
        if seq in self._seqs:
            return DriftEvent(
                drift_id=f"drift-scenario-{seq}",
                bundle_id="bundle-v1",
                seq_start=0,
                seq_end=seq,
                detector_params={"stub": True},
                statistics={"score": score},
                detected_at=datetime.now(timezone.utc),
            )
        return None


def _normal(count: int, seed: int, *, seq_start: int = 1, duration_mean: float = 1000.0):
    rng = np.random.default_rng(seed)
    return [
        map_flow_record(
            {
                "Protocol": "6" if i % 4 else "17",
                "Flow Duration": float(max(10.0, duration_mean + rng.normal(0.0, 15.0))),
                "Total Fwd Packets": int(max(1, round(10 + rng.normal(0.0, 1.0)))),
                "Total Backward Packets": int(max(1, round(8 + rng.normal(0.0, 1.0)))),
                "Total Length of Fwd Packets": float(max(1.0, 600.0 + rng.normal(0.0, 12.0))),
                "Total Length of Bwd Packets": float(max(1.0, 450.0 + rng.normal(0.0, 10.0))),
                "Flow Packets/s": float(max(1.0, 18.0 + rng.normal(0.0, 0.4))),
                "Flow Bytes/s": float(max(1.0, 1050.0 + rng.normal(0.0, 20.0))),
                "Packet Length Mean": float(max(1.0, 65.0 + rng.normal(0.0, 1.5))),
                "Flow IAT Mean": float(max(1.0, 55.0 + rng.normal(0.0, 1.5))),
            },
            source_id="scenario.csv",
            seq=seq_start + i,
            event_time=None,
            received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
        )
        for i in range(count)
    ]


def _attacks(count: int, *, seq_start: int):
    return [
        map_flow_record(
            {
                "Protocol": "1",
                "Flow Duration": 50_000.0,
                "Total Fwd Packets": 500,
                "Total Backward Packets": 0,
                "Total Length of Fwd Packets": 90_000.0,
                "Total Length of Bwd Packets": 0.0,
                "Flow Packets/s": 10_000.0,
                "Flow Bytes/s": 500_000.0,
                "Packet Length Mean": 1400.0,
                "Flow IAT Mean": 0.5,
            },
            source_id="scenario.csv",
            seq=seq_start + i,
            event_time=None,
            received_at=datetime(2026, 12, 24, tzinfo=timezone.utc),
        )
        for i in range(count)
    ]


def test_scenario_qa14_poisoning_defense_benign_adaptation_and_operator_rollback(tmp_path):
    """Sustained attack burst must be rejected; benign drift adapts & rolls back cleanly via M09."""
    config = load_config()
    config["max_epochs"] = 14
    config["train_batch_size"] = 64
    config["threshold_quantile"] = 0.99
    config["adapt_lr"] = 0.001
    config["adapt_max_epochs"] = 6
    config["replay_buffer_size"] = 256

    artifacts_root = tmp_path / "artifacts"
    train_recs = _normal(220, seed=1, seq_start=1)
    loaded = train_initial_bundle(
        train_recs,
        _normal(60, seed=2, seq_start=1001),
        _normal(100, seed=3, seq_start=2001),
        config=config,
        artifacts_root=artifacts_root,
        bundle_id="bundle-v1",
    )
    store = BundleStore(artifacts_root)
    train_mat, _, _ = loaded.transformer.transform_batch_matrix(train_recs)
    orig_weights = {k: v.detach().clone() for k, v in loaded.model.state_dict().items()}

    db_path = tmp_path / "qa14.sqlite3"
    run_id = "run-qa14"
    with SQLiteRepository(db_path) as repo:
        unified = UnifiedIDSPipeline(
            bundle_store=store,
            repository=repo,
            config=config,
            run_id=run_id,
            bundle_id="bundle-v1",
            policy=ValidationPolicy(
                max_anomaly_ratio=0.10,
                min_confidence_ratio=0.70,
                min_accepted_samples=64,
                max_post_drift_loss_ratio=1.0,
                max_anchor_loss_ratio=3.0,
                max_anchor_fpr=0.10,
            ),
            min_post_drift_samples=100,
            adaptation_cooldown_records=0,
        )
        unified.seed_replay_anchors(train_mat)

        # Phase A: Drift at seq=10 followed by 100 zero-day attacks -> MUST REJECT poisoning
        unified.pipeline.detector = _TriggeredDrift({10})
        poison_stream = [*_normal(11, seed=10, seq_start=0), *_attacks(100, seq_start=11)]
        unified.process_records(poison_stream, start_seq=0, max_explanations=5)

        assert unified.pipeline.active_loaded.bundle.bundle_id == "bundle-v1"
        assert unified.pipeline.total_rejections == 1
        assert unified.pipeline.total_activations == 0
        for key, orig in orig_weights.items():
            assert torch.equal(orig, unified.pipeline.active_loaded.model.state_dict()[key])

        # Phase B: Drift at seq=115 followed by 100 mildly shifted benign flows -> MUST ACTIVATE
        unified.pipeline.detector = _TriggeredDrift({115})
        benign_stream = [
            *_normal(5, seed=11, seq_start=111, duration_mean=1000.0),
            *_normal(100, seed=12, seq_start=116, duration_mean=1018.0),
            *_attacks(3, seq_start=216),
        ]
        unified.process_records(benign_stream, start_seq=111, max_explanations=5)

        assert unified.pipeline.total_activations == 1
        adapted_bundle_id = unified.pipeline.active_loaded.bundle.bundle_id
        assert adapted_bundle_id != "bundle-v1"
        assert unified.explainer.model_id == unified.pipeline.active_loaded.bundle.model_id

    # Phase C: Operator rollback via DashboardService restores bundle-v1 and audits event in SQLite
    svc = DashboardService(db_path=db_path, artifacts_root=artifacts_root)
    rb = svc.rollback_active_bundle(reason="scenario_qa14_rollback", run_id=run_id)
    assert rb["previous_bundle_id"] == adapted_bundle_id
    assert rb["active_bundle_id"] == "bundle-v1"

    events = svc.get_drift_and_updates(run_id)["update_events"]
    statuses = [e["status"] for e in events]
    assert statuses == ["rejected", "activated", "rolled_back"]


def test_scenario_pr08_micro_batch_inference_and_xai_latency_budget(tmp_path):
    """Verify CPU micro-batch inference and single-anomaly IG XAI meet interactive latency budgets."""
    config = load_config()
    config["max_epochs"] = 10
    config["train_batch_size"] = 64
    config["model_adaptation"] = False
    config["ig_steps"] = 32

    artifacts_root = tmp_path / "artifacts"
    train_recs = _normal(200, seed=40, seq_start=1)
    loaded = train_initial_bundle(
        train_recs,
        _normal(60, seed=41, seq_start=1001),
        _normal(100, seed=42, seq_start=2001),
        config=config,
        artifacts_root=artifacts_root,
        bundle_id="bundle-perf",
    )
    store = BundleStore(artifacts_root)
    base_mat, _, _ = loaded.transformer.transform_batch_matrix(train_recs)
    # Tile to 4,096 records for stable micro-batch timing
    bench_mat = np.tile(base_mat, (21, 1))[:4096].astype(np.float32)

    db_path = tmp_path / "perf.sqlite3"
    with SQLiteRepository(db_path) as repo:
        unified = UnifiedIDSPipeline(
            bundle_store=store,
            repository=repo,
            config=config,
            run_id="run-pr08",
            bundle_id="bundle-perf",
            explain_anomalies=False,
        )
        summary = unified.process_matrix(bench_mat, start_seq=0, batch_size=128, max_explanations=0)

    inf_ms_per_record = summary["inference_seconds"] * 1000.0 / len(bench_mat)
    # Real CICIDS2017 achieves ~0.004-0.008 ms/rec; keep generous CI threshold to avoid flakiness
    assert inf_ms_per_record < 0.05, f"Micro-batch inference too slow: {inf_ms_per_record:.5f} ms/rec"

    # Single XAI Integrated Gradients explanation latency check
    explainer = IntegratedGradientsExplainer.from_loaded_bundle(loaded, config)
    atk_fvec = loaded.transformer.transform_record(_attacks(1, seq_start=9999)[0])
    t0 = perf_counter()
    exp = explainer.explain(atk_fvec, result_id="res-perf-xai")
    xai_ms = (perf_counter() - t0) * 1000.0
    assert exp.status == "completed"
    assert xai_ms < 200.0, f"Single XAI explanation too slow: {xai_ms:.2f} ms"
