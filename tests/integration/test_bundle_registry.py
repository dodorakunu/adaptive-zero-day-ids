from datetime import datetime, timezone
import json

import numpy as np
import pytest

from src.config_loader import load_config
from src.detection.autoencoder import SymmetricAutoencoder
from src.detection.scorer import AnomalyScorer
from src.detection.trainer import train_autoencoder
from src.ingestion.feature_mapper import map_flow_record
from src.preprocessing.transformer import FeatureTransformer, fit_preprocessing_records
from src.registry.bundle_store import BundleStore
from src.threshold.calibrator import calibrate_initial_threshold


def _make_records(count: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    records = []
    for seq in range(1, count + 1):
        row = {
            "Protocol": "6" if seq % 3 else "17",
            "Flow Duration": float(100 + rng.uniform(0, 50)),
            "Total Fwd Packets": int(rng.integers(1, 10)),
            "Total Backward Packets": int(rng.integers(1, 10)),
            "Total Length of Fwd Packets": float(rng.uniform(50, 500)),
            "Total Length of Bwd Packets": float(rng.uniform(50, 500)),
            "Flow Packets/s": float(rng.uniform(10, 100)),
            "Flow Bytes/s": float(rng.uniform(500, 5000)),
            "Packet Length Mean": float(rng.uniform(40, 200)),
            "Flow IAT Mean": float(rng.uniform(1, 20)),
        }
        records.append(
            map_flow_record(
                row,
                source_id="Monday.csv",
                seq=seq,
                event_time=None,
                received_at=datetime(2026, 12, 14, tzinfo=timezone.utc),
            )
        )
    return records


def _register_bundle(store: BundleStore, seed: int, bundle_id: str):
    records = _make_records(90, seed=seed)
    prep_artifact, _ = fit_preprocessing_records(records[:60])
    prep_id, _, _ = store.save_preprocessing(prep_artifact)
    transformer = FeatureTransformer(prep_artifact)

    train_mat, _, _ = transformer.transform_batch_matrix(records[:50])
    val_mat, _, _ = transformer.transform_batch_matrix(records[50:70])
    cal_mat, _, _ = transformer.transform_batch_matrix(records[70:])

    config = load_config()
    config["max_epochs"] = 5
    config["train_batch_size"] = 16
    config["seed"] = seed

    trained = train_autoencoder(train_mat, val_mat, config)
    model_id, _, _, _ = store.save_model(
        trained.model,
        preprocessing_id=prep_id,
        hyperparameters=trained.hyperparameters,
        training_summary={"best_epoch": trained.best_epoch, "best_val_loss": trained.best_val_loss},
    )
    cal_scores = AnomalyScorer(trained.model).score_batch(cal_mat)
    thr_artifact = calibrate_initial_threshold(cal_scores, model_id=model_id, quantile=config["threshold_quantile"])
    thr_id, _, _ = store.save_threshold(thr_artifact)

    return store.create_bundle(
        model_id=model_id,
        preprocessing_id=prep_id,
        threshold_id=thr_id,
        bundle_id=bundle_id,
    )


def test_bundle_activation_tamper_detection_and_rollback(tmp_path):
    store = BundleStore(tmp_path / "artifacts")
    b1 = _register_bundle(store, seed=11, bundle_id="bundle-v1")
    b2 = _register_bundle(store, seed=22, bundle_id="bundle-v2")

    loaded_v1 = store.activate_bundle(b1.bundle_id)
    assert loaded_v1.bundle.bundle_id == "bundle-v1"
    loaded_v2 = store.activate_bundle(b2.bundle_id)
    assert loaded_v2.bundle.bundle_id == "bundle-v2"

    # Re-creating an existing bundle version must fail (immutability rule SDD 5.6)
    with pytest.raises(FileExistsError):
        store.create_bundle(
            model_id=b2.model_id,
            preprocessing_id=b2.preprocessing_id,
            threshold_id=b2.threshold_id,
            bundle_id="bundle-v2",
        )

    # Tamper with v2 weights file -> SHA-256 integrity check must reject v2 (QA-09)
    v2_weights = store.models_dir / b2.model_id / "weights.npz"
    v2_weights.write_bytes(v2_weights.read_bytes() + b"corrupt")

    with pytest.raises(ValueError, match="SHA-256 integrity check failed"):
        store.load_active_bundle()

    # Fallback mode recovers previous verified v1 bundle (SDD Table 14)
    recovered = store.load_active_bundle(fallback_to_previous=True)
    assert recovered.bundle.bundle_id == "bundle-v1"

    # Explicit rollback restores v1 as active pointer (QA-14)
    rolled_back = store.rollback_active_bundle()
    assert rolled_back.bundle.bundle_id == "bundle-v1"
    assert store.load_active_bundle().bundle.bundle_id == "bundle-v1"


def test_rejects_incompatible_model_and_preprocessing_dimensions(tmp_path):
    store = BundleStore(tmp_path / "artifacts")
    records = _make_records(40, seed=5)
    prep_artifact, _ = fit_preprocessing_records(records)
    prep_id, _, _ = store.save_preprocessing(prep_artifact)

    wrong_model = SymmetricAutoencoder(input_dim=3)
    with pytest.raises(ValueError, match="does not match preprocessing input_dim"):
        store.save_model(
            wrong_model,
            preprocessing_id=prep_id,
            hyperparameters={},
            training_summary={},
        )
