import numpy as np
import pytest
import torch

from src.config_loader import load_config
from src.contracts import FeatureVector
from src.detection.autoencoder import (
    SymmetricAutoencoder,
    default_latent_dim,
    load_weights_npz,
    save_weights_npz,
)
from src.detection.scorer import AnomalyScorer
from src.detection.trainer import train_autoencoder


def test_architecture_latent_dim_rule_and_mse_equality():
    assert default_latent_dim(12) == 8
    assert default_latent_dim(5) == 4
    with pytest.raises(ValueError):
        default_latent_dim(1)

    model = SymmetricAutoencoder(input_dim=10)
    assert model.hidden_dims == (64, 32)
    assert model.latent_dim == 8
    model.eval()

    x = torch.randn(16, 10, dtype=torch.float32)
    with torch.no_grad():
        x_hat = model(x)
        scores = model.reconstruction_error(x).numpy()
    expected = np.mean((x.numpy() - x_hat.numpy()) ** 2, axis=1)
    assert np.allclose(scores, expected, atol=1e-6)


def test_train_autoencoder_converges_and_separates_anomalies_reproducibly():
    rng = np.random.default_rng(42)
    normal_train = rng.normal(loc=0.0, scale=0.25, size=(400, 10)).astype(np.float32)
    normal_val = rng.normal(loc=0.0, scale=0.25, size=(100, 10)).astype(np.float32)
    anomalies = rng.normal(loc=5.0, scale=0.5, size=(50, 10)).astype(np.float32)

    config = load_config()
    config["max_epochs"] = 25
    config["train_batch_size"] = 64

    result_1 = train_autoencoder(normal_train, normal_val, config)
    result_2 = train_autoencoder(normal_train, normal_val, config)

    assert result_1.best_val_loss == pytest.approx(result_2.best_val_loss, rel=1e-6)
    assert result_1.best_epoch >= 1

    scorer = AnomalyScorer(result_1.model)
    val_scores = scorer.score_batch(normal_val)
    anomaly_scores = scorer.score_batch(anomalies)
    assert float(np.median(anomaly_scores)) > float(np.max(val_scores)) * 5.0


def test_pickle_free_npz_roundtrip_and_mismatch_rejection(tmp_path):
    model = SymmetricAutoencoder(input_dim=8)
    weights_path = tmp_path / "weights.npz"
    digest = save_weights_npz(model, weights_path)
    assert len(digest) == 64

    reloaded = SymmetricAutoencoder.from_architecture_spec(model.architecture_spec())
    load_weights_npz(reloaded, weights_path)

    sample = np.linspace(-1.0, 1.0, 8, dtype=np.float32)
    vec = FeatureVector(
        record_id="r:1",
        preprocessing_id="prep-test",
        feature_names=tuple(f"f{i}" for i in range(8)),
        feature_values=sample,
    )
    assert AnomalyScorer(model).score_vector(vec) == pytest.approx(
        AnomalyScorer(reloaded).score_vector(vec), abs=1e-7
    )

    wrong_dim_model = SymmetricAutoencoder(input_dim=6)
    with pytest.raises(ValueError, match="Shape mismatch"):
        load_weights_npz(wrong_dim_model, weights_path)


def test_scorer_rejects_non_finite_inputs():
    model = SymmetricAutoencoder(input_dim=4)
    scorer = AnomalyScorer(model)
    bad_vec = FeatureVector(
        record_id="r:bad",
        preprocessing_id="prep-test",
        feature_names=("f0", "f1", "f2", "f3"),
        feature_values=np.array([0.0, np.nan, 1.0, 0.0], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="non-finite"):
        scorer.score_vector(bad_vec)
