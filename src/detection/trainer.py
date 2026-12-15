"""Deterministic training loop with Adam, MSE loss, and early stopping for M03 Autoencoder."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import random
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.detection.autoencoder import DEFAULT_HIDDEN_DIMS, SymmetricAutoencoder


@dataclass(frozen=True, slots=True)
class TrainingResult:
    model: SymmetricAutoencoder
    architecture: dict[str, Any]
    best_epoch: int
    epochs_ran: int
    best_val_loss: float
    final_train_loss: float
    history: tuple[dict[str, float | int], ...]
    device: str
    seed: int
    hyperparameters: dict[str, Any]


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible training (SDD 9.6)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _validate_matrix(matrix: NDArray[np.floating], name: str) -> NDArray[np.float32]:
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] < 2:
        raise ValueError(f"{name} must be a non-empty 2D matrix with at least 2 features")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def _resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested in config, but CUDA is not available")
    return torch.device(requested)


def _evaluate_loss(
    model: SymmetricAutoencoder, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> float:
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)
            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)
            batch_size = batch.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_count += batch_size
    return total_loss / total_count


def train_autoencoder(
    train_matrix: NDArray[np.floating],
    val_matrix: NDArray[np.floating],
    config: Mapping[str, Any],
    *,
    hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
    latent_dim: int | None = None,
) -> TrainingResult:
    """Train SymmetricAutoencoder on normal training data and keep best validation weights (SDD 4.2.1)."""
    train_data = _validate_matrix(train_matrix, "train_matrix")
    val_data = _validate_matrix(val_matrix, "val_matrix")
    if train_data.shape[1] != val_data.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch between train ({train_data.shape[1]}) and val ({val_data.shape[1]})"
        )

    seed = int(config["seed"])
    device_name = str(config["device"])
    learning_rate = float(config["learning_rate"])
    batch_size = int(config["train_batch_size"])
    max_epochs = int(config["max_epochs"])
    patience = int(config["early_stopping_patience"])

    set_deterministic_seed(seed)
    device = _resolve_device(device_name)

    model = SymmetricAutoencoder(
        input_dim=train_data.shape[1],
        hidden_dims=hidden_dims,
        latent_dim=latent_dim,
    ).to(device)

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_data)),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(val_data)),
        batch_size=batch_size,
        shuffle=False,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss(reduction="mean")

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = deepcopy(model.state_dict())
    stale_epochs = 0
    history: list[dict[str, float | int]] = []
    final_train_loss = float("inf")

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss encountered at epoch {epoch}")
            loss.backward()
            optimizer.step()
            count = batch.shape[0]
            running_loss += float(loss.item()) * count
            seen += count

        train_loss = running_loss / seen
        val_loss = _evaluate_loss(model, val_loader, criterion, device)
        if not np.isfinite(val_loss):
            raise ValueError(f"Non-finite validation loss encountered at epoch {epoch}")

        final_train_loss = train_loss
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    return TrainingResult(
        model=model,
        architecture=model.architecture_spec(),
        best_epoch=best_epoch,
        epochs_ran=len(history),
        best_val_loss=best_val_loss,
        final_train_loss=final_train_loss,
        history=tuple(history),
        device=device_name,
        seed=seed,
        hyperparameters={
            "optimizer": "Adam",
            "loss": "MSE",
            "learning_rate": learning_rate,
            "train_batch_size": batch_size,
            "max_epochs": max_epochs,
            "early_stopping_patience": patience,
            "seed": seed,
            "device": device_name,
        },
    )
