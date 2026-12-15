"""Symmetric fully-connected Autoencoder and pickle-free NPZ weight persistence (M03)."""

from collections.abc import Mapping, Sequence
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

DEFAULT_HIDDEN_DIMS: tuple[int, ...] = (64, 32)
DEFAULT_MAX_LATENT_DIM = 8


def default_latent_dim(input_dim: int) -> int:
    """Compute latent dimension k = min(8, d - 1) for d >= 2 per SDD 4.2."""
    if input_dim < 2:
        raise ValueError(f"Autoencoder input_dim must be >= 2, got {input_dim}")
    return min(DEFAULT_MAX_LATENT_DIM, input_dim - 1)


class SymmetricAutoencoder(nn.Module):
    """Symmetric fully-connected autoencoder: d -> 64 -> 32 -> k -> 32 -> 64 -> d."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
        latent_dim: int | None = None,
    ) -> None:
        super().__init__()
        if type(input_dim) is not int or input_dim < 2:
            raise ValueError(f"input_dim must be an integer >= 2, got {input_dim!r}")

        hidden = tuple(hidden_dims)
        if not hidden or any(type(width) is not int or width <= 0 for width in hidden):
            raise ValueError("hidden_dims must be a non-empty sequence of positive integers")

        resolved_latent = default_latent_dim(input_dim) if latent_dim is None else latent_dim
        if type(resolved_latent) is not int or not (1 <= resolved_latent < input_dim):
            raise ValueError(
                f"latent_dim must satisfy 1 <= latent_dim < input_dim ({input_dim}), got {resolved_latent!r}"
            )

        self.input_dim = input_dim
        self.hidden_dims = hidden
        self.latent_dim = resolved_latent

        encoder_layers: list[nn.Module] = []
        in_features = input_dim
        for width in hidden:
            encoder_layers.append(nn.Linear(in_features, width))
            encoder_layers.append(nn.ReLU())
            in_features = width
        encoder_layers.append(nn.Linear(in_features, resolved_latent))
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers: list[nn.Module] = []
        in_features = resolved_latent
        for width in reversed(hidden):
            decoder_layers.append(nn.Linear(in_features, width))
            decoder_layers.append(nn.ReLU())
            in_features = width
        decoder_layers.append(nn.Linear(in_features, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x: Tensor) -> Tensor:
        return self.encoder(x)

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z)

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))

    def reconstruction_error(self, x: Tensor) -> Tensor:
        """Compute per-sample MSE anomaly score s(x) = (1/d) * sum((x_i - x_hat_i)^2)."""
        reconstructed = self.forward(x)
        return torch.mean((x - reconstructed) ** 2, dim=-1)

    def architecture_spec(self) -> dict[str, Any]:
        return {
            "type": "SymmetricAutoencoder",
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "latent_dim": self.latent_dim,
            "hidden_activation": "relu",
            "output_activation": "linear",
        }

    @classmethod
    def from_architecture_spec(cls, spec: Mapping[str, Any]) -> "SymmetricAutoencoder":
        if spec.get("type") != "SymmetricAutoencoder":
            raise ValueError(f"Unsupported model architecture type: {spec.get('type')!r}")
        if spec.get("hidden_activation") != "relu" or spec.get("output_activation") != "linear":
            raise ValueError("Unsupported activation specification in model manifest")
        return cls(
            input_dim=spec["input_dim"],
            hidden_dims=spec["hidden_dims"],
            latent_dim=spec["latent_dim"],
        )


def save_weights_npz(model: SymmetricAutoencoder, path: Path) -> str:
    """Save model weights atomically as a pickle-free NPZ archive and return its SHA-256 digest."""
    arrays: dict[str, np.ndarray] = {}
    for key, tensor in model.state_dict().items():
        array = tensor.detach().cpu().numpy().astype(np.float32, copy=False)
        if not np.isfinite(array).all():
            raise ValueError(f"Cannot save non-finite weight tensor: {key}")
        arrays[key] = array

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        temp_file = Path(scratch) / destination.name
        with temp_file.open("wb") as stream:
            np.savez(stream, **arrays)
        with temp_file.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        temp_file.replace(destination)
    return digest


def load_weights_npz(model: SymmetricAutoencoder, path: Path) -> None:
    """Load and validate model weights from an NPZ archive with allow_pickle=False (SDD 5.5)."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Model weight file not found: {source}")

    expected_state = model.state_dict()
    with np.load(source, allow_pickle=False) as archive:
        archive_keys = set(archive.files)
        expected_keys = set(expected_state.keys())
        if archive_keys != expected_keys:
            missing = sorted(expected_keys - archive_keys)
            extra = sorted(archive_keys - expected_keys)
            raise ValueError(
                f"Weight archive keys do not match model architecture (missing={missing}, extra={extra})"
            )

        restored: dict[str, Tensor] = {}
        for key, template in expected_state.items():
            array = archive[key]
            if tuple(array.shape) != tuple(template.shape):
                raise ValueError(
                    f"Shape mismatch for weight {key!r}: expected {tuple(template.shape)}, got {tuple(array.shape)}"
                )
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite values detected in weight {key!r}")
            restored[key] = torch.from_numpy(np.array(array, dtype=np.float32, copy=True)).to(
                dtype=template.dtype, device=template.device
            )

    model.load_state_dict(restored, strict=True)
