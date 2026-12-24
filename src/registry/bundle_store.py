"""Versioned, immutable artifact and ActiveBundle registry with SHA-256 integrity and rollback (M10)."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import torch

from src.contracts import ActiveBundle
from src.detection.autoencoder import SymmetricAutoencoder, load_weights_npz, save_weights_npz
from src.detection.scorer import AnomalyScorer
from src.preprocessing.transformer import FeatureTransformer
from src.threshold.decider import ThresholdDecider

BUNDLE_MANIFEST_VERSION = 1


@dataclass(frozen=True, slots=True)
class LoadedBundle:
    bundle: ActiveBundle
    transformer: FeatureTransformer
    model: SymmetricAutoencoder
    scorer: AnomalyScorer
    decider: ThresholdDecider
    manifest: dict[str, Any]


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical_json_bytes(payload)
    with TemporaryDirectory(dir=path.parent) as scratch:
        temp = Path(scratch) / path.name
        temp.write_bytes(raw)
        digest = sha256(raw).hexdigest()
        temp.replace(path)
    return digest


class BundleStore:
    """Persist, verify, atomically activate, and roll back M02/M03/M06 bundles (SDD 5.6 & 5.7)."""

    def __init__(self, root: Path = Path("artifacts")) -> None:
        self.root = Path(root)
        self.preprocessing_dir = self.root / "preprocessing"
        self.models_dir = self.root / "models"
        self.thresholds_dir = self.root / "thresholds"
        self.bundles_dir = self.root / "bundles"
        self.active_pointer_path = self.bundles_dir / "active_bundle.json"

    def save_preprocessing(self, parameters: Mapping[str, Any]) -> tuple[str, Path, str]:
        """Validate and immutably save M02 preprocessing parameters."""
        transformer = FeatureTransformer(parameters)
        prep_id = transformer.preprocessing_id
        version_dir = self.preprocessing_dir / prep_id
        target = version_dir / "preprocessing.json"
        raw = _canonical_json_bytes(transformer.to_dict())
        digest = sha256(raw).hexdigest()

        if version_dir.exists():
            if target.is_file() and _sha256_file(target) == digest:
                return prep_id, target, digest
            raise FileExistsError(f"Preprocessing version already exists with different content: {prep_id}")

        self.preprocessing_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.preprocessing_dir) as scratch:
            staged = Path(scratch) / prep_id
            staged.mkdir()
            (staged / "preprocessing.json").write_bytes(raw)
            staged.rename(version_dir)
        return prep_id, target, digest

    def save_model(
        self,
        model: SymmetricAutoencoder,
        *,
        preprocessing_id: str,
        hyperparameters: Mapping[str, Any],
        training_summary: Mapping[str, Any],
        training_split: str = "normal_training",
        model_id: str | None = None,
    ) -> tuple[str, Path, str, str]:
        """Immutably save model weights (NPZ) and manifest (JSON) with SHA-256 digests."""
        prep_path = self.preprocessing_dir / preprocessing_id / "preprocessing.json"
        if not prep_path.is_file():
            raise FileNotFoundError(f"Referenced preprocessing version not found: {preprocessing_id}")
        transformer = FeatureTransformer.from_file(prep_path)
        if model.input_dim != transformer.input_dim:
            raise ValueError(
                f"Model input_dim ({model.input_dim}) does not match preprocessing "
                f"input_dim ({transformer.input_dim})"
            )

        resolved_model_id = model_id or f"model-{uuid4().hex[:12]}"
        version_dir = self.models_dir / resolved_model_id
        if version_dir.exists():
            raise FileExistsError(f"Model version already exists: {resolved_model_id}")

        self.models_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.models_dir) as scratch:
            staged = Path(scratch) / resolved_model_id
            staged.mkdir()
            weights_path = staged / "weights.npz"
            weights_sha256 = save_weights_npz(model, weights_path)

            manifest = {
                "artifact_version": 1,
                "model_id": resolved_model_id,
                "preprocessing_id": preprocessing_id,
                "training_split": training_split,
                "architecture": model.architecture_spec(),
                "hyperparameters": dict(hyperparameters),
                "training_summary": dict(training_summary),
                "weights_file": "weights.npz",
                "weights_sha256": weights_sha256,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            manifest_raw = _canonical_json_bytes(manifest)
            manifest_sha256 = sha256(manifest_raw).hexdigest()
            (staged / "model_manifest.json").write_bytes(manifest_raw)
            staged.rename(version_dir)

        return resolved_model_id, version_dir / "model_manifest.json", manifest_sha256, weights_sha256

    def save_threshold(self, metadata: Mapping[str, Any]) -> tuple[str, Path, str]:
        """Validate and immutably save M06 threshold artifact."""
        decider = ThresholdDecider(metadata)
        model_manifest_path = self.models_dir / decider.model_id / "model_manifest.json"
        if not model_manifest_path.is_file():
            raise FileNotFoundError(f"Referenced model version not found: {decider.model_id}")

        threshold_id = decider.threshold_id
        version_dir = self.thresholds_dir / threshold_id
        target = version_dir / "threshold.json"
        raw = _canonical_json_bytes(decider.to_dict())
        digest = sha256(raw).hexdigest()

        if version_dir.exists():
            if target.is_file():
                existing = json.loads(target.read_text(encoding="utf-8"))
                existing_core = {k: v for k, v in existing.items() if k != "created_at"}
                incoming_core = {k: v for k, v in decider.to_dict().items() if k != "created_at"}
                if existing_core == incoming_core:
                    return threshold_id, target, _sha256_file(target)
            raise FileExistsError(f"Threshold version already exists with different content: {threshold_id}")

        self.thresholds_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.thresholds_dir) as scratch:
            staged = Path(scratch) / threshold_id
            staged.mkdir()
            (staged / "threshold.json").write_bytes(raw)
            staged.rename(version_dir)
        return threshold_id, target, digest

    def create_bundle(
        self,
        *,
        model_id: str,
        preprocessing_id: str,
        threshold_id: str,
        valid_from_seq: int = 0,
        bundle_id: str | None = None,
    ) -> ActiveBundle:
        """Create and verify a versioned immutable bundle linking M02, M03, and M06."""
        if type(valid_from_seq) is not int or valid_from_seq < 0:
            raise ValueError("valid_from_seq must be a non-negative integer")

        prep_path = self.preprocessing_dir / preprocessing_id / "preprocessing.json"
        model_manifest_path = self.models_dir / model_id / "model_manifest.json"
        weights_path = self.models_dir / model_id / "weights.npz"
        threshold_path = self.thresholds_dir / threshold_id / "threshold.json"

        for required in (prep_path, model_manifest_path, weights_path, threshold_path):
            if not required.is_file():
                raise FileNotFoundError(f"Required bundle artifact missing: {required}")

        resolved_bundle_id = bundle_id or f"bundle-{uuid4().hex[:12]}"
        version_dir = self.bundles_dir / resolved_bundle_id
        if version_dir.exists():
            raise FileExistsError(f"Bundle version already exists: {resolved_bundle_id}")

        manifest = {
            "manifest_version": BUNDLE_MANIFEST_VERSION,
            "bundle_id": resolved_bundle_id,
            "model_id": model_id,
            "preprocessing_id": preprocessing_id,
            "threshold_id": threshold_id,
            "valid_from_seq": valid_from_seq,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "artifact_sha256": {
                "preprocessing": _sha256_file(prep_path),
                "model_manifest": _sha256_file(model_manifest_path),
                "model_weights": _sha256_file(weights_path),
                "threshold": _sha256_file(threshold_path),
            },
        }

        # Verify full compatibility and loadability BEFORE committing the bundle directory.
        self._verify_and_load_manifest(manifest, device="cpu")

        self.bundles_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.bundles_dir) as scratch:
            staged = Path(scratch) / resolved_bundle_id
            staged.mkdir()
            (staged / "bundle_manifest.json").write_bytes(_canonical_json_bytes(manifest))
            staged.rename(version_dir)

        return ActiveBundle(
            bundle_id=resolved_bundle_id,
            model_id=model_id,
            preprocessing_id=preprocessing_id,
            threshold_id=threshold_id,
            valid_from_seq=valid_from_seq,
        )

    def _verify_and_load_manifest(self, manifest: Mapping[str, Any], *, device: str = "cpu") -> LoadedBundle:
        if manifest.get("manifest_version") != BUNDLE_MANIFEST_VERSION:
            raise ValueError("Unsupported bundle manifest version")

        bundle_id = str(manifest["bundle_id"])
        model_id = str(manifest["model_id"])
        preprocessing_id = str(manifest["preprocessing_id"])
        threshold_id = str(manifest["threshold_id"])
        valid_from_seq = int(manifest["valid_from_seq"])
        digests = manifest.get("artifact_sha256")
        if not isinstance(digests, Mapping):
            raise ValueError(f"Bundle {bundle_id}: missing artifact_sha256 map")

        prep_path = self.preprocessing_dir / preprocessing_id / "preprocessing.json"
        model_manifest_path = self.models_dir / model_id / "model_manifest.json"
        weights_path = self.models_dir / model_id / "weights.npz"
        threshold_path = self.thresholds_dir / threshold_id / "threshold.json"

        file_checks = (
            ("preprocessing", prep_path),
            ("model_manifest", model_manifest_path),
            ("model_weights", weights_path),
            ("threshold", threshold_path),
        )
        for key, path in file_checks:
            if not path.is_file():
                raise FileNotFoundError(f"Bundle {bundle_id}: missing artifact file {path}")
            actual = _sha256_file(path)
            expected = digests.get(key)
            if actual != expected:
                raise ValueError(
                    f"Bundle {bundle_id}: SHA-256 integrity check failed for {key} ({path.name})"
                )

        transformer = FeatureTransformer.from_file(prep_path)
        if transformer.preprocessing_id != preprocessing_id:
            raise ValueError(f"Bundle {bundle_id}: preprocessing_id mismatch inside artifact")

        model_manifest = json.loads(model_manifest_path.read_text(encoding="utf-8"))
        if model_manifest.get("model_id") != model_id:
            raise ValueError(f"Bundle {bundle_id}: model_id mismatch inside model manifest")
        if model_manifest.get("preprocessing_id") != preprocessing_id:
            raise ValueError(
                f"Bundle {bundle_id}: model expects preprocessing {model_manifest.get('preprocessing_id')!r}, "
                f"but bundle references {preprocessing_id!r}"
            )
        if model_manifest.get("weights_sha256") != digests["model_weights"]:
            raise ValueError(f"Bundle {bundle_id}: weights_sha256 mismatch between model and bundle manifests")

        model = SymmetricAutoencoder.from_architecture_spec(model_manifest["architecture"])
        if model.input_dim != transformer.input_dim:
            raise ValueError(
                f"Bundle {bundle_id}: model input_dim ({model.input_dim}) != "
                f"preprocessing input_dim ({transformer.input_dim})"
            )
        load_weights_npz(model, weights_path)

        decider = ThresholdDecider.from_file(threshold_path)
        if decider.threshold_id != threshold_id:
            raise ValueError(f"Bundle {bundle_id}: threshold_id mismatch inside artifact")
        if decider.model_id != model_id:
            raise ValueError(
                f"Bundle {bundle_id}: threshold calibrated for model {decider.model_id!r}, "
                f"but bundle references {model_id!r}"
            )

        scorer = AnomalyScorer(model, device=device)
        # Smoke forward pass on reference vector to confirm end-to-end runtime compatibility (SDD Table 8).
        smoke_score = scorer.score_batch(transformer.reference_vector.reshape(1, -1))
        if smoke_score.shape != (1,) or not torch.isfinite(torch.tensor(smoke_score[0])):
            raise ValueError(f"Bundle {bundle_id}: failed model load smoke test")

        bundle = ActiveBundle(
            bundle_id=bundle_id,
            model_id=model_id,
            preprocessing_id=preprocessing_id,
            threshold_id=threshold_id,
            valid_from_seq=valid_from_seq,
        )
        return LoadedBundle(
            bundle=bundle,
            transformer=transformer,
            model=model,
            scorer=scorer,
            decider=decider,
            manifest=json.loads(json.dumps(manifest, allow_nan=False)),
        )

    def load_bundle(self, bundle_id: str, *, device: str = "cpu") -> LoadedBundle:
        """Load and strictly verify a specific bundle version."""
        manifest_path = self.bundles_dir / bundle_id / "bundle_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Bundle manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return self._verify_and_load_manifest(manifest, device=device)

    def _read_pointer(self) -> dict[str, Any] | None:
        if not self.active_pointer_path.is_file():
            return None
        return json.loads(self.active_pointer_path.read_text(encoding="utf-8"))

    def activate_bundle(self, bundle_id: str, *, device: str = "cpu") -> LoadedBundle:
        """Verify a bundle completely and atomically switch the active bundle pointer (SDD 5.6)."""
        loaded = self.load_bundle(bundle_id, device=device)
        existing = self._read_pointer()
        history: list[str] = list(existing.get("history", [])) if existing else []
        previous_active = existing.get("active_bundle_id") if existing else None
        if previous_active and previous_active != bundle_id:
            history = [entry for entry in history if entry != previous_active]
            history.append(previous_active)
        history = [entry for entry in history if entry != bundle_id]

        pointer = {
            "active_bundle_id": bundle_id,
            "history": history,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(self.active_pointer_path, pointer)
        return loaded

    def load_active_bundle(
        self, *, device: str = "cpu", fallback_to_previous: bool = False
    ) -> LoadedBundle:
        """Load the active bundle, optionally falling back to last verified bundle on corruption (SDD Table 14)."""
        pointer = self._read_pointer()
        if not pointer or not pointer.get("active_bundle_id"):
            raise FileNotFoundError("No active bundle is registered")

        active_id = str(pointer["active_bundle_id"])
        try:
            return self.load_bundle(active_id, device=device)
        except (ValueError, FileNotFoundError, json.JSONDecodeError) as primary_error:
            if not fallback_to_previous:
                raise
            for candidate_id in reversed(pointer.get("history", [])):
                try:
                    return self.load_bundle(str(candidate_id), device=device)
                except (ValueError, FileNotFoundError, json.JSONDecodeError):
                    continue
            raise ValueError(
                f"Active bundle {active_id!r} is invalid and no valid previous bundle exists"
            ) from primary_error

    def rollback_active_bundle(self, *, device: str = "cpu") -> LoadedBundle:
        """Atomically revert active pointer to the most recent valid previous bundle (QA-14)."""
        pointer = self._read_pointer()
        if not pointer:
            raise FileNotFoundError("No active bundle history available for rollback")

        history = list(pointer.get("history", []))
        while history:
            candidate_id = str(history.pop())
            try:
                loaded = self.load_bundle(candidate_id, device=device)
            except (ValueError, FileNotFoundError, json.JSONDecodeError):
                continue
            updated_pointer = {
                "active_bundle_id": candidate_id,
                "history": history,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            _atomic_write_json(self.active_pointer_path, updated_pointer)
            return loaded

        raise ValueError("No valid previous bundle available for rollback")
