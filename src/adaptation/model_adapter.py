"""Copy-on-write online Autoencoder fine-tuning, validation, activation, and rollback (M05)."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from typing import Any, Literal
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.adaptation.replay_buffer import ReplayBuffer
from src.adaptation.validator import CandidateValidator, ValidationPolicy
from src.config_loader import validate_config
from src.contracts import DriftEvent, UpdateEvent
from src.detection.autoencoder import SymmetricAutoencoder
from src.detection.scorer import AnomalyScorer
from src.detection.trainer import set_deterministic_seed
from src.registry.bundle_store import BundleStore, LoadedBundle
from src.threshold.adaptive_threshold import (
    AdaptiveTieredThresholdManager,
    TieredAdaptationPolicy,
)
from src.threshold.calibrator import (
    calibrate_initial_threshold,
    create_fixed_carryover_threshold,
)

ThresholdUpdateMode = Literal["recalibrated", "fixed_carryover"]


@dataclass(frozen=True, slots=True)
class AdaptationResult:
    """Result of one M05 adaptation or rollback attempt."""

    event: UpdateEvent
    loaded_bundle: LoadedBundle | None
    activated: bool


class ModelAdapter:
    """Fine-tune candidate Autoencoders safely with replay mixing and atomic bundle swap."""

    def __init__(
        self,
        *,
        bundle_store: BundleStore,
        config: Mapping[str, Any],
        policy: ValidationPolicy | None = None,
        threshold_mode: ThresholdUpdateMode = "recalibrated",
        replay_mix_ratio: float = 1.0,
        val_fraction: float = 0.2,
        max_grad_norm: float = 1.0,
        max_threshold_step_ratio: float = 0.10,
        confidence_quantile: float = 0.95,
        tiered_policy: TieredAdaptationPolicy | None = None,
    ) -> None:
        validate_config(dict(config))
        if threshold_mode not in ("recalibrated", "fixed_carryover"):
            raise ValueError(f"Unsupported threshold_mode: {threshold_mode!r}")
        if (
            not isinstance(replay_mix_ratio, (int, float))
            or isinstance(replay_mix_ratio, bool)
            or not (0.0 <= replay_mix_ratio <= 2.0)
        ):
            raise ValueError("replay_mix_ratio must be between 0 and 2")
        if (
            not isinstance(val_fraction, (int, float))
            or isinstance(val_fraction, bool)
            or not (0.05 <= val_fraction <= 0.5)
        ):
            raise ValueError("val_fraction must be between 0.05 and 0.5")
        if (
            not isinstance(max_grad_norm, (int, float))
            or isinstance(max_grad_norm, bool)
            or not isfinite(max_grad_norm)
            or max_grad_norm <= 0
        ):
            raise ValueError("max_grad_norm must be a finite positive number")
        if (
            not isinstance(max_threshold_step_ratio, (int, float))
            or isinstance(max_threshold_step_ratio, bool)
            or not (0.0 < max_threshold_step_ratio <= 1.0)
        ):
            raise ValueError("max_threshold_step_ratio must be between 0 and 1")
        if (
            not isinstance(confidence_quantile, (int, float))
            or isinstance(confidence_quantile, bool)
            or not (0.0 < confidence_quantile < 1.0)
        ):
            raise ValueError("confidence_quantile must be between 0 and 1")

        self.bundle_store = bundle_store
        self.config = dict(config)
        self.validator = CandidateValidator(
            policy if policy is not None else ValidationPolicy.from_config(self.config)
        )
        self.threshold_mode: ThresholdUpdateMode = threshold_mode
        self.replay_mix_ratio = float(replay_mix_ratio)
        self.val_fraction = float(val_fraction)
        self.max_grad_norm = float(max_grad_norm)
        self.max_threshold_step_ratio = float(max_threshold_step_ratio)
        self.confidence_quantile = float(confidence_quantile)
        self.tiered_policy = (
            tiered_policy
            if tiered_policy is not None
            else TieredAdaptationPolicy.from_config(self.config)
        )
        self.tiered_manager = AdaptiveTieredThresholdManager(self.tiered_policy)

    def _fine_tune_copy(
        self,
        base_model: SymmetricAutoencoder,
        train_matrix: NDArray[np.float32],
        val_matrix: NDArray[np.float32],
        *,
        seed: int,
    ) -> tuple[SymmetricAutoencoder, dict[str, Any]]:
        """Fine-tune a deep copy of base_model with Adam, MSE, and gradient clipping."""
        device_name = str(self.config["device"])
        if device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested in config, but CUDA is not available")
        device = torch.device(device_name)

        set_deterministic_seed(seed)
        candidate = deepcopy(base_model).to(device)
        adapt_lr = float(self.config["adapt_lr"])
        adapt_max_epochs = int(self.config["adapt_max_epochs"])
        batch_size = min(int(self.config["train_batch_size"]), int(train_matrix.shape[0]))

        generator = torch.Generator()
        generator.manual_seed(seed)
        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(np.ascontiguousarray(train_matrix, dtype=np.float32))),
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
        )
        val_tensor = torch.from_numpy(np.ascontiguousarray(val_matrix, dtype=np.float32)).to(device)

        optimizer = torch.optim.Adam(candidate.parameters(), lr=adapt_lr)
        criterion = nn.MSELoss(reduction="mean")

        candidate.eval()
        with torch.no_grad():
            best_val_loss = float(criterion(candidate(val_tensor), val_tensor).item())
        best_state = deepcopy(candidate.state_dict())
        best_epoch = 0
        final_train_loss = float("inf")
        epochs_ran = 0
        non_finite_encountered = False

        for epoch in range(1, adapt_max_epochs + 1):
            candidate.train()
            running_loss = 0.0
            seen = 0
            for (batch,) in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                reconstructed = candidate(batch)
                loss = criterion(reconstructed, batch)
                if not torch.isfinite(loss):
                    non_finite_encountered = True
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(candidate.parameters(), self.max_grad_norm)
                optimizer.step()
                count = int(batch.shape[0])
                running_loss += float(loss.item()) * count
                seen += count

            if non_finite_encountered or seen == 0:
                break

            epochs_ran = epoch
            final_train_loss = running_loss / seen

            candidate.eval()
            with torch.no_grad():
                val_loss = float(criterion(candidate(val_tensor), val_tensor).item())

            if not isfinite(val_loss):
                non_finite_encountered = True
                break

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = deepcopy(candidate.state_dict())

        candidate.load_state_dict(best_state)
        candidate.eval()

        summary = {
            "best_epoch": best_epoch,
            "epochs_ran": epochs_ran,
            "best_val_loss": best_val_loss,
            "final_train_loss": final_train_loss if isfinite(final_train_loss) else None,
            "train_rows_used": int(train_matrix.shape[0]),
            "val_rows_used": int(val_matrix.shape[0]),
            "non_finite_encountered": non_finite_encountered,
            "adapt_lr": adapt_lr,
            "adapt_max_epochs": adapt_max_epochs,
            "seed": seed,
        }
        return candidate, summary

    def adapt(
        self,
        *,
        active_loaded: LoadedBundle,
        post_drift_vectors: NDArray[np.floating],
        window_stats: Mapping[str, Any],
        replay_buffer: ReplayBuffer,
        valid_from_seq: int,
        drift_event: DriftEvent | None = None,
        current_tiered_thresholds: Mapping[str, Any] | None = None,
        post_drift_raw_scores: NDArray[np.floating] | None = None,
    ) -> AdaptationResult:
        """Run one safe copy-on-write model adaptation cycle and emit an UpdateEvent."""
        if type(valid_from_seq) is not int or valid_from_seq < 0:
            raise ValueError("valid_from_seq must be a non-negative integer")

        update_id = f"upd-{uuid4().hex[:12]}"
        drift_id = drift_event.drift_id if drift_event is not None else None
        old_bundle_id = active_loaded.bundle.bundle_id
        candidate_model_id = f"model-{uuid4().hex[:12]}"
        candidate_bundle_id = f"bundle-{uuid4().hex[:12]}"

        if not bool(self.config["model_adaptation"]):
            event = UpdateEvent(
                update_id=update_id,
                drift_id=drift_id,
                old_bundle_id=old_bundle_id,
                candidate_id=candidate_bundle_id,
                status="skipped",
                validation_summary={"reason": "model_adaptation_disabled"},
                updated_at=datetime.now(timezone.utc),
            )
            return AdaptationResult(event=event, loaded_bundle=None, activated=False)

        vectors = np.asarray(post_drift_vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != active_loaded.model.input_dim:
            raise ValueError(
                f"Expected post_drift_vectors with width {active_loaded.model.input_dim}, got {vectors.shape}"
            )
        if vectors.shape[0] > 0 and not np.isfinite(vectors).all():
            raise ValueError("post_drift_vectors contains non-finite values")

        # 1. Poisoning & sufficiency gate
        window_decision = self.validator.validate_window(
            window_stats,
            accepted_vectors_count=int(vectors.shape[0]),
        )
        if not window_decision.accepted:
            event = UpdateEvent(
                update_id=update_id,
                drift_id=drift_id,
                old_bundle_id=old_bundle_id,
                candidate_id=candidate_bundle_id,
                status="rejected",
                validation_summary={
                    "reason": window_decision.reason,
                    **window_decision.summary,
                },
                updated_at=datetime.now(timezone.utc),
            )
            return AdaptationResult(event=event, loaded_bundle=None, activated=False)

        # 2. Chronological split of post-drift high-confidence normal vectors
        val_count = max(1, int(round(vectors.shape[0] * self.val_fraction)))
        if val_count >= vectors.shape[0]:
            val_count = max(1, vectors.shape[0] // 5)
        train_pd = vectors[:-val_count]
        val_pd = vectors[-val_count:]

        # 3. Mix replay samples into fine-tuning train set while holding out anchor validation
        seed = int(self.config["seed"]) + valid_from_seq
        rng = np.random.default_rng(seed)

        anchor_all = replay_buffer.anchor_snapshot()
        if anchor_all.shape[0] >= 4:
            anchor_val_count = max(1, int(round(anchor_all.shape[0] * 0.5)))
            anchor_train_pool = anchor_all[:-anchor_val_count]
            anchor_val = anchor_all[-anchor_val_count:]
        elif anchor_all.shape[0] > 0:
            anchor_train_pool = np.empty((0, active_loaded.model.input_dim), dtype=np.float32)
            anchor_val = anchor_all
        else:
            anchor_train_pool = np.empty((0, active_loaded.model.input_dim), dtype=np.float32)
            anchor_val = replay_buffer.dynamic_snapshot()

        dyn_pool = replay_buffer.dynamic_snapshot()
        if anchor_train_pool.shape[0] > 0 and dyn_pool.shape[0] > 0:
            replay_train_pool = np.vstack([anchor_train_pool, dyn_pool])
        elif anchor_train_pool.shape[0] > 0:
            replay_train_pool = anchor_train_pool
        else:
            replay_train_pool = dyn_pool

        replay_drawn = np.empty((0, active_loaded.model.input_dim), dtype=np.float32)
        if self.replay_mix_ratio > 0.0 and replay_train_pool.shape[0] > 0:
            desired_replay = int(round(train_pd.shape[0] * self.replay_mix_ratio))
            take = min(desired_replay, int(replay_train_pool.shape[0]))
            if take > 0:
                idx = rng.choice(replay_train_pool.shape[0], size=take, replace=False)
                replay_drawn = replay_train_pool[idx]

        mixed_train = (
            np.vstack([train_pd, replay_drawn]).astype(np.float32, copy=False)
            if replay_drawn.shape[0] > 0
            else train_pd
        )

        # 4. Copy-on-write fine-tuning
        candidate_model, train_summary = self._fine_tune_copy(
            active_loaded.model,
            mixed_train,
            val_pd,
            seed=seed,
        )

        if train_summary["non_finite_encountered"]:
            event = UpdateEvent(
                update_id=update_id,
                drift_id=drift_id,
                old_bundle_id=old_bundle_id,
                candidate_id=candidate_bundle_id,
                status="rejected",
                validation_summary={
                    "reason": "non_finite_training_loss",
                    "training_summary": train_summary,
                },
                updated_at=datetime.now(timezone.utc),
            )
            return AdaptationResult(event=event, loaded_bundle=None, activated=False)

        # 5. Score post-drift & anchor validation sets with active vs candidate
        device_name = str(self.config["device"])
        candidate_scorer = AnomalyScorer(candidate_model, device=device_name)

        active_pd_scores = active_loaded.scorer.score_batch(val_pd)
        candidate_pd_scores = candidate_scorer.score_batch(val_pd)

        active_anchor_scores = (
            active_loaded.scorer.score_batch(anchor_val) if anchor_val.shape[0] > 0 else None
        )
        candidate_anchor_scores = (
            candidate_scorer.score_batch(anchor_val) if anchor_val.shape[0] > 0 else None
        )

        # 6. Build candidate threshold metadata bound to candidate_model_id
        active_tiered = (
            current_tiered_thresholds
            if current_tiered_thresholds is not None
            else active_loaded.decider.tiered_thresholds
        )
        tiered_recalibration_summary: dict[str, Any] | None = None
        if self.threshold_mode == "fixed_carryover":
            candidate_threshold_meta = create_fixed_carryover_threshold(
                active_loaded.decider.to_dict(),
                model_id=candidate_model_id,
                valid_from_seq=valid_from_seq,
            )
        else:
            cal_scores = (
                np.concatenate([candidate_pd_scores, candidate_anchor_scores])
                if candidate_anchor_scores is not None and candidate_anchor_scores.size > 0
                else candidate_pd_scores
            )
            raw_meta = calibrate_initial_threshold(
                cal_scores,
                model_id=candidate_model_id,
                quantile=float(self.config["threshold_quantile"]),
                confidence_quantile=self.confidence_quantile,
                valid_from_seq=valid_from_seq,
            )
            # SDD 4.5 / M06 hardening: EMA smoothing + step-size cap + original [0.5*tau0, 2*tau0] clamp
            prev_meta = active_loaded.decider.to_dict()
            old_threshold = active_loaded.decider.threshold
            orig_initial = float(prev_meta["initial_threshold"])
            orig_range = prev_meta.get("allowed_range", [0.5 * orig_initial, 2.0 * orig_initial])
            lower_bound = max(float(orig_range[0]), float(raw_meta["epsilon"]))
            upper_bound = float(orig_range[1])

            alpha = float(self.config["threshold_smoothing_alpha"])
            raw_candidate_thr = float(raw_meta["threshold"])
            smoothed_thr = (1.0 - alpha) * old_threshold + alpha * raw_candidate_thr
            step_low = old_threshold * (1.0 - self.max_threshold_step_ratio)
            step_high = old_threshold * (1.0 + self.max_threshold_step_ratio)
            stepped_thr = float(np.clip(smoothed_thr, step_low, step_high))
            bounded_thr = float(np.clip(stepped_thr, lower_bound, upper_bound))

            core = {
                k: v
                for k, v in raw_meta.items()
                if k not in ("threshold_id", "created_at")
            }
            core["method"] = "recalibrated_ema_bounded"
            core["threshold"] = bounded_thr
            core["initial_threshold"] = orig_initial
            core["allowed_range"] = [lower_bound, upper_bound]
            core["adwin_scale_upper_bound"] = max(
                bounded_thr,
                float(prev_meta.get("adwin_scale_upper_bound", orig_initial)),
            )
            core["previous_threshold_id"] = active_loaded.decider.threshold_id
            core["recalibration_summary"] = {
                "raw_candidate_threshold": raw_candidate_thr,
                "previous_threshold": old_threshold,
                "smoothed_threshold": smoothed_thr,
                "bounded_threshold": bounded_thr,
                "smoothing_alpha": alpha,
                "max_step_ratio": self.max_threshold_step_ratio,
            }
            if active_tiered is not None:
                if self.tiered_policy.enabled:
                    updated_tiered_state, tiered_recalibration_summary = (
                        self.tiered_manager.recalibrate_for_adapted_model(
                            previous_metadata=prev_meta,
                            current_tiered=active_tiered,
                            candidate_post_drift_scores=candidate_pd_scores,
                            candidate_anchor_scores=candidate_anchor_scores,
                            active_anchor_scores=active_anchor_scores,
                            active_post_drift_scores=active_pd_scores,
                            post_drift_raw_scores=post_drift_raw_scores,
                        )
                    )
                    core["tiered_thresholds"] = updated_tiered_state
                    core["tiered_recalibration_summary"] = tiered_recalibration_summary
                else:
                    core["tiered_thresholds"] = json.loads(
                        json.dumps(dict(active_tiered), allow_nan=False)
                    )
            thr_digest = sha256(
                json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest()[:12]
            candidate_threshold_meta = {
                "threshold_id": f"thr-{thr_digest}",
                "created_at": datetime.now(timezone.utc).isoformat(),
                **core,
            }

        candidate_threshold_value = float(candidate_threshold_meta["threshold"])

        # 7. Acceptance policy validation (SDD Table 8)
        candidate_decision = self.validator.validate_candidate(
            candidate_model=candidate_model,
            active_post_drift_scores=active_pd_scores,
            candidate_post_drift_scores=candidate_pd_scores,
            candidate_threshold=candidate_threshold_value,
            active_anchor_scores=active_anchor_scores,
            candidate_anchor_scores=candidate_anchor_scores,
        )

        combined_summary: dict[str, Any] = {
            "reason": candidate_decision.reason,
            "threshold_mode": self.threshold_mode,
            "replay_samples_mixed": int(replay_drawn.shape[0]),
            "post_drift_train_samples": int(train_pd.shape[0]),
            "window_check": window_decision.summary,
            "training_summary": train_summary,
            "candidate_check": candidate_decision.summary,
        }
        if tiered_recalibration_summary is not None:
            combined_summary["tiered_recalibration"] = tiered_recalibration_summary

        if not candidate_decision.accepted:
            event = UpdateEvent(
                update_id=update_id,
                drift_id=drift_id,
                old_bundle_id=old_bundle_id,
                candidate_id=candidate_bundle_id,
                status="rejected",
                validation_summary=combined_summary,
                updated_at=datetime.now(timezone.utc),
            )
            return AdaptationResult(event=event, loaded_bundle=None, activated=False)

        # 8. Persist immutably and atomically activate via M10 BundleStore
        hyperparameters = {
            "optimizer": "Adam",
            "loss": "MSE",
            "adapt_lr": float(self.config["adapt_lr"]),
            "train_batch_size": int(self.config["train_batch_size"]),
            "adapt_max_epochs": int(self.config["adapt_max_epochs"]),
            "max_grad_norm": self.max_grad_norm,
            "replay_mix_ratio": self.replay_mix_ratio,
            "seed": seed,
            "device": device_name,
            "parent_model_id": active_loaded.bundle.model_id,
        }
        saved_model_id, _, _, _ = self.bundle_store.save_model(
            candidate_model,
            preprocessing_id=active_loaded.bundle.preprocessing_id,
            hyperparameters=hyperparameters,
            training_summary=train_summary,
            training_split="online_adaptation",
            model_id=candidate_model_id,
        )
        saved_threshold_id, _, _ = self.bundle_store.save_threshold(candidate_threshold_meta)
        self.bundle_store.create_bundle(
            model_id=saved_model_id,
            preprocessing_id=active_loaded.bundle.preprocessing_id,
            threshold_id=saved_threshold_id,
            valid_from_seq=valid_from_seq,
            bundle_id=candidate_bundle_id,
        )
        activated_loaded = self.bundle_store.activate_bundle(
            candidate_bundle_id,
            device=device_name,
        )

        event = UpdateEvent(
            update_id=update_id,
            drift_id=drift_id,
            old_bundle_id=old_bundle_id,
            candidate_id=candidate_bundle_id,
            status="activated",
            validation_summary=combined_summary,
            updated_at=datetime.now(timezone.utc),
        )
        return AdaptationResult(event=event, loaded_bundle=activated_loaded, activated=True)

    def rollback(
        self,
        *,
        current_bundle_id: str,
        reason: str = "manual_rollback",
        drift_id: str | None = None,
    ) -> AdaptationResult:
        """Roll back to the most recent verified previous bundle via M10 BundleStore."""
        reverted = self.bundle_store.rollback_active_bundle(
            device=str(self.config["device"])
        )
        event = UpdateEvent(
            update_id=f"upd-{uuid4().hex[:12]}",
            drift_id=drift_id,
            old_bundle_id=current_bundle_id,
            candidate_id=reverted.bundle.bundle_id,
            status="rolled_back",
            validation_summary={"reason": reason},
            updated_at=datetime.now(timezone.utc),
        )
        return AdaptationResult(event=event, loaded_bundle=reverted, activated=True)
