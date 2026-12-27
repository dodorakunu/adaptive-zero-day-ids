"""Reproducible benchmark for Method 2 (FPR reduction study: Per-Protocol + SPOT/DSPOT + Latent Mahalanobis-MSE).

Strictly SDD 9.1 compliant: evaluates ONLY on unsealed splits (`previous_distribution_test`
Monday 105,734 BENIGN and `reference_validation` Tuesday 445,892 = 432,057 BENIGN + 13,835 attacks).
`adaptation_stream` and `final_test` remain strictly sealed.

Usage:
    python -m experiments.runners.evaluate_fpr_reduction_methods
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.mixture import GaussianMixture

from experiments.runners.evaluate_model_adaptation import _clone_store_dir, compute_stream_metrics
from experiments.runners.evaluate_tiered_m05 import (
    DEFAULT_BASE_BUNDLE_ID,
    DEFAULT_BASE_STORE,
    DEFAULT_DATASET,
    DEFAULT_MATRICES,
    DEFAULT_METADATA,
    DEFAULT_PREP_JSON,
    DEFAULT_SPLITS,
    _tier_breakdown,
    ensure_base_bundle,
    ensure_eval_metadata,
    ensure_unsealed_matrices,
)
from src.adaptation.validator import ValidationPolicy
from src.application.adaptive_model_pipeline import AdaptiveModelPipeline
from src.config_loader import MAIN_CONFIG_PATH, load_config
from src.registry.bundle_store import BundleStore
from src.threshold.adaptive_threshold import TieredAdaptationPolicy
from src.threshold.alarm_confirmation import CausalTieredAlarmConfirmer, TieredConfirmationConfig
from src.threshold.calibrator import TAM_ADAPTIF_TIERED_QUANTILES, calibrate_initial_threshold
from src.threshold.fpr_reduction import (
    PROTO_OTHER,
    PROTO_TCP,
    PROTO_UDP,
    LatentMahalanobisCompositeScorer,
    PerProtocolCausalTieredConfirmer,
    PerProtocolTieredConfig,
    extract_latent_and_recon,
    extract_protocol_groups_from_matrix,
    fit_pot_gpd_threshold,
    run_dspot_stream_thresholds,
)

DEFAULT_OUT_DIR = Path("experiments/reports/fpr_reduction_study")


def _compute_dagmm_gmm_energy(
    train_z: np.ndarray,
    train_mse: np.ndarray,
    train_cos: np.ndarray,
    cal_z: np.ndarray,
    cal_mse: np.ndarray,
    cal_cos: np.ndarray,
    eval_z: np.ndarray,
    eval_mse: np.ndarray,
    eval_cos: np.ndarray,
    *,
    n_components: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    def _feat(z: np.ndarray, mse: np.ndarray, cos: np.ndarray) -> np.ndarray:
        return np.column_stack([z, np.log1p(np.maximum(mse, 0.0)), cos])

    f_tr = _feat(train_z, train_mse, train_cos)
    f_mean = np.mean(f_tr, axis=0)
    f_std = np.maximum(np.std(f_tr, axis=0), 1e-6)
    f_tr_s = (f_tr - f_mean) / f_std

    rng = np.random.default_rng(seed)
    idx = rng.choice(f_tr_s.shape[0], size=min(60_000, f_tr_s.shape[0]), replace=False)
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        reg_covar=1e-4,
        max_iter=150,
        random_state=seed,
    )
    gmm.fit(f_tr_s[idx])

    nll_cal = -gmm.score_samples((_feat(cal_z, cal_mse, cal_cos) - f_mean) / f_std)
    nll_eval = -gmm.score_samples((_feat(eval_z, eval_mse, eval_cos) - f_mean) / f_std)
    shift = float(np.quantile(nll_cal, 0.001)) - 1.0
    return np.maximum(nll_cal - shift, 1e-6), np.maximum(nll_eval - shift, 1e-6)


def _eval_per_protocol(
    cal_scores: np.ndarray,
    cal_groups: np.ndarray,
    prev_scores: np.ndarray,
    prev_groups: np.ndarray,
    ref_scores: np.ndarray,
    ref_groups: np.ndarray,
    meta: dict[str, dict[str, np.ndarray]],
    prev_labels: list[str],
    ref_labels: list[str],
    *,
    q_high: float = 0.999,
    q_mid: float = 0.975,
    q_low_tcp: float = 0.800,
    q_low_udp: float = 0.880,
    floor_with_global: bool = True,
    use_spot_q_for_high: float | None = None,
    use_dspot_for_high: bool = False,
    dspot_q: float = 1e-4,
) -> dict[str, Any]:
    cfg = PerProtocolTieredConfig.from_calibration_scores(
        cal_scores,
        cal_groups,
        q_high=q_high,
        q_mid=q_mid,
        q_low_tcp=q_low_tcp,
        q_low_udp=q_low_udp,
        floor_with_global=floor_with_global,
        use_spot_q_for_high=use_spot_q_for_high,
    )
    out: dict[str, Any] = {"thresholds_by_protocol": cfg.to_dict()}

    for sp, short, sc, grps, lbls in (
        ("previous_distribution_test", "prev", prev_scores, prev_groups, prev_labels),
        ("reference_validation", "ref", ref_scores, ref_groups, ref_labels),
    ):
        dyn_h: np.ndarray | None = None
        if use_dspot_for_high:
            dyn_h = np.empty(sc.size, dtype=np.float64)
            for g in (PROTO_TCP, PROTO_UDP, PROTO_OTHER):
                mask = grps == g
                if not np.any(mask):
                    continue
                cal_sub = cal_scores[cal_groups == g]
                if cal_sub.size < 600:
                    dyn_h[mask] = cfg.for_group(g).tau_high
                else:
                    dyn_h[mask] = run_dspot_stream_thresholds(
                        cal_sub, sc[mask], q=dspot_q, init_level=0.98, drift_window=512
                    )

        conf = PerProtocolCausalTieredConfirmer(cfg)
        res = conf.evaluate_batch(
            sc,
            proto_groups=grps,
            timestamps_us=meta[short]["avail_us"],
            source_ips=meta[short]["src_ip"],
            dst_ips=meta[short]["dst_ip"],
            dst_ports=meta[short]["dst_port"],
            protocols=meta[short]["proto"],
            dynamic_tau_high=dyn_h,
        )
        m = compute_stream_metrics(lbls, sc, res["decisions"])
        m["tier_breakdown"] = _tier_breakdown(res["tiers"], np.asarray(lbls))
        out[sp] = m
    return out


def _eval_global(
    cal_scores: np.ndarray,
    prev_scores: np.ndarray,
    ref_scores: np.ndarray,
    meta: dict[str, dict[str, np.ndarray]],
    prev_labels: list[str],
    ref_labels: list[str],
    *,
    q_high: float = 0.999,
    q_mid: float = 0.975,
    q_low: float = 0.880,
    use_spot_q: float | None = None,
    use_dspot: bool = False,
    dspot_q: float = 1e-4,
) -> dict[str, Any]:
    zero_cal = np.zeros(cal_scores.size, dtype=np.int8)
    zero_prev = np.zeros(prev_scores.size, dtype=np.int8)
    zero_ref = np.zeros(ref_scores.size, dtype=np.int8)
    return _eval_per_protocol(
        cal_scores,
        zero_cal,
        prev_scores,
        zero_prev,
        ref_scores,
        zero_ref,
        meta,
        prev_labels,
        ref_labels,
        q_high=q_high,
        q_mid=q_mid,
        q_low_tcp=q_low,
        q_low_udp=q_low,
        floor_with_global=False,
        use_spot_q_for_high=use_spot_q,
        use_dspot_for_high=use_dspot,
        dspot_q=dspot_q,
    )


def _run_live_primary_baseline(
    base_store: Path,
    base_bundle_id: str,
    cal_mat: np.ndarray,
    prev_mat: np.ndarray,
    ref_mat: np.ndarray,
    prev_labels: list[str],
    ref_labels: list[str],
    meta: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    cfg = load_config(MAIN_CONFIG_PATH)
    val_policy = ValidationPolicy.from_config(cfg)
    tiered_policy = TieredAdaptationPolicy.from_config(cfg, update_mode="median_scaled")
    out: dict[str, Any] = {}

    for sp, short, mat, lbls in (
        ("previous_distribution_test", "prev", prev_mat, prev_labels),
        ("reference_validation", "ref", ref_mat, ref_labels),
    ):
        with TemporaryDirectory(prefix=f"primary_live_{short}_") as td:
            iso = _clone_store_dir(base_store, Path(td) / "artifacts")
            loaded = iso.load_bundle(base_bundle_id, device=str(cfg["device"]))
            cal_scores = loaded.scorer.score_batch(cal_mat, batch_size=1024)
            thr_meta = calibrate_initial_threshold(
                cal_scores,
                model_id=loaded.bundle.model_id,
                quantile=0.999,
                confidence_quantile=0.80,
                valid_from_seq=0,
                tiered_quantiles=TAM_ADAPTIF_TIERED_QUANTILES,
            )
            thr_id, _, _ = iso.save_threshold(thr_meta)
            bid = f"{base_bundle_id}-tam-adaptif"
            iso.create_bundle(
                model_id=loaded.bundle.model_id,
                preprocessing_id=loaded.bundle.preprocessing_id,
                threshold_id=thr_id,
                valid_from_seq=0,
                bundle_id=bid,
            )
            loaded = iso.activate_bundle(bid, device=str(cfg["device"]))
            conf = CausalTieredAlarmConfirmer(
                TieredConfirmationConfig.from_threshold_metadata(loaded.decider.to_dict())
            )
            pipe = AdaptiveModelPipeline(
                loaded_bundle=loaded,
                bundle_store=iso,
                config=cfg,
                policy=val_policy,
                confidence_quantile=0.80,
                replay_mix_ratio=1.5,
                alarm_confirmer=conf,
                freeze_adaptation_on_confirmed_burst=True,
                adaptive_tiered_thresholds=True,
                tiered_policy=tiered_policy,
            )
            pipe.seed_replay_anchors(cal_mat)
            stream = pipe.process_matrix(
                mat,
                batch_size=128,
                timestamps_us=meta[short]["avail_us"],
                source_ips=meta[short]["src_ip"],
                dst_ips=meta[short]["dst_ip"],
                dst_ports=meta[short]["dst_port"],
                protocols=meta[short]["proto"],
            )
            m = compute_stream_metrics(lbls, stream["scores"], stream["decisions"])
            m["tier_breakdown"] = _tier_breakdown(stream["alarm_tiers"], np.asarray(lbls))
            out[sp] = m
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--base-store", type=Path, default=DEFAULT_BASE_STORE)
    parser.add_argument("--base-bundle-id", default=DEFAULT_BASE_BUNDLE_ID)
    parser.add_argument("--matrices", type=Path, default=DEFAULT_MATRICES)
    parser.add_argument("--prep-json", type=Path, default=DEFAULT_PREP_JSON)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    t0 = perf_counter()
    cfg = load_config(MAIN_CONFIG_PATH)
    prep_artifact, train_mat, val_mat, cal_mat, prev_mat, ref_mat, ref_labels_arr = ensure_unsealed_matrices(
        matrices_path=args.matrices,
        prep_json_path=args.prep_json,
        dataset=args.dataset,
        splits_dir=args.splits,
        base_store=args.base_store,
        base_bundle_id=args.base_bundle_id,
    )
    ref_labels = ref_labels_arr.tolist()
    prev_labels = ["BENIGN"] * int(prev_mat.shape[0])
    meta = ensure_eval_metadata(
        metadata_path=args.metadata,
        dataset=args.dataset,
        splits_dir=args.splits,
        expected_ref_labels=ref_labels_arr,
        expected_prev_len=len(prev_labels),
    )
    base_store = ensure_base_bundle(
        base_store=args.base_store,
        base_bundle_id=args.base_bundle_id,
        prep_artifact=prep_artifact,
        train_mat=train_mat,
        val_mat=val_mat,
        cal_mat=cal_mat,
        config=cfg,
    )

    loaded = BundleStore(base_store).load_bundle(args.base_bundle_id, device=str(cfg["device"]))
    train_z, train_mse, train_cos = extract_latent_and_recon(loaded.model, train_mat)
    cal_z, cal_mse, cal_cos = extract_latent_and_recon(loaded.model, cal_mat)
    prev_z, prev_mse, prev_cos = extract_latent_and_recon(loaded.model, prev_mat)
    ref_z, ref_mse, ref_cos = extract_latent_and_recon(loaded.model, ref_mat)

    cal_grp = extract_protocol_groups_from_matrix(cal_mat)
    prev_grp = extract_protocol_groups_from_matrix(prev_mat)
    ref_grp = extract_protocol_groups_from_matrix(ref_mat)

    mahal_scorer = LatentMahalanobisCompositeScorer.fit_from_embeddings(
        train_z, cal_z, cal_mse, latent_weight=0.25, reg_eps=1e-4
    )
    cal_mah = mahal_scorer.score_from_latent_and_mse(cal_z, cal_mse)
    prev_mah = mahal_scorer.score_from_latent_and_mse(prev_z, prev_mse)
    ref_mah = mahal_scorer.score_from_latent_and_mse(ref_z, ref_mse)

    cal_gmm, prev_gmm = _compute_dagmm_gmm_energy(
        train_z, train_mse, train_cos, cal_z, cal_mse, cal_cos, prev_z, prev_mse, prev_cos
    )
    _, ref_gmm = _compute_dagmm_gmm_energy(
        train_z, train_mse, train_cos, cal_z, cal_mse, cal_cos, ref_z, ref_mse, ref_cos
    )

    results: dict[str, Any] = {
        "baseline_tam_adaptif": _run_live_primary_baseline(
            base_store, args.base_bundle_id, cal_mat, prev_mat, ref_mat, prev_labels, ref_labels, meta
        ),
        "baseline_static_mse": _eval_global(cal_mse, prev_mse, ref_mse, meta, prev_labels, ref_labels),
        "t1a_per_proto_naive": _eval_per_protocol(
            cal_mse, cal_grp, prev_mse, prev_grp, ref_mse, ref_grp, meta, prev_labels, ref_labels,
            q_low_tcp=0.880, q_low_udp=0.880, floor_with_global=False,
        ),
        "t1b_per_proto_floored": _eval_per_protocol(
            cal_mse, cal_grp, prev_mse, prev_grp, ref_mse, ref_grp, meta, prev_labels, ref_labels,
            q_low_tcp=0.800, q_low_udp=0.880, floor_with_global=True,
        ),
        "t2a_spot_1e4": _eval_global(
            cal_mse, prev_mse, ref_mse, meta, prev_labels, ref_labels, use_spot_q=1e-4
        ),
        "t2b_dspot_1e4": _eval_global(
            cal_mse, prev_mse, ref_mse, meta, prev_labels, ref_labels, use_dspot=True, dspot_q=1e-4
        ),
        "t3a_mahal_mse_25": _eval_global(cal_mah, prev_mah, ref_mah, meta, prev_labels, ref_labels),
        "t3b_dagmm_gmm8": _eval_global(cal_gmm, prev_gmm, ref_gmm, meta, prev_labels, ref_labels),
        "t4a_combo_proto_spot": _eval_per_protocol(
            cal_mse, cal_grp, prev_mse, prev_grp, ref_mse, ref_grp, meta, prev_labels, ref_labels,
            q_low_tcp=0.800, q_low_udp=0.880, floor_with_global=True, use_spot_q_for_high=1e-4,
        ),
        "t4b_combo_proto_dspot": _eval_per_protocol(
            cal_mse, cal_grp, prev_mse, prev_grp, ref_mse, ref_grp, meta, prev_labels, ref_labels,
            q_low_tcp=0.800, q_low_udp=0.880, floor_with_global=True, use_dspot_for_high=True, dspot_q=1e-4,
        ),
        "t4c_combo_all3": _eval_per_protocol(
            cal_mah, cal_grp, prev_mah, prev_grp, ref_mah, ref_grp, meta, prev_labels, ref_labels,
            q_low_tcp=0.800, q_low_udp=0.880, floor_with_global=True, use_spot_q_for_high=1e-4,
        ),
    }
    results["t2a_spot_1e4"]["evt_params"] = fit_pot_gpd_threshold(cal_mse, q=1e-4, init_level=0.98).to_dict()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "metrics.json"
    out_json.write_text(
        json.dumps(
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "sdd_9_1_policy": "Evaluated strictly on unsealed Monday & Tuesday splits; adaptation_stream and final_test remain sealed.",
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Completed FPR reduction study in {perf_counter() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
