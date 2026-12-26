"""Run the unified adaptive IDS pipeline (M01-M08, M10) with Tam Adaptif (Median) 3-tier thresholds."""

import argparse
import json
from pathlib import Path

from src.application.unified_pipeline import UnifiedIDSPipeline
from src.config_loader import MAIN_CONFIG_PATH, load_config
from src.ingestion.temporal_loader import load_temporal_splits
from src.registry.bundle_store import BundleStore
from src.repository.sqlite_repository import SQLiteRepository
from src.threshold.adaptive_threshold import TieredAdaptationPolicy

# SDD 9.1: operational CLI defaults to pre-adaptation verified splits.
ALLOWED_EVAL_SPLITS = (
    "previous_distribution_test",
    "reference_validation",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/cicids2017/GeneratedLabelledFlows.zip"),
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("data/manifests/cicids2017"),
    )
    parser.add_argument(
        "--split-name",
        choices=ALLOWED_EVAL_SPLITS,
        default="reference_validation",
    )
    parser.add_argument("--config", type=Path, default=MAIN_CONFIG_PATH)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--bundle-id", help="Explicit bundle ID (defaults to active bundle)")
    parser.add_argument("--db", type=Path, default=Path("artifacts/telemetry/ids.sqlite3"))
    parser.add_argument("--run-id", help="Optional explicit run identifier")
    parser.add_argument("--max-records", type=int, default=20_000, help="Limit records for quick interactive runs (0 = all)")
    parser.add_argument("--max-explanations", type=int, default=200)
    parser.add_argument("--cooldown", type=int, default=25_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--replay-mix-ratio", type=float, default=1.5)
    parser.add_argument(
        "--tiered-update-mode",
        choices=["median_scaled", "hybrid", "quantile"],
        default="median_scaled",
        help="Adaptive 3-tier threshold update mode (default: median_scaled)",
    )
    parser.add_argument(
        "--disable-adaptive-tiered",
        action="store_true",
        help="Keep 3-tier thresholds fixed instead of adapting them online",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    store = BundleStore(args.artifacts)
    loaded = (
        store.load_bundle(args.bundle_id, device=str(config["device"]))
        if args.bundle_id
        else store.load_active_bundle(device=str(config["device"]))
    )

    feature_profile = loaded.transformer.feature_profile
    splits_to_load = [args.split_name]
    if "normal_calibration" not in splits_to_load:
        splits_to_load.append("normal_calibration")

    print(f"Loading splits {splits_to_load} (profile={feature_profile})...")
    loaded_splits = load_temporal_splits(
        args.dataset,
        args.splits,
        splits_to_load,
        feature_profile=feature_profile,
        enrich_temporal=(feature_profile == "temporal_v1"),
    )
    split_data = loaded_splits[args.split_name]
    cal_records = loaded_splits["normal_calibration"]["records"]

    records = split_data["records"]
    conn_meta = split_data.get("connection_metadata")
    if args.max_records and args.max_records > 0:
        records = records[: args.max_records]
        if conn_meta is not None:
            conn_meta = {k: v[: args.max_records] for k, v in conn_meta.items()}

    mat, valid_recs, errors = loaded.transformer.transform_batch_matrix(records)
    if errors:
        print(f"Warning: {len(errors)} records rejected during M02 preprocessing")
    record_ids = [rec.record_id for rec in valid_recs]

    # Align connection metadata with valid records if any rows were rejected during M02
    meta_kwargs: dict = {}
    if conn_meta is not None and len(valid_recs) == len(records):
        meta_kwargs = {
            "timestamps_us": conn_meta["avail_us"],
            "source_ips": conn_meta["src_ip"],
            "dst_ips": conn_meta["dst_ip"],
            "dst_ports": conn_meta["dst_port"],
            "protocols": conn_meta["proto"],
        }
    elif conn_meta is not None:
        id_to_idx = {rec.record_id: idx for idx, rec in enumerate(records)}
        kept_idx = [id_to_idx[rec.record_id] for rec in valid_recs]
        meta_kwargs = {
            "timestamps_us": conn_meta["avail_us"][kept_idx],
            "source_ips": conn_meta["src_ip"][kept_idx],
            "dst_ips": conn_meta["dst_ip"][kept_idx],
            "dst_ports": conn_meta["dst_port"][kept_idx],
            "protocols": conn_meta["proto"][kept_idx],
        }

    cal_mat, _, _ = loaded.transformer.transform_batch_matrix(cal_records)

    tiered_policy = TieredAdaptationPolicy.from_config(
        config,
        update_mode=args.tiered_update_mode,
        freeze_on_confirmed_burst=True,
        enabled=(not args.disable_adaptive_tiered) and bool(config["threshold_adaptation"]),
    )

    with SQLiteRepository(args.db) as repo:
        unified = UnifiedIDSPipeline(
            bundle_store=store,
            repository=repo,
            config=config,
            run_id=args.run_id,
            bundle_id=loaded.bundle.bundle_id,
            adaptation_cooldown_records=args.cooldown,
            replay_mix_ratio=args.replay_mix_ratio,
            adaptive_tiered_thresholds=(
                False
                if args.disable_adaptive_tiered
                else (True if loaded.decider.tiered_thresholds is not None else None)
            ),
            tiered_policy=tiered_policy,
            data_manifest={
                "dataset": str(args.dataset),
                "split_name": args.split_name,
                "feature_profile": feature_profile,
                "record_count": len(record_ids),
                "tiered_update_mode": args.tiered_update_mode,
            },
        )
        unified.seed_replay_anchors(cal_mat)
        summary = unified.process_matrix(
            mat,
            start_seq=0,
            batch_size=args.batch_size,
            record_ids=record_ids,
            max_explanations=args.max_explanations,
            **meta_kwargs,
        )

    print(json.dumps(summary, indent=2))
    print(f"\nTelemetry saved to SQLite WAL database: {args.db}")
    print("Launch dashboard with: streamlit run src/ui/streamlit_app.py")


if __name__ == "__main__":
    main()
