"""Run the unified adaptive IDS pipeline (M01-M08, M10) and persist telemetry to SQLite WAL."""

import argparse
import json
from pathlib import Path

from src.application.unified_pipeline import UnifiedIDSPipeline
from src.config_loader import DEFAULT_CONFIG_PATH, load_config
from src.ingestion.temporal_loader import load_temporal_splits
from src.registry.bundle_store import BundleStore
from src.repository.sqlite_repository import SQLiteRepository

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
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--bundle-id", help="Explicit bundle ID (defaults to active bundle)")
    parser.add_argument("--db", type=Path, default=Path("artifacts/telemetry/ids.sqlite3"))
    parser.add_argument("--run-id", help="Optional explicit run identifier")
    parser.add_argument("--max-records", type=int, default=20_000, help="Limit records for quick interactive runs (0 = all)")
    parser.add_argument("--max-explanations", type=int, default=200)
    parser.add_argument("--cooldown", type=int, default=25_000)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    config = load_config(args.config)
    store = BundleStore(args.artifacts)
    loaded = (
        store.load_bundle(args.bundle_id, device=str(config["device"]))
        if args.bundle_id
        else store.load_active_bundle(device=str(config["device"]))
    )

    feature_profile = loaded.transformer.feature_profile
    print(f"Loading split '{args.split_name}' (profile={feature_profile})...")
    split_data = load_temporal_splits(
        args.dataset,
        args.splits,
        [args.split_name],
        feature_profile=feature_profile,
        enrich_temporal=(feature_profile == "temporal_v1"),
    )[args.split_name]

    records = split_data["records"]
    if args.max_records and args.max_records > 0:
        records = records[: args.max_records]

    mat, valid_recs, errors = loaded.transformer.transform_batch_matrix(records)
    if errors:
        print(f"Warning: {len(errors)} records rejected during M02 preprocessing")
    record_ids = [rec.record_id for rec in valid_recs]

    with SQLiteRepository(args.db) as repo:
        unified = UnifiedIDSPipeline(
            bundle_store=store,
            repository=repo,
            config=config,
            run_id=args.run_id,
            bundle_id=loaded.bundle.bundle_id,
            adaptation_cooldown_records=args.cooldown,
            data_manifest={
                "dataset": str(args.dataset),
                "split_name": args.split_name,
                "feature_profile": feature_profile,
                "record_count": len(record_ids),
            },
        )
        summary = unified.process_matrix(
            mat,
            start_seq=0,
            batch_size=args.batch_size,
            record_ids=record_ids,
            max_explanations=args.max_explanations,
        )

    print(json.dumps(summary, indent=2))
    print(f"\nTelemetry saved to SQLite WAL database: {args.db}")
    print("Launch dashboard with: streamlit run src/ui/streamlit_app.py")


if __name__ == "__main__":
    main()
