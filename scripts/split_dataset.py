"""Partition CICIDS2017 chronologically and write the resulting manifests."""

import argparse
from pathlib import Path

from src.evaluation.dataset_splitter import DEFAULT_IDLE_SECONDS, create_temporal_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", type=Path, default=Path("data/raw/cicids2017/GeneratedLabelledFlows.zip"),
        help="CSV file, directory of CSVs, or ZIP archive",
    )
    parser.add_argument("--output", type=Path, default=Path("data/manifests/cicids2017"))
    parser.add_argument("--session-idle-seconds", type=int, default=DEFAULT_IDLE_SECONDS)
    args = parser.parse_args()

    manifest = create_temporal_split(args.input, args.output, args.session_idle_seconds)
    for split, stats in manifest["splits"].items():
        print(f"{split}: {stats['records']:,} records, {stats['sessions']:,} sessions")
    print(f"Excluded rows: {manifest['excluded_rows']:,}")
    print(f"Manifests written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
