"""Run exploratory data analysis for the CICIDS2017 flow CSVs."""

import argparse
from pathlib import Path

from src.evaluation.eda import inspect_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", type=Path, default=Path("data/raw/cicids2017/GeneratedLabelledFlows.zip"),
        help="CSV file, directory of CSVs, or ZIP archive",
    )
    parser.add_argument("--output", type=Path, default=Path("results/eda"))
    parser.add_argument("--timestamp-format", help="Explicit strptime format for other flow exports")
    args = parser.parse_args()

    summary = inspect_dataset(args.input, args.output, args.timestamp_format)
    print(f"{summary['csv_files']} CSVs, {summary['records']:,} records, {summary['empty_rows']:,} empty rows")
    print(f"Reports written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
