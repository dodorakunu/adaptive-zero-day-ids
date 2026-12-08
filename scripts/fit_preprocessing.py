"""Fit CICIDS2017 numeric preprocessing parameters on normal training traffic."""

import argparse
from pathlib import Path

from src.preprocessing.fit import fit_training_artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", nargs="?", type=Path, default=Path("data/raw/cicids2017/GeneratedLabelledFlows.zip"),
        help="Original flow archive, CSV file, or CSV directory used to build the split",
    )
    parser.add_argument("--splits", type=Path, default=Path("data/manifests/cicids2017"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/preprocessing/cicids2017"))
    args = parser.parse_args()
    artifact = fit_training_artifact(args.dataset, args.splits, args.output)
    print(f"Fitted on {artifact['training_rows']['used']:,} normal training rows")
    print(f"Saved parameters for {len(artifact['numeric_feature_order'])} numeric features")
    print(args.output.resolve() / "numeric_parameters.json")


if __name__ == "__main__":
    main()
