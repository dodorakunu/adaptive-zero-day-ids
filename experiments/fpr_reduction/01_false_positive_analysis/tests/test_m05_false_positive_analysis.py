import pandas as pd
from importlib import import_module

_runner = import_module("experiments.fpr_reduction.01_false_positive_analysis.analyze_m05_false_positives")
_group_table = _runner._group_table


def test_group_table_uses_benign_denominator_for_fpr():
    frame = pd.DataFrame({
        "protocol": [6, 6, 6, 17, 17],
        "outcome": ["FP", "TN", "TP", "TN", "FP"],
    })
    result = _group_table(frame, "protocol").set_index("protocol")
    assert result.loc[6, "fp"] == 1
    assert result.loc[6, "tn"] == 1
    assert result.loc[6, "fpr"] == 0.5
    assert result.loc[17, "fp"] == 1
    assert result.loc[17, "tn"] == 1
    assert result.loc[17, "fpr"] == 0.5


def test_group_table_keeps_sparse_group_sample_size():
    frame = pd.DataFrame({"tier": ["red", "normal"], "outcome": ["FP", "TN"]})
    result = _group_table(frame, "tier").set_index("tier")
    assert result.loc["red", "records"] == 1
    assert result.loc["red", "fpr"] == 1.0
    assert result.loc["normal", "fpr"] == 0.0
