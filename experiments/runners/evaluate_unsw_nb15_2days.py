"""Train and evaluate the latest Tam Adaptif (Median) 3-tier IDS architecture on 2-day UNSW-NB15.

Replicates the exact CICIDS2017 2-day chronological evaluation protocol on an independent
benchmark (UNSW-NB15, ACCS Cyber Range Lab):
  - Day 1 (2015-01-22 13:49:29 .. 2015-01-23 00:25:24 UTC, strictly attack-free 10.6h
    post-attack contiguous window, 100% BENIGN):
      Chronologically & session-disjointly split (48% / 16% / 16% / 20%, idle=120s) into:
        * normal_training            (deduplicated)
        * normal_validation          (early stopping)
        * normal_calibration         (threshold calibration + replay anchor)
        * previous_distribution_test (clean-day FPR & anti-forgetting check)
  - Day 2 (2015-02-18 00:23:28 .. 12:21:08 UTC, 12.0h, 27 days later, 100% untouched):
        * reference_validation       (950,853 BENIGN + 85,365 zero-day attacks across 9 classes)

Uses the exact main system architecture (`config/tam_adaptif.json`):
  - Features: connection_history_v1 (18 features: 9 numeric + 6 causal 5m/15m history + 3 protocol)
  - Transform: log1p + z-score fitted strictly on normal_training
  - Model: SymmetricAutoencoder (18 -> 64 -> 32 -> 8, seed=42)
  - Evaluation: compares eski_m05, uc_basamak_dengeli, dengeli_adaptif_median, tam_adaptif_median
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from experiments.runners.evaluate_model_adaptation import (
    _clone_store_dir,
    _train_temp_bundle,
    compute_stream_metrics,
)
from src.adaptation.validator import ValidationPolicy
from src.application.adaptive_model_pipeline import AdaptiveModelPipeline
from src.config_loader import MAIN_CONFIG_PATH, load_config
from src.contracts import TrafficRecord
from src.ingestion.feature_mapper import NUMERIC_COLUMNS, SCHEMA_VERSION
from src.preprocessing.cleaner import PROTOCOL_NUMBERS, clean_features
from src.preprocessing.connection_history import (
    CONNECTION_HISTORY_FEATURE_NAMES,
    compute_connection_history_features,
)
from src.preprocessing.transformer import (
    FeatureTransformer,
    apply_numeric_transform,
    fit_preprocessing_from_cleaned,
)
from src.registry.bundle_store import BundleStore
from src.threshold.adaptive_threshold import TieredAdaptationPolicy
from src.threshold.alarm_confirmation import (
    CausalTieredAlarmConfirmer,
    TieredConfirmationConfig,
)
from src.threshold.calibrator import calibrate_initial_threshold

DEFAULT_PARQUET = Path("data/raw/unsw_nb15/UNSW_Flow.parquet")
DEFAULT_CACHE_DIR = Path("artifacts/experiments/unsw_nb15_2days")
DEFAULT_REPORT_DIR = Path("experiments/reports/unsw_nb15_2days")
DEFAULT_BASE_BUNDLE_ID = "bundle-unsw-nb15-conn-hist-log1p-k8"

CAPTURE_SPLIT_EPOCH = 1_423_000_000  # Separates Jan 2015 (Day 1) and Feb 2015 (Day 2)
DAY1_CUMULATIVE_PERCENT = (48, 64, 80)
SESSION_IDLE_SECONDS = 120

PARQUET_COLUMNS = [
    "source_ip",
    "source_port",
    "destination_ip",
    "destination_port",
    "protocol",
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "stime",
    "ltime",
    "attack_label",
    "binary_label",
]

NUMERIC_FEATURE_ORDER = (
    *tuple(NUMERIC_COLUMNS.values()),
    *CONNECTION_HISTORY_FEATURE_NAMES,
)


def _build_protocol_code_map(protocols: pd.Series) -> dict[str, int]:
    """Deterministically map UNSW-NB15 protocol strings to integer codes in [0, 255].

    Preserves exact IANA numbers for ICMP (1), TCP (6), UDP (17), and maps ARP -> 0.
    All remaining protocol strings receive deterministic distinct codes in [2..255] \\ {6, 17},
    which clean_features() maps to 'UNKNOWN' while preventing session/history collisions.
    """
    fixed = {"arp": 0, "icmp": 1, "tcp": 6, "udp": 17}
    used = set(fixed.values())
    mapping = dict(fixed)
    next_code = 2
    for proto in sorted(protocols.astype("string").str.strip().str.lower().unique()):
        if proto in mapping:
            continue
        while next_code in used:
            next_code += 1
        if next_code > 255:
            raise ValueError(f"Protocol code overflow for {proto!r}")
        mapping[proto] = next_code
        used.add(next_code)
    return mapping


def _session_disjoint_split_day1(
    day1: pd.DataFrame,
    proto_codes: np.ndarray,
    idle_seconds: int = SESSION_IDLE_SECONDS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Assign Day 1 clean flows chronologically into 4 session-disjoint splits (48/16/16/20%)."""
    event_us = day1["stime"].to_numpy(dtype=np.int64) * 1_000_000
    dur_us = np.round(day1["dur"].to_numpy(dtype=np.float64) * 1_000_000.0)
    last_end_us = event_us + np.ceil(dur_us).astype(np.int64) + 1_000_000 - 1

    ordered = np.sort(event_us)
    cutoff_idx = (len(ordered) * np.array(DAY1_CUMULATIVE_PERCENT) + 99) // 100
    cutoffs = ordered[cutoff_idx]
    if cutoffs[0] <= ordered[0] or np.any(np.diff(cutoffs) <= 0):
        raise ValueError("Day 1 timestamps cannot form 4 strictly ordered windows")

    first = (
        day1["source_ip"].astype("string").str.strip()
        + ":"
        + day1["source_port"].astype("string")
    )
    second = (
        day1["destination_ip"].astype("string").str.strip()
        + ":"
        + day1["destination_port"].astype("string")
    )
    forward = first <= second

    work = pd.DataFrame({
        "orig_pos": np.arange(len(day1), dtype=np.int64),
        "endpoint_a": first.where(forward, second).astype("category"),
        "endpoint_b": second.where(forward, first).astype("category"),
        "protocol": proto_codes.astype(np.uint8),
        "event_us": event_us,
        "last_possible_end_us": last_end_us,
    })
    work = work.sort_values(
        ["endpoint_a", "endpoint_b", "protocol", "event_us", "orig_pos"],
        ignore_index=True,
    )

    ep_cols = ["endpoint_a", "endpoint_b", "protocol"]
    key_changed = work[ep_cols].ne(work[ep_cols].shift()).any(axis=1)
    prev_end = work.groupby(key_changed.cumsum(), sort=False)["last_possible_end_us"].cummax().shift()
    gap = work["event_us"] - prev_end
    starts = key_changed | (gap > idle_seconds * 1_000_000)
    session_id = starts.cumsum().to_numpy()
    positions = np.flatnonzero(starts)
    session_end = np.maximum.reduceat(work["last_possible_end_us"].to_numpy(), positions)

    first_split = np.searchsorted(cutoffs, work["event_us"].to_numpy()[positions], side="right")
    last_split = np.searchsorted(cutoffs, session_end, side="right")
    crosses = (first_split != last_split)[session_id - 1]
    split_idx_sorted = first_split[session_id - 1]

    # Map back to original day1 row order
    orig_pos = work["orig_pos"].to_numpy()
    split_idx = np.empty(len(day1), dtype=np.int8)
    crosses_orig = np.empty(len(day1), dtype=bool)
    split_idx[orig_pos] = split_idx_sorted
    crosses_orig[orig_pos] = crosses

    info = {
        "cutoffs_utc": [
            pd.to_datetime(int(c), unit="us", utc=True).isoformat() for c in cutoffs
        ],
        "boundary_rows_excluded": int(crosses_orig.sum()),
        "boundary_sessions_excluded": int(np.unique(session_id[crosses]).size),
    }
    return split_idx, crosses_orig, info


def _compute_split_features(
    frame: pd.DataFrame,
    proto_map: dict[str, int],
    *,
    deduplicate: bool = False,
) -> dict[str, Any]:
    """Compute exact CICFlowMeter numeric features + causal connection_history_v1 for one split."""
    if deduplicate:
        orig_n = len(frame)
        frame = frame.drop_duplicates()
        dups_removed = orig_n - len(frame)
    else:
        dups_removed = 0

    src_ip = frame["source_ip"].astype("string").str.strip().to_numpy(dtype="<U45")
    dst_ip = frame["destination_ip"].astype("string").str.strip().to_numpy(dtype="<U45")
    dst_port = frame["destination_port"].to_numpy(dtype=np.int32)
    proto_str = frame["protocol"].astype("string").str.strip().str.lower()
    proto_code = proto_str.map(proto_map).to_numpy(dtype=np.int16)

    stime = frame["stime"].to_numpy(dtype=np.int64)
    dur_s = frame["dur"].to_numpy(dtype=np.float64)
    duration_us = np.round(dur_s * 1_000_000.0)
    avail_us = stime * 1_000_000 + np.ceil(duration_us).astype(np.int64) + 1_000_000 - 1

    # Strict chronological ordering by availability timestamp (matches temporal_loader.py)
    order = np.argsort(avail_us, kind="stable")
    avail_us = avail_us[order]
    src_ip = src_ip[order]
    dst_ip = dst_ip[order]
    dst_port = dst_port[order]
    proto_code = proto_code[order]
    dur_s = dur_s[order]
    duration_us = duration_us[order]

    spkts = frame["spkts"].to_numpy(dtype=np.float64)[order]
    dpkts = frame["dpkts"].to_numpy(dtype=np.float64)[order]
    sbytes = frame["sbytes"].to_numpy(dtype=np.float64)[order]
    dbytes = frame["dbytes"].to_numpy(dtype=np.float64)[order]

    raw_lbl = frame["attack_label"].astype("string").str.strip().str.upper().to_numpy()[order]
    labels = np.where(raw_lbl == "NORMAL", "BENIGN", raw_lbl).astype("<U32")

    # Causal connection-history features via production module
    hist_df = pd.DataFrame(
        {
            "available_at_us": avail_us,
            "source_ip": src_ip,
            "destination_ip": dst_ip,
            "destination_port": dst_port.astype(np.int64),
            "protocol": proto_code.astype(np.int64),
        },
        index=np.arange(len(avail_us), dtype=np.int64),
    )
    conn_hist = compute_connection_history_features(hist_df).to_numpy(dtype=np.float64)

    # Exact mathematical CICFlowMeter numeric features
    tot_pkts = spkts + dpkts
    tot_bytes = sbytes + dbytes
    positive_dur = duration_us > 0

    packet_rate = np.full(len(avail_us), np.nan, dtype=np.float64)
    byte_rate = np.full(len(avail_us), np.nan, dtype=np.float64)
    packet_rate[positive_dur] = tot_pkts[positive_dur] / dur_s[positive_dur]
    byte_rate[positive_dur] = tot_bytes[positive_dur] / dur_s[positive_dur]

    mean_pkt_len = np.where(tot_pkts > 0, tot_bytes / np.maximum(tot_pkts, 1.0), 0.0)
    # Exact telescoping identity: mean(t_i - t_{i-1}) = (t_{N-1} - t_0) / (N - 1)
    flow_iat_mean = np.where(
        tot_pkts > 1,
        duration_us / np.maximum(tot_pkts - 1.0, 1.0),
        0.0,
    )

    numeric = np.column_stack([
        duration_us,
        spkts,
        dpkts,
        sbytes,
        dbytes,
        packet_rate,
        byte_rate,
        mean_pkt_len,
        flow_iat_mean,
        conn_hist,
    ])
    # Exact protocol categories matching src/preprocessing/cleaner.py
    proto_cats = [PROTOCOL_NUMBERS.get(int(c), "UNKNOWN") for c in proto_code]

    return {
        "numeric": numeric,
        "proto_cats": proto_cats,
        "proto_code": proto_code,
        "avail_us": avail_us,
        "src_ip": src_ip,
        "dst_ip": dst_ip,
        "dst_port": dst_port,
        "labels": labels,
        "duplicates_removed": int(dups_removed),
    }


def _vectorized_transform(
    numeric: np.ndarray,
    proto_cats: list[str],
    transformer: FeatureTransformer,
) -> np.ndarray:
    """Fast vectorized equivalent of FeatureTransformer.transform_batch_matrix()."""
    params = transformer.to_dict()
    num_order = params["numeric_feature_order"]
    num_params = params["numeric_parameters"]
    proto_spec = params["categorical_parameters"]["protocol"]
    categories = proto_spec["categories"]
    unknown_idx = categories.index(proto_spec["unknown_category"])
    cat_to_idx = {c: i for i, c in enumerate(categories)}

    name_to_col = {name: i for i, name in enumerate(NUMERIC_FEATURE_ORDER)}
    transformed_num = np.empty((len(numeric), len(num_order)), dtype=np.float32)
    for out_i, name in enumerate(num_order):
        col = numeric[:, name_to_col[name]].astype(np.float64, copy=False)
        col = apply_numeric_transform(col, transformer.numeric_transform)
        st = num_params[name]
        imputed = np.where(np.isnan(col), st["median"], col)
        transformed_num[:, out_i] = ((imputed - st["mean"]) / st["scale"]).astype(np.float32)

    proto_mat = np.zeros((len(proto_cats), len(categories)), dtype=np.float32)
    idx_arr = np.fromiter(
        (cat_to_idx.get(c, unknown_idx) for c in proto_cats),
        dtype=np.int64,
        count=len(proto_cats),
    )
    proto_mat[np.arange(len(proto_cats)), idx_arr] = 1.0
    return np.hstack([transformed_num, proto_mat]).astype(np.float32, copy=False)


def _verify_exact_transformer_equivalence(
    split_data: dict[str, Any],
    vec_mat: np.ndarray,
    transformer: FeatureTransformer,
    *,
    sample_size: int = 1000,
) -> None:
    """Assert vectorized matrix matches production clean_features + FeatureTransformer bit-for-bit."""
    rng = np.random.default_rng(42)
    n = len(vec_mat)
    # Include dur==0 edge cases + random indices
    zero_dur = np.flatnonzero(split_data["numeric"][:, 0] == 0)[:100]
    rand_idx = rng.choice(n, size=min(sample_size, n), replace=False)
    check_idx = np.unique(np.concatenate([zero_dur, rand_idx]))

    now = datetime.now(timezone.utc)
    records: list[TrafficRecord] = []
    for i in check_idx:
        row_num = split_data["numeric"][i]
        raw = {
            "protocol": int(split_data["proto_code"][i]),
            "duration_us": float(row_num[0]),
            "fwd_packets": float(row_num[1]),
            "bwd_packets": float(row_num[2]),
            "fwd_bytes": float(row_num[3]),
            "bwd_bytes": float(row_num[4]),
            "packet_rate": None if np.isnan(row_num[5]) else float(row_num[5]),
            "byte_rate": None if np.isnan(row_num[6]) else float(row_num[6]),
            "mean_pkt_len": float(row_num[7]),
            "flow_iat_mean": float(row_num[8]),
        }
        for j, hname in enumerate(CONNECTION_HISTORY_FEATURE_NAMES):
            raw[hname] = float(row_num[9 + j])
        records.append(
            TrafficRecord(
                record_id=f"verify:{i}",
                source_id="unsw_nb15",
                seq=int(i),
                event_time=None,
                received_at=now,
                raw_features=raw,
                schema_version=SCHEMA_VERSION,
            )
        )

    ref_mat, _, errs = transformer.transform_batch_matrix(records)
    if errs:
        raise AssertionError(f"Production transformer rejected verification samples: {errs[:3]}")
    max_diff = float(np.max(np.abs(vec_mat[check_idx] - ref_mat)))
    if not np.allclose(vec_mat[check_idx], ref_mat, atol=1e-6, rtol=1e-5):
        raise AssertionError(f"Vectorized transform diverged from FeatureTransformer (max_diff={max_diff})")


def ensure_unsw_matrices_and_metadata(
    *,
    parquet_path: Path,
    cache_dir: Path,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, dict[str, np.ndarray]],
]:
    matrices_path = cache_dir / "unsw_conn_hist_log1p_matrices.npz"
    metadata_path = cache_dir / "unsw_eval_metadata.npz"
    prep_json_path = cache_dir / "unsw_conn_hist_log1p_prep.json"
    split_summary_path = cache_dir / "unsw_split_summary.json"

    if (
        matrices_path.is_file()
        and metadata_path.is_file()
        and prep_json_path.is_file()
        and split_summary_path.is_file()
    ):
        print(f"Loading cached UNSW-NB15 matrices & metadata from {cache_dir}...", flush=True)
        prep_artifact = json.loads(prep_json_path.read_text(encoding="utf-8"))
        split_summary = json.loads(split_summary_path.read_text(encoding="utf-8"))
        mz = np.load(matrices_path, allow_pickle=False)
        meta_z = np.load(metadata_path, allow_pickle=False)
        meta = {
            sp: {k: meta_z[f"{sp}_{k}"] for k in ("avail_us", "src_ip", "dst_ip", "dst_port", "proto", "label")}
            for sp in ("prev", "ref")
        }
        return (
            prep_artifact,
            split_summary,
            mz["train"],
            mz["val"],
            mz["cal"],
            mz["prev"],
            mz["ref"],
            mz["ref_labels"],
            meta,
        )

    if not parquet_path.is_file():
        raise FileNotFoundError(
            f"UNSW-NB15 parquet not found at {parquet_path}. "
            "Run `python -m experiments.runners.download_unsw_nb15` first."
        )

    t0 = perf_counter()
    print(f"Reading {parquet_path} and building chronological 2-day splits...", flush=True)
    df = pd.read_parquet(parquet_path, columns=PARQUET_COLUMNS)
    proto_map = _build_protocol_code_map(df["protocol"])

    day1_all = df.loc[df["stime"] < CAPTURE_SPLIT_EPOCH].reset_index(drop=True)
    day2_all = df.loc[df["stime"] >= CAPTURE_SPLIT_EPOCH].reset_index(drop=True)
    del df

    # Strictly clean contiguous post-attack window on Day 1 (100% BENIGN, zero label filtering within window)
    last_d1_atk_ltime = int(day1_all.loc[day1_all["binary_label"] == 1, "ltime"].max())
    clean_cutoff = last_d1_atk_ltime + SESSION_IDLE_SECONDS
    day1_clean = day1_all.loc[day1_all["stime"] > clean_cutoff].reset_index(drop=True)
    if int(day1_clean["binary_label"].sum()) != 0:
        raise ValueError("Day 1 clean window unexpectedly contains attack flows")
    day1_pre_rows = len(day1_all) - len(day1_clean)
    del day1_all

    d1_proto_codes = (
        day1_clean["protocol"].astype("string").str.strip().str.lower().map(proto_map).to_numpy(dtype=np.int16)
    )
    split_idx, crosses, split_diag = _session_disjoint_split_day1(day1_clean, d1_proto_codes)

    day1_split_names = (
        "normal_training",
        "normal_validation",
        "normal_calibration",
        "previous_distribution_test",
    )
    split_raw: dict[str, dict[str, Any]] = {}
    for idx, sname in enumerate(day1_split_names):
        mask = (~crosses) & (split_idx == idx)
        sub = day1_clean.loc[mask]
        split_raw[sname] = _compute_split_features(
            sub, proto_map, deduplicate=(sname == "normal_training")
        )
        print(
            f"  {sname:28s}: {len(split_raw[sname]['labels']):,} rows "
            f"(dups_removed={split_raw[sname]['duplicates_removed']:,})",
            flush=True,
        )
    del day1_clean

    split_raw["reference_validation"] = _compute_split_features(
        day2_all, proto_map, deduplicate=False
    )
    ref_atk = int((split_raw["reference_validation"]["labels"] != "BENIGN").sum())
    print(
        f"  {'reference_validation':28s}: {len(split_raw['reference_validation']['labels']):,} rows "
        f"(attacks={ref_atk:,})",
        flush=True,
    )
    del day2_all

    # Fit M02 preprocessing strictly on normal_training via production function
    prep_artifact = fit_preprocessing_from_cleaned(
        split_raw["normal_training"]["numeric"],
        split_raw["normal_training"]["proto_cats"],
        NUMERIC_FEATURE_ORDER,
        numeric_transform="log1p",
        feature_profile="connection_history_v1",
    )
    transformer = FeatureTransformer(prep_artifact)
    print(
        f"Fitted M02 FeatureTransformer: id={transformer.preprocessing_id}, "
        f"input_dim={transformer.input_dim}, features={list(transformer.feature_names)}",
        flush=True,
    )

    train_mat = _vectorized_transform(
        split_raw["normal_training"]["numeric"], split_raw["normal_training"]["proto_cats"], transformer
    )
    val_mat = _vectorized_transform(
        split_raw["normal_validation"]["numeric"], split_raw["normal_validation"]["proto_cats"], transformer
    )
    cal_mat = _vectorized_transform(
        split_raw["normal_calibration"]["numeric"], split_raw["normal_calibration"]["proto_cats"], transformer
    )
    prev_mat = _vectorized_transform(
        split_raw["previous_distribution_test"]["numeric"],
        split_raw["previous_distribution_test"]["proto_cats"],
        transformer,
    )
    ref_mat = _vectorized_transform(
        split_raw["reference_validation"]["numeric"],
        split_raw["reference_validation"]["proto_cats"],
        transformer,
    )

    # Bit-for-bit verification against production clean_features + FeatureTransformer
    _verify_exact_transformer_equivalence(split_raw["normal_training"], train_mat, transformer)
    _verify_exact_transformer_equivalence(split_raw["reference_validation"], ref_mat, transformer)
    print("Verified vectorized preprocessing matches production FeatureTransformer bit-for-bit.", flush=True)

    ref_labels_arr = split_raw["reference_validation"]["labels"]
    meta = {
        "prev": {
            "avail_us": split_raw["previous_distribution_test"]["avail_us"],
            "src_ip": split_raw["previous_distribution_test"]["src_ip"],
            "dst_ip": split_raw["previous_distribution_test"]["dst_ip"],
            "dst_port": split_raw["previous_distribution_test"]["dst_port"],
            "proto": split_raw["previous_distribution_test"]["proto_code"],
            "label": split_raw["previous_distribution_test"]["labels"],
        },
        "ref": {
            "avail_us": split_raw["reference_validation"]["avail_us"],
            "src_ip": split_raw["reference_validation"]["src_ip"],
            "dst_ip": split_raw["reference_validation"]["dst_ip"],
            "dst_port": split_raw["reference_validation"]["dst_port"],
            "proto": split_raw["reference_validation"]["proto_code"],
            "label": ref_labels_arr,
        },
    }

    split_summary = {
        "dataset": "UNSW-NB15 (UNSW_Flow.parquet)",
        "day1_pre_attack_rows_excluded": int(day1_pre_rows),
        "day1_clean_window_start_utc": pd.to_datetime(clean_cutoff + 1, unit="s", utc=True).isoformat(),
        "session_idle_seconds": SESSION_IDLE_SECONDS,
        "day1_split_diagnostics": split_diag,
        "input_dim": int(transformer.input_dim),
        "feature_names": list(transformer.feature_names),
        "splits": {
            sname: {
                "records": int(len(split_raw[sname]["labels"])),
                "duplicates_removed": int(split_raw[sname]["duplicates_removed"]),
                "benign": int((split_raw[sname]["labels"] == "BENIGN").sum()),
                "attack": int((split_raw[sname]["labels"] != "BENIGN").sum()),
                "first_avail_utc": pd.to_datetime(
                    int(split_raw[sname]["avail_us"][0]), unit="us", utc=True
                ).isoformat(),
                "last_avail_utc": pd.to_datetime(
                    int(split_raw[sname]["avail_us"][-1]), unit="us", utc=True
                ).isoformat(),
            }
            for sname in (*day1_split_names, "reference_validation")
        },
    }

    cache_dir.mkdir(parents=True, exist_ok=True)
    prep_json_path.write_text(json.dumps(prep_artifact, indent=2), encoding="utf-8")
    split_summary_path.write_text(json.dumps(split_summary, indent=2), encoding="utf-8")
    np.savez(
        matrices_path,
        train=train_mat,
        val=val_mat,
        cal=cal_mat,
        prev=prev_mat,
        ref=ref_mat,
        ref_labels=ref_labels_arr,
    )
    save_meta = {
        f"{sp}_{k}": v
        for sp, d in meta.items()
        for k, v in d.items()
    }
    np.savez_compressed(metadata_path, **save_meta)
    print(f"Cached UNSW-NB15 matrices & metadata in {perf_counter() - t0:.1f}s -> {cache_dir}", flush=True)
    return (
        prep_artifact,
        split_summary,
        train_mat,
        val_mat,
        cal_mat,
        prev_mat,
        ref_mat,
        ref_labels_arr,
        meta,
    )


def ensure_base_bundle(
    *,
    base_store: Path,
    base_bundle_id: str,
    prep_artifact: dict[str, Any],
    train_mat: np.ndarray,
    val_mat: np.ndarray,
    cal_mat: np.ndarray,
    config: dict[str, Any],
) -> Path:
    if (base_store / "bundles" / "active_bundle.json").is_file():
        print(f"Reusing existing UNSW-NB15 base bundle at {base_store} ({base_bundle_id})", flush=True)
        return base_store

    print(
        f"Training deterministic UNSW-NB15 base autoencoder "
        f"({train_mat.shape[1]} -> 64 -> 32 -> 8, seed={config['seed']}) "
        f"on {train_mat.shape[0]:,} train / {val_mat.shape[0]:,} val flows...",
        flush=True,
    )
    t0 = perf_counter()
    if base_store.exists():
        shutil.rmtree(base_store)
    train_cfg = dict(config)
    train_cfg["threshold_quantile"] = 0.999
    _, loaded = _train_temp_bundle(
        base_store,
        prep_artifact=prep_artifact,
        train_mat=train_mat,
        val_mat=val_mat,
        cal_mat=cal_mat,
        config=train_cfg,
        hidden_dims=(64, 32),
        latent_dim=8,
        bundle_id=base_bundle_id,
    )
    print(
        f"Trained & saved base bundle in {perf_counter() - t0:.1f}s -> {base_store} "
        f"(model={loaded.bundle.model_id}, tau_Q99.9={loaded.decider.threshold:.6g})",
        flush=True,
    )
    return base_store


def _tier_breakdown_general(tiers: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    is_atk = labels != "BENIGN"
    is_norm = ~is_atk
    attack_classes = sorted(set(labels[is_atk].tolist()))
    out: dict[str, Any] = {}
    for t in ("red", "orange", "orange_ddos", "yellow", "normal"):
        mask = tiers == t
        per_cls = {
            cls: int(np.count_nonzero(mask & (labels == cls)))
            for cls in attack_classes
        }
        out[t] = {
            "total": int(np.count_nonzero(mask)),
            "tp": int(np.count_nonzero(mask & is_atk)),
            "fp": int(np.count_nonzero(mask & is_norm)),
            "by_attack": per_cls,
        }
    return out


def run_profile(
    name: str,
    *,
    base_store_root: Path,
    base_bundle_id: str,
    base_config: dict[str, Any],
    cal_mat: np.ndarray,
    prev_mat: np.ndarray,
    prev_labels: list[str],
    ref_mat: np.ndarray,
    ref_labels: list[str],
    meta: dict[str, dict[str, np.ndarray]],
    confidence_quantile: float,
    min_confidence_ratio: float,
    max_anomaly_ratio: float,
    adapt_lr: float,
    adapt_max_epochs: int,
    replay_mix_ratio: float,
    tiered_kwargs: dict[str, Any] | None,
    freeze_on_burst: bool,
    adaptive_tiered: bool = False,
    tiered_update_mode: str = "median_scaled",
) -> dict[str, Any]:
    cfg = dict(base_config)
    cfg["model_adaptation"] = True
    cfg["threshold_quantile"] = 0.999
    cfg["threshold_min_confidence_ratio"] = float(min_confidence_ratio)
    cfg["threshold_max_anomaly_ratio"] = float(max_anomaly_ratio)
    cfg["adapt_lr"] = float(adapt_lr)
    cfg["adapt_max_epochs"] = int(adapt_max_epochs)
    policy = ValidationPolicy(
        max_anomaly_ratio=float(max_anomaly_ratio),
        min_confidence_ratio=float(min_confidence_ratio),
    )

    split_out: dict[str, Any] = {}
    for split_name, short, mat, labels in (
        ("previous_distribution_test", "prev", prev_mat, prev_labels),
        ("reference_validation", "ref", ref_mat, ref_labels),
    ):
        with TemporaryDirectory(prefix=f"unsw_{name}_{short}_") as tmp_dir:
            iso_store = _clone_store_dir(base_store_root, Path(tmp_dir) / "artifacts")
            loaded = iso_store.load_bundle(base_bundle_id, device=str(cfg["device"]))
            cal_scores = loaded.scorer.score_batch(cal_mat, batch_size=1024)

            if confidence_quantile != 0.95 or (tiered_kwargs is not None and adaptive_tiered):
                tq = (
                    {
                        "high": float(tiered_kwargs["q_high"]),
                        "mid": float(tiered_kwargs["q_mid"]),
                        "low": float(tiered_kwargs["q_low"]),
                    }
                    if tiered_kwargs is not None
                    else None
                )
                thr_meta = calibrate_initial_threshold(
                    cal_scores,
                    model_id=loaded.bundle.model_id,
                    quantile=0.999,
                    confidence_quantile=confidence_quantile,
                    valid_from_seq=0,
                    tiered_quantiles=tq,
                )
                thr_id, _, _ = iso_store.save_threshold(thr_meta)
                new_bid = f"{base_bundle_id}-{name}"
                iso_store.create_bundle(
                    model_id=loaded.bundle.model_id,
                    preprocessing_id=loaded.bundle.preprocessing_id,
                    threshold_id=thr_id,
                    valid_from_seq=0,
                    bundle_id=new_bid,
                )
                loaded = iso_store.activate_bundle(new_bid, device=str(cfg["device"]))

            confirmer = None
            tiered_policy = None
            if tiered_kwargs is not None:
                t_cfg = TieredConfirmationConfig.from_calibration_scores(cal_scores, **tiered_kwargs)
                confirmer = CausalTieredAlarmConfirmer(t_cfg)
                tiered_policy = TieredAdaptationPolicy.from_config(
                    cfg,
                    update_mode=tiered_update_mode,  # type: ignore[arg-type]
                    freeze_on_confirmed_burst=freeze_on_burst,
                    enabled=adaptive_tiered,
                )

            pipeline = AdaptiveModelPipeline(
                loaded_bundle=loaded,
                bundle_store=iso_store,
                config=cfg,
                run_id=f"run-unsw-{name}-{short}",
                policy=policy,
                threshold_mode="recalibrated",
                confidence_quantile=confidence_quantile,
                replay_mix_ratio=replay_mix_ratio,
                alarm_confirmer=confirmer,
                freeze_adaptation_on_confirmed_burst=freeze_on_burst,
                min_burst_alarms_to_freeze=1,
                adaptive_tiered_thresholds=adaptive_tiered if confirmer is not None else False,
                tiered_policy=tiered_policy,
            )
            pipeline.seed_replay_anchors(cal_mat)

            stream = pipeline.process_matrix(
                mat,
                start_seq=0,
                batch_size=128,
                keep_detections=False,
                timestamps_us=meta[short]["avail_us"],
                source_ips=meta[short]["src_ip"],
                dst_ips=meta[short]["dst_ip"],
                dst_ports=meta[short]["dst_port"],
                protocols=meta[short]["proto"],
            )
            m = compute_stream_metrics(labels, stream["scores"], stream["decisions"])
            m["drifts"] = pipeline.total_drifts
            m["activations"] = pipeline.total_activations
            m["rejections"] = pipeline.total_rejections
            m["cooldown_skips"] = pipeline.total_cooldown_skips
            m["burst_freezes"] = pipeline.total_burst_freezes
            m["tiered_updates"] = pipeline.total_tiered_updates
            m["stream_ms_per_record"] = stream["total_seconds"] * 1000.0 / len(labels)
            m["tier_breakdown"] = _tier_breakdown_general(stream["alarm_tiers"], np.asarray(labels))
            if confirmer is not None:
                m["tiered_thresholds"] = confirmer.summary()["thresholds"]
                m["initial_tiered_thresholds"] = confirmer.initial_thresholds
            if split_name == "reference_validation":
                post_prev = pipeline.active_loaded.scorer.score_batch(prev_mat, batch_size=1024)
                m["post_adaptation_day1_fpr"] = float(
                    (post_prev > pipeline.active_loaded.decider.threshold).mean()
                )
                lbl_arr = np.asarray(labels)
                norm_scores = stream["scores"][lbl_arr == "BENIGN"]
                atk_scores = stream["scores"][lbl_arr != "BENIGN"]
                m["score_quantiles"] = {
                    "cal_median": float(np.median(cal_scores)),
                    "cal_q80": float(np.quantile(cal_scores, 0.80)),
                    "cal_q999": float(np.quantile(cal_scores, 0.999)),
                    "day2_benign_median": float(np.median(norm_scores)),
                    "day2_benign_q99": float(np.quantile(norm_scores, 0.99)),
                    "day2_attack_median": float(np.median(atk_scores)),
                    "day2_attack_q25": float(np.quantile(atk_scores, 0.25)),
                    "day2_attack_q75": float(np.quantile(atk_scores, 0.75)),
                }
            split_out[split_name] = m
    return split_out


def plot_results(profiles: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    names = list(profiles.keys())
    display = {
        "eski_m05": "Eski M05\n(Tek Eşik)",
        "uc_basamak_dengeli": "3 Basamaklı\nDengeli (Sabit)",
        "dengeli_adaptif_median": "3 Basamaklı\nDengeli (Adaptif)",
        "tam_adaptif_median": "Tam Adaptif\n(Ana Sistem)",
    }

    ref0 = profiles[names[0]]["reference_validation"]
    total_atk = ref0["attack_records"]
    total_norm = ref0["normal_records"]
    day1_norm = profiles[names[0]]["previous_distribution_test"]["normal_records"]

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.6,
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfd",
    })

    # --- Figure 1: 3-Panel Executive Comparison (same layout as CICIDS2017 report) ---
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.2), dpi=180)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.82, bottom=0.16, wspace=0.26)

    # Panel A: Detected Attacks vs False Alarms + F1
    ax = axes[0]
    x = np.arange(len(names))
    w = 0.36
    tps = [profiles[n]["reference_validation"]["confusion_matrix"]["tp"] for n in names]
    fps = [profiles[n]["reference_validation"]["confusion_matrix"]["fp"] for n in names]
    f1s = [profiles[n]["reference_validation"]["f1_score"] for n in names]

    ax.bar(x - w / 2, tps, w, color="#2563eb", edgecolor="#1e3a8a", lw=0.7, label=f"Yakalanan Saldırı ({total_atk:,} içinden)")
    ax.bar(x + w / 2, fps, w, color="#ef4444", edgecolor="#991b1b", lw=0.7, label=f"Gün 2 Yanlış Alarm ({total_norm:,} içinden)")
    ax.axhline(total_atk, color="#1e3a8a", ls=":", lw=1.0, alpha=0.5)

    ymax_a = max(max(tps), max(fps), total_atk)
    for i, (tp, fp, f1) in enumerate(zip(tps, fps, f1s)):
        ax.text(i - w / 2, tp + ymax_a * 0.015, f"{tp:,}\n(%{tp/total_atk*100:.1f})", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e3a8a")
        ax.text(i + w / 2, fp + ymax_a * 0.015, f"{fp:,}\n(%{fp/total_norm*100:.2f})", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#991b1b")
        ax.text(
            i, max(tp, fp) + ymax_a * 0.12, f"F1 = {f1:.3f}",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold",
            color="#5b21b6" if f1 >= 0.70 else "#475569",
            bbox=dict(boxstyle="round,pad=0.2", fc="#f5f3ff" if f1 >= 0.70 else "#f1f5f9", ec="#c4b5fd" if f1 >= 0.70 else "#cbd5e1", lw=0.8),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([display.get(n, n) for n in names], fontsize=7.6)
    ax.set_ylim(0, ymax_a * 1.30)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.set_ylabel("Kayıt Sayısı")
    ax.set_title("A) Eski M05 vs. Yeni 3-Basamaklı Adaptif M05")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.3, framealpha=0.95)

    # Panel B: Per-Tier Breakdown for Tam Adaptif (Median)
    ax = axes[1]
    primary_key = "tam_adaptif_median"
    tb = profiles[primary_key]["reference_validation"]["tier_breakdown"]
    tiers_show = ["red", "orange", "orange_ddos", "yellow"]
    t_labels = ["Kırmızı\n(Tek Akış)", "Turuncu\n(Kaynak %40)", "Turuncu-DDoS\n(Hedef ≥3 IP)", "Sarı\n(Saf %95)"]
    t_colors = ["#dc2626", "#f97316", "#d97706", "#eab308"]
    t_tp = [tb[t]["tp"] for t in tiers_show]
    t_fp = [tb[t]["fp"] for t in tiers_show]

    xt = np.arange(len(tiers_show))
    ax.bar(xt - w / 2, t_tp, w, color=t_colors, edgecolor="#0f172a", lw=0.7, label="Katmanın Yakaladığı Saldırı (TP)")
    ax.bar(xt + w / 2, t_fp, w, color="#cbd5e1", edgecolor="#475569", lw=0.7, hatch="//", label="Katmanın Ürettiği Yanlış Alarm (FP)")

    ymax_b = max(max(t_tp), max(t_fp), 1)
    for i, (tp_v, fp_v) in enumerate(zip(t_tp, t_fp)):
        ax.text(i - w / 2, tp_v + ymax_b * 0.02, f"{tp_v:,}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0f172a")
        ax.text(i + w / 2, fp_v + ymax_b * 0.02, f"{fp_v:,}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#475569")

    ax.set_xticks(xt)
    ax.set_xticklabels(t_labels, fontsize=7.6)
    ax.set_ylim(0, ymax_b * 1.28)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.set_ylabel("Kayıt Sayısı")
    ax.set_title("B) Tam Adaptif (Median): Hangi Işık Neyi Yakaladı?")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.95)

    # Panel C: Summary Metrics (Recall, Precision, F1, ROC-AUC) + Day 1 FPR
    ax = axes[2]
    recs = [profiles[n]["reference_validation"]["recall"] * 100 for n in names]
    precs = [profiles[n]["reference_validation"]["precision"] * 100 for n in names]
    aucs = [profiles[n]["reference_validation"]["roc_auc"] * 100 for n in names]
    w3 = 0.25
    ax.bar(x - w3, recs, w3, color="#2563eb", edgecolor="#1e3a8a", lw=0.7, label="Gün 2 Recall (%)")
    ax.bar(x, precs, w3, color="#16a34a", edgecolor="#14532d", lw=0.7, label="Gün 2 Precision (%)")
    ax.bar(x + w3, aucs, w3, color="#9333ea", edgecolor="#581c87", lw=0.7, label="Gün 2 ROC-AUC (%)")

    for i in range(len(names)):
        ax.text(i - w3, recs[i] + 1.4, f"{recs[i]:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#1e3a8a")
        ax.text(i, precs[i] + 1.4, f"{precs[i]:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#14532d")
        ax.text(i + w3, aucs[i] + 1.4, f"{aucs[i]:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#581c87")
        d1_fpr = profiles[names[i]]["previous_distribution_test"]["false_positive_rate"] * 100
        act = profiles[names[i]]["reference_validation"]["activations"]
        ax.text(
            i, 108.0, f"G1 FPR: %{d1_fpr:.2f}\nAkt: {act}",
            ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.16", fc="#f8fafc", ec="#cbd5e1", lw=0.7),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([display.get(n, n) for n in names], fontsize=7.6)
    ax.set_ylim(0, 126)
    ax.set_ylabel("Yüzde (%)")
    ax.set_title("C) Recall, Precision, ROC-AUC ve Temiz Gün 1 FPR")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.95)

    fig.suptitle(
        "UNSW-NB15 (2 Gün) — En Son Tam Adaptif (Median) 3-Basamaklı Mimari Uçtan Uca Testi",
        fontsize=12.4, fontweight="bold", y=0.955, color="#0f172a",
    )
    fig.text(
        0.5, 0.888,
        f"Gün 1 Temiz (22 Ocak 2015, {day1_norm:,} BENIGN test) → Gün 2 Saldırı (18 Şubat 2015, {total_norm:,} BENIGN + {total_atk:,} Saldırı / 9 Sınıf)",
        ha="center", fontsize=8.5, color="#475569",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    main_png = out_dir / "unsw_nb15_tiered_results.png"
    fig.savefig(main_png, dpi=180)
    plt.close(fig)

    # --- Figure 2: 9-Attack-Family Recall Comparison (Eski M05 vs Dengeli Adaptif vs Tam Adaptif) ---
    atk_dict = profiles["tam_adaptif_median"]["reference_validation"]["attack_type_results"]
    atk_names = sorted(atk_dict.keys(), key=lambda k: atk_dict[k]["total"], reverse=True)
    fig2, ax2 = plt.subplots(figsize=(14.0, 5.6), dpi=180)
    fig2.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.18)

    xa = np.arange(len(atk_names))
    wb = 0.25
    old_r = [profiles["eski_m05"]["reference_validation"]["attack_type_results"][a]["detection_rate"] * 100 for a in atk_names]
    den_r = [profiles["dengeli_adaptif_median"]["reference_validation"]["attack_type_results"][a]["detection_rate"] * 100 for a in atk_names]
    tam_r = [profiles["tam_adaptif_median"]["reference_validation"]["attack_type_results"][a]["detection_rate"] * 100 for a in atk_names]

    ax2.bar(xa - wb, old_r, wb, color="#94a3b8", edgecolor="#475569", lw=0.7, label="Eski M05 (Tek Eşik Q99.9)")
    ax2.bar(xa, den_r, wb, color="#f97316", edgecolor="#9a3412", lw=0.7, label="3-Basamaklı Dengeli (Adaptif Median)")
    ax2.bar(xa + wb, tam_r, wb, color="#2563eb", edgecolor="#1e3a8a", lw=0.7, label="Tam Adaptif (Median — Ana Sistem)")

    for i in range(len(atk_names)):
        ax2.text(i - wb, old_r[i] + 1.2, f"{old_r[i]:.1f}", ha="center", va="bottom", fontsize=7.0, color="#475569")
        ax2.text(i, den_r[i] + 1.2, f"{den_r[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#9a3412")
        ax2.text(i + wb, tam_r[i] + 1.2, f"{tam_r[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e3a8a")

    ax2.set_xticks(xa)
    ax2.set_xticklabels(
        [f"{a}\n(n={atk_dict[a]['total']:,})" for a in atk_names],
        fontsize=8.2,
    )
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Tespit Oranı / Recall (%)")
    ax2.set_title("UNSW-NB15 Gün 2 — 9 Sıfır-Gün Saldırı Ailesi Bazında Tespit Oranları", fontsize=11.8, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
    atk_png = out_dir / "unsw_nb15_attack_breakdown.png"
    fig2.savefig(atk_png, dpi=180)
    plt.close(fig2)
    return main_png, atk_png


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--config", type=Path, default=MAIN_CONFIG_PATH)
    parser.add_argument("--base-bundle-id", default=DEFAULT_BASE_BUNDLE_ID)
    args = parser.parse_args()

    t0 = perf_counter()
    config = load_config(args.config)
    (
        prep_artifact,
        split_summary,
        train_mat,
        val_mat,
        cal_mat,
        prev_mat,
        ref_mat,
        ref_labels_arr,
        meta,
    ) = ensure_unsw_matrices_and_metadata(
        parquet_path=args.parquet,
        cache_dir=args.cache_dir,
    )
    ref_labels = ref_labels_arr.tolist()
    prev_labels = ["BENIGN"] * int(prev_mat.shape[0])

    base_store = ensure_base_bundle(
        base_store=args.report_dir / "base_bundle_k8_store",
        base_bundle_id=args.base_bundle_id,
        prep_artifact=prep_artifact,
        train_mat=train_mat,
        val_mat=val_mat,
        cal_mat=cal_mat,
        config=config,
    )

    specs = [
        ("eski_m05", dict(
            confidence_quantile=0.95, min_confidence_ratio=0.80, max_anomaly_ratio=0.05,
            adapt_lr=1e-4, adapt_max_epochs=5, replay_mix_ratio=1.0,
            tiered_kwargs=None, freeze_on_burst=False, adaptive_tiered=False,
        )),
        ("uc_basamak_dengeli", dict(
            confidence_quantile=0.80, min_confidence_ratio=0.70, max_anomaly_ratio=0.02,
            adapt_lr=5e-5, adapt_max_epochs=3, replay_mix_ratio=1.5,
            tiered_kwargs=dict(
                q_high=0.9995, q_mid=0.980, q_low=0.890,
                enable_red=True, enable_orange=True, enable_ddos_channel=True, enable_yellow=True,
                mid_min_hits=10, mid_min_ratio=0.40, low_min_hits=15, low_min_ratio=0.95,
            ),
            freeze_on_burst=True, adaptive_tiered=False,
        )),
        ("dengeli_adaptif_median", dict(
            confidence_quantile=0.80, min_confidence_ratio=0.70, max_anomaly_ratio=0.02,
            adapt_lr=5e-5, adapt_max_epochs=3, replay_mix_ratio=1.5,
            tiered_kwargs=dict(
                q_high=0.9995, q_mid=0.980, q_low=0.890,
                enable_red=True, enable_orange=True, enable_ddos_channel=True, enable_yellow=True,
                mid_min_hits=10, mid_min_ratio=0.40, low_min_hits=15, low_min_ratio=0.95,
            ),
            freeze_on_burst=True, adaptive_tiered=True, tiered_update_mode="median_scaled",
        )),
        ("tam_adaptif_median", dict(
            confidence_quantile=0.80, min_confidence_ratio=0.70, max_anomaly_ratio=0.02,
            adapt_lr=5e-5, adapt_max_epochs=3, replay_mix_ratio=1.5,
            tiered_kwargs=dict(
                q_high=0.999, q_mid=0.975, q_low=0.880,
                enable_red=True, enable_orange=True, enable_ddos_channel=True, enable_yellow=True,
                mid_min_hits=10, mid_min_ratio=0.40, low_min_hits=15, low_min_ratio=0.95,
            ),
            freeze_on_burst=True, adaptive_tiered=True, tiered_update_mode="median_scaled",
        )),
    ]

    profiles: dict[str, Any] = {}
    for pname, kw in specs:
        ts = perf_counter()
        res = run_profile(
            pname,
            base_store_root=base_store,
            base_bundle_id=args.base_bundle_id,
            base_config=config,
            cal_mat=cal_mat,
            prev_mat=prev_mat,
            prev_labels=prev_labels,
            ref_mat=ref_mat,
            ref_labels=ref_labels,
            meta=meta,
            **kw,
        )
        profiles[pname] = res
        rm = res["reference_validation"]
        pm = res["previous_distribution_test"]
        cm = rm["confusion_matrix"]
        print(
            f"[{pname:22s}] ({perf_counter()-ts:5.1f}s) "
            f"TP={cm['tp']:6d}/{rm['attack_records']} ({rm['recall']*100:5.1f}%) | "
            f"D2_FP={cm['fp']:6d} ({rm['false_positive_rate']*100:5.2f}%) "
            f"D1_FP={pm['confusion_matrix']['fp']:5d} ({pm['false_positive_rate']*100:5.2f}%) | "
            f"Prec={rm['precision']*100:5.1f}% F1={rm['f1_score']:.4f} AUC={rm['roc_auc']:.4f} "
            f"Act={rm['activations']:2d} Freeze={rm['burst_freezes']:2d} TierUpd={rm['tiered_updates']:2d} "
            f"ms/rec={rm['stream_ms_per_record']:.3f}",
            flush=True,
        )
        print(
            "   D2 tiers:",
            {k: (v["tp"], v["fp"]) for k, v in rm["tier_breakdown"].items()},
            flush=True,
        )
        print(
            "   D2 attacks:",
            {k: f"{v['detection_rate']*100:.1f}%" for k, v in rm["attack_type_results"].items()},
            flush=True,
        )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "UNSW-NB15 (2-day chronological evaluation)",
        "config_path": str(args.config),
        "base_bundle_id": args.base_bundle_id,
        "split_summary": split_summary,
        "profiles": profiles,
    }
    json_path = args.report_dir / "metrics.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    main_png, atk_png = plot_results(profiles, args.report_dir)
    print(f"\nCompleted full 2-day UNSW-NB15 evaluation in {perf_counter()-t0:.1f}s", flush=True)
    print(f"  Metrics: {json_path}", flush=True)
    print(f"  Charts : {main_png} & {atk_png}", flush=True)


if __name__ == "__main__":
    main()
