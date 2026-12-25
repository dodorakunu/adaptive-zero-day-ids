"""Evaluate the 3-tier ("traffic-light") causal alarm confirmer + hardened Q80 M05 end-to-end.

Strictly SDD 9.1 compliant: evaluates ONLY on unsealed splits
(`previous_distribution_test` 105,734 BENIGN and `reference_validation` 445,892 records).
`adaptation_stream` and `final_test` remain strictly sealed.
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

from experiments.runners.evaluate_model_adaptation import (
    _clone_store_dir,
    compute_stream_metrics,
)
from src.adaptation.validator import ValidationPolicy
from src.application.adaptive_model_pipeline import AdaptiveModelPipeline
from src.config_loader import DEFAULT_CONFIG_PATH, load_config
from src.registry.bundle_store import BundleStore
from src.threshold.alarm_confirmation import (
    CausalTieredAlarmConfirmer,
    TieredConfirmationConfig,
)
from src.threshold.calibrator import calibrate_initial_threshold

DEFAULT_BASE_STORE = Path("artifacts/experiments/base_bundle_k8_store")
DEFAULT_BASE_BUNDLE_ID = "bundle-e6-connection-history-log1p"
DEFAULT_MATRICES = Path("artifacts/experiments/m05_e6_conn_hist_log1p_matrices.npz")
DEFAULT_METADATA = Path("artifacts/experiments/m05_eval_metadata.npz")
DEFAULT_OUT_DIR = Path("results/threshold_evaluation/m05_tiered_evaluation")


def _tier_breakdown(
    tiers: np.ndarray,
    labels: np.ndarray,
) -> dict[str, dict[str, int]]:
    is_atk = labels != "BENIGN"
    is_norm = ~is_atk
    is_ftp = labels == "FTP-PATATOR"
    is_ssh = labels == "SSH-PATATOR"
    out: dict[str, dict[str, int]] = {}
    for t in ("red", "orange", "orange_ddos", "yellow", "normal"):
        mask = tiers == t
        out[t] = {
            "total": int(np.count_nonzero(mask)),
            "tp": int(np.count_nonzero(mask & is_atk)),
            "ftp_tp": int(np.count_nonzero(mask & is_ftp)),
            "ssh_tp": int(np.count_nonzero(mask & is_ssh)),
            "fp": int(np.count_nonzero(mask & is_norm)),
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
        with TemporaryDirectory(prefix=f"tiered_{name}_{short}_") as tmp_dir:
            iso_store = _clone_store_dir(base_store_root, Path(tmp_dir) / "artifacts")
            loaded = iso_store.load_bundle(base_bundle_id, device=str(cfg["device"]))
            cal_scores = loaded.scorer.score_batch(cal_mat, batch_size=1024)

            if confidence_quantile != 0.95:
                thr_meta = calibrate_initial_threshold(
                    cal_scores,
                    model_id=loaded.bundle.model_id,
                    quantile=0.999,
                    confidence_quantile=confidence_quantile,
                    valid_from_seq=0,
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
            if tiered_kwargs is not None:
                t_cfg = TieredConfirmationConfig.from_calibration_scores(cal_scores, **tiered_kwargs)
                confirmer = CausalTieredAlarmConfirmer(t_cfg)

            pipeline = AdaptiveModelPipeline(
                loaded_bundle=loaded,
                bundle_store=iso_store,
                config=cfg,
                run_id=f"run-{name}-{short}",
                policy=policy,
                threshold_mode="recalibrated",
                confidence_quantile=confidence_quantile,
                replay_mix_ratio=replay_mix_ratio,
                alarm_confirmer=confirmer,
                freeze_adaptation_on_confirmed_burst=freeze_on_burst,
                min_burst_alarms_to_freeze=1,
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
            m["activations"] = pipeline.total_activations
            m["rejections"] = pipeline.total_rejections
            m["cooldown_skips"] = pipeline.total_cooldown_skips
            m["burst_freezes"] = pipeline.total_burst_freezes
            m["stream_ms_per_record"] = stream["total_seconds"] * 1000.0 / len(labels)
            m["tier_breakdown"] = _tier_breakdown(stream["alarm_tiers"], np.asarray(labels))
            if confirmer is not None:
                m["tiered_thresholds"] = confirmer.summary()["thresholds"]
            if split_name == "reference_validation":
                post_prev = pipeline.active_loaded.scorer.score_batch(prev_mat, batch_size=1024)
                m["post_adaptation_pzt_fpr"] = float(
                    (post_prev > pipeline.active_loaded.decider.threshold).mean()
                )
                lbl_arr = np.asarray(labels)
                m["ftp_collapsed_le_002"] = int(
                    np.count_nonzero(stream["scores"][lbl_arr == "FTP-PATATOR"] <= 0.002)
                )
            split_out[split_name] = m
    return split_out


def plot_results(profiles: dict[str, Any], out_path: Path) -> None:
    names = list(profiles.keys())
    display = {
        "eski_m05": "Eski M05\n(Tek Eşik)",
        "iki_basamak_kt": "2 Basamaklı\n(Kır + Tur)",
        "uc_basamak_tam": "3 Basamaklı\n(Kır+Tur+Sarı)",
        "uc_basamak_dengeli": "3 Basamaklı\n(Dengeli)",
    }

    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "legend.fontsize": 7.6,
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfd",
    })
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 6.0), dpi=180)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.83, bottom=0.16, wspace=0.26)

    # Panel A: Detected Attacks vs False Alarms + F1
    ax = axes[0]
    x = np.arange(len(names))
    w = 0.36
    tps = [profiles[n]["reference_validation"]["confusion_matrix"]["tp"] for n in names]
    fps = [profiles[n]["reference_validation"]["confusion_matrix"]["fp"] for n in names]
    f1s = [profiles[n]["reference_validation"]["f1_score"] for n in names]

    ax.bar(x - w / 2, tps, w, color="#2563eb", edgecolor="#1e3a8a", lw=0.7, label="Yakalanan Saldırı (13.835 içinden)")
    ax.bar(x + w / 2, fps, w, color="#ef4444", edgecolor="#991b1b", lw=0.7, label="Salı Yanlış Alarm (432.057 içinden)")
    ax.axhline(13835, color="#1e3a8a", ls=":", lw=1.0, alpha=0.5)

    for i, (tp, fp, f1) in enumerate(zip(tps, fps, f1s)):
        ax.text(i - w / 2, tp + 220, f"{tp:,}\n(%{tp/13835*100:.1f})", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#1e3a8a")
        ax.text(i + w / 2, fp + 220, f"{fp:,}\n(%{fp/432057*100:.2f})", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#991b1b")
        ax.text(
            i, max(tp, fp) + 1650, f"F1 = {f1:.3f}",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold",
            color="#5b21b6" if f1 >= 0.85 else "#475569",
            bbox=dict(boxstyle="round,pad=0.2", fc="#f5f3ff" if f1 >= 0.85 else "#f1f5f9", ec="#c4b5fd" if f1 >= 0.85 else "#cbd5e1", lw=0.8),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([display.get(n, n) for n in names], fontsize=7.6)
    ax.set_ylim(0, 16800)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.set_ylabel("Kayıt Sayısı")
    ax.set_title("A) Eski M05 vs. Yeni 3-Basamaklı M05")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.3, framealpha=0.95)

    # Panel B: Per-Tier Breakdown for the 3-Basamaklı System (TP & FP by Traffic Light Color!)
    ax = axes[1]
    tb = profiles["uc_basamak_dengeli"]["reference_validation"]["tier_breakdown"]
    tiers_show = ["red", "orange", "orange_ddos", "yellow"]
    t_labels = ["Kırmızı\n(Tek Akış)", "Turuncu\n(Kaynak %40)", "Turuncu-DDoS\n(Hedef ≥3 IP)", "Sarı\n(Saf %95)"]
    t_colors = ["#dc2626", "#f97316", "#d97706", "#eab308"]
    t_tp = [tb[t]["tp"] for t in tiers_show]
    t_fp = [tb[t]["fp"] for t in tiers_show]

    xt = np.arange(len(tiers_show))
    ax.bar(xt - w / 2, t_tp, w, color=t_colors, edgecolor="#0f172a", lw=0.7, label="Katmanın Yakaladığı Saldırı (TP)")
    ax.bar(xt + w / 2, t_fp, w, color="#cbd5e1", edgecolor="#475569", lw=0.7, hatch="//", label="Katmanın Ürettiği Yanlış Alarm (FP)")

    for i, (tp_v, fp_v) in enumerate(zip(t_tp, t_fp)):
        ax.text(i - w / 2, tp_v + 180, f"{tp_v:,}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0f172a")
        ax.text(i + w / 2, fp_v + 180, f"{fp_v:,}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#475569")

    ax.set_xticks(xt)
    ax.set_xticklabels(t_labels, fontsize=7.7)
    ax.set_ylim(0, max(max(t_tp), max(t_fp)) * 1.25 + 600)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.set_ylabel("Kayıt Sayısı")
    ax.set_title("B) 3 Basamaklı Sistemde Hangi Işık Neyi Yakaladı?")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.95)

    # Panel C: Per-Attack Recall (FTP & SSH) + ROC-AUC & Pzt FPR
    ax = axes[2]
    ftp_r = [profiles[n]["reference_validation"]["attack_type_results"]["FTP-PATATOR"]["detection_rate"] * 100 for n in names]
    ssh_r = [profiles[n]["reference_validation"]["attack_type_results"]["SSH-PATATOR"]["detection_rate"] * 100 for n in names]
    aucs = [profiles[n]["reference_validation"]["roc_auc"] * 100 for n in names]

    w3 = 0.25
    ax.bar(x - w3, ftp_r, w3, color="#f97316", edgecolor="#9a3412", lw=0.7, label="FTP-Patator Yakalama (%)")
    ax.bar(x, ssh_r, w3, color="#22c55e", edgecolor="#15803d", lw=0.7, label="SSH-Patator Yakalama (%)")
    ax.bar(x + w3, aucs, w3, color="#3b82f6", edgecolor="#1d4ed8", lw=0.7, label="Salı ROC-AUC (%)")

    for i in range(len(names)):
        ax.text(i - w3, ftp_r[i] + 1.5, f"{ftp_r[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#9a3412")
        ax.text(i, ssh_r[i] + 1.5, f"{ssh_r[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#15803d")
        ax.text(i + w3, aucs[i] + 1.5, f"{aucs[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1d4ed8")
        pzt_fpr = profiles[names[i]]["previous_distribution_test"]["false_positive_rate"] * 100
        act = profiles[names[i]]["reference_validation"]["activations"]
        ax.text(
            i, 108.5, f"Pzt FPR: %{pzt_fpr:.2f}\nAkt: {act}",
            ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.16", fc="#f8fafc", ec="#cbd5e1", lw=0.7),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([display.get(n, n) for n in names], fontsize=7.6)
    ax.set_ylim(0, 125)
    ax.set_ylabel("Yüzde (%)")
    ax.set_title("C) Saldırı Bazlı Yakalama, ROC-AUC ve Pazartesi FPR")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.95)

    fig.suptitle(
        "Uygulanan 3-Basamaklı (Trafik Lambası) Alarm Sistemi + Zehirlenme Korumalı M05 — Canlı Uçtan Uca Test",
        fontsize=12.4, fontweight="bold", y=0.955, color="#0f172a",
    )
    fig.text(
        0.5, 0.888,
        "SDD 9.1 Kilitli Olmayan Veri: Pazartesi (105.734 BENIGN) & Salı (432.057 BENIGN, 7.938 FTP-Patator, 5.897 SSH-Patator) | adaptation_stream & final_test MÜHÜRLÜ",
        ha="center", fontsize=8.5, color="#475569",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-store", type=Path, default=DEFAULT_BASE_STORE)
    parser.add_argument("--base-bundle-id", default=DEFAULT_BASE_BUNDLE_ID)
    parser.add_argument("--matrices", type=Path, default=DEFAULT_MATRICES)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    t0 = perf_counter()
    config = load_config(args.config)
    mz = np.load(args.matrices, allow_pickle=False)
    cal_mat, prev_mat, ref_mat = mz["cal"], mz["prev"], mz["ref"]
    ref_labels = mz["ref_labels"].tolist()
    prev_labels = ["BENIGN"] * int(prev_mat.shape[0])

    meta_z = np.load(args.metadata, allow_pickle=False)
    meta = {
        sp: {k: meta_z[f"{sp}_{k}"] for k in ("avail_us", "src_ip", "dst_ip", "dst_port", "proto", "label")}
        for sp in ("prev", "ref")
    }
    assert np.array_equal(meta["ref"]["label"], mz["ref_labels"])

    specs = [
        ("eski_m05", dict(
            confidence_quantile=0.95, min_confidence_ratio=0.80, max_anomaly_ratio=0.05,
            adapt_lr=1e-4, adapt_max_epochs=5, replay_mix_ratio=1.0,
            tiered_kwargs=None, freeze_on_burst=False,
        )),
        ("iki_basamak_kt", dict(
            confidence_quantile=0.80, min_confidence_ratio=0.70, max_anomaly_ratio=0.02,
            adapt_lr=5e-5, adapt_max_epochs=3, replay_mix_ratio=1.5,
            tiered_kwargs=dict(
                q_high=0.999, q_mid=0.975, q_low=0.880,
                enable_red=True, enable_orange=True, enable_ddos_channel=True, enable_yellow=False,
                mid_min_hits=10, mid_min_ratio=0.40,
            ),
            freeze_on_burst=True,
        )),
        ("uc_basamak_tam", dict(
            confidence_quantile=0.80, min_confidence_ratio=0.70, max_anomaly_ratio=0.02,
            adapt_lr=5e-5, adapt_max_epochs=3, replay_mix_ratio=1.5,
            tiered_kwargs=dict(
                q_high=0.999, q_mid=0.975, q_low=0.880,
                enable_red=True, enable_orange=True, enable_ddos_channel=True, enable_yellow=True,
                mid_min_hits=10, mid_min_ratio=0.40, low_min_hits=15, low_min_ratio=0.95,
            ),
            freeze_on_burst=True,
        )),
        ("uc_basamak_dengeli", dict(
            confidence_quantile=0.80, min_confidence_ratio=0.70, max_anomaly_ratio=0.02,
            adapt_lr=5e-5, adapt_max_epochs=3, replay_mix_ratio=1.5,
            tiered_kwargs=dict(
                q_high=0.9995, q_mid=0.980, q_low=0.890,
                enable_red=True, enable_orange=True, enable_ddos_channel=True, enable_yellow=True,
                mid_min_hits=10, mid_min_ratio=0.40, low_min_hits=15, low_min_ratio=0.95,
            ),
            freeze_on_burst=True,
        )),
    ]

    profiles: dict[str, Any] = {}
    for pname, kw in specs:
        ts = perf_counter()
        res = run_profile(
            pname,
            base_store_root=args.base_store,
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
            f"[{pname:20s}] ({perf_counter()-ts:4.1f}s) "
            f"TP={cm['tp']:5d}/13835 ({rm['recall']*100:5.1f}%) "
            f"FTP={rm['attack_type_results']['FTP-PATATOR']['detected']:4d} "
            f"SSH={rm['attack_type_results']['SSH-PATATOR']['detected']:4d} | "
            f"SalFP={cm['fp']:5d} ({rm['false_positive_rate']*100:4.2f}%) "
            f"PztFP={pm['confusion_matrix']['fp']:4d} ({pm['false_positive_rate']*100:4.2f}%) | "
            f"Prec={rm['precision']*100:5.1f}% F1={rm['f1_score']:.4f} AUC={rm['roc_auc']:.4f} "
            f"Act={rm['activations']:2d} Freeze={rm['burst_freezes']:2d} FTP<=0.002={rm['ftp_collapsed_le_002']} "
            f"ms/rec={rm['stream_ms_per_record']:.3f}",
            flush=True,
        )
        print("   Salı katman dağılımı:", rm["tier_breakdown"], flush=True)
        print("   Pzt  katman dağılımı:", pm["tier_breakdown"], flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sdd_9_1_policy": "Only previous_distribution_test and reference_validation evaluated; adaptation_stream and final_test remain sealed.",
        "profiles": profiles,
    }
    json_path = args.output_dir / "tiered_m05_metrics.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    png_path = args.output_dir / "tiered_m05_results.png"
    plot_results(profiles, png_path)
    print(f"\nCompleted in {perf_counter()-t0:.1f}s -> {json_path} & {png_path}", flush=True)


if __name__ == "__main__":
    main()
