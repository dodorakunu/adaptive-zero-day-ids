# Experiments Directory

This directory separates **experimental configurations, ablation runners, and curated summary reports** from core production modules (`src/`) and operational CLIs (`scripts/`).

## Directory Policy

- `experiments/configs/` — Version-controlled experiment configuration snapshots.
- `experiments/runners/` — Standalone ablation and comparative experiment scripts.
- `experiments/reports/` — Lightweight, reproducible outputs tracked in git (`metrics.json`, ablation tables, Markdown summaries, and key PNG figures).
- `results/` *(gitignored)* — Heavy raw outputs (`*_scores.csv.gz`, intermediate plots).
- `artifacts/` *(gitignored)* — Trained model weights (`weights.npz`), preprocessing dumps, and bundle directories.

> **SDD 9.1 Data Leakage Policy:** All static and pre-adaptation experiments in this folder strictly use `normal_training`, `normal_validation`, `normal_calibration`, `previous_distribution_test`, and `reference_validation`. The `adaptation_stream` and `final_test` splits remain sealed until Phase 2/3 adaptation and final evaluation.

---

## Experiment Index

| Experiment | Feature Profile & Transform | Architecture | Salı ROC-AUC | Salı PR-AUC | Pzt FPR (`Q99.9`) | Salı FPR (`Q99.9`) | Salı Recall (`Q99.9`) | Salı F1 (`Q99.9`) | Report |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Phase 1 Baseline (`E0`) | `baseline`, `identity` | `12 → 64-32 → 8` | `0.5943` | — | `%0.10` | `%0.23` | `%0.00` | `0.0000` | [phase1_static_report.md](../results/phase1_static_evaluation/phase1_static_report.md) |
| Phase 1 `W3` (pre-ablation) | 10 base + 10 window, `log1p` | `22 → 32-16 → 3` | `0.9779` | `0.5758` | `%0.05` | `%0.31` | `%24.70` | `0.3674` | [phase1_static_report.md](../results/phase1_static_evaluation/phase1_static_report.md) |
| `E6` (`k=8` default) | `connection_history_v1`, `log1p` | `18 → 64-32 → 8` | `0.9650` | `0.4990` | `%0.06` | `%0.20` | `%6.67` | `0.1182` | [E6 Report](reports/e6_connection_history/report.md) |
| `E6` (`k=4` bottleneck) | `connection_history_v1`, `log1p` | `18 → 64-32 → 4` | `0.9644` | `0.5045` | `%0.09` | `%0.16` | `%23.43` | `0.3645` | [E6 Report](reports/e6_connection_history/report.md) |
| `E6` (`k=3` bottleneck) | `connection_history_v1`, `log1p` | `18 → 64-32 → 3` | `0.9534` | `0.4812` | `%0.12` | `%0.31` | `%29.74` | `0.4270` | [E6 Report](reports/e6_connection_history/report.md) |
| `E6` (`k=2` + `Q99.5`) | `connection_history_v1`, `log1p` | `18 → 64-32 → 2` | `0.9636` | `0.4815` | `%0.14` *(Q99.9)* | `%0.66` *(Q99.5)* | `%49.54` *(Q99.5)* | `0.5823` *(Q99.5)* | [E6 Report](reports/e6_connection_history/report.md) |
| `M05` Hardened (`recalibrated`) | `connection_history_v1`, `log1p` | `18 → 64-32 → 8` | `0.9337` | `0.4061` | `%0.11` | `%0.42` | `%6.96` | `0.1159` | [M05 Report](reports/m05_model_adaptation/report.md) |
| `M05` Hardened (`fixed_carryover`) | `connection_history_v1`, `log1p` | `18 → 64-32 → 8` | `0.9266` | `0.4209` | `%0.07` | `%0.18` | `%5.15` | `0.0929` | [M05 Report](reports/m05_model_adaptation/report.md) |
| `M05` Frozen (`Q99.5`, `recalibrated`) | `connection_history_v1`, `log1p` | `18 → 64-32 → 8` | `0.9498` | `0.4662` | `%0.70` | `%1.22` | `%54.49` | `0.5658` | [M05 Report](reports/m05_model_adaptation/report.md) |
| `M05` 3-Basamaklı Tam (`Q80` + `Q99.9/Q97.5/Q88`) | `connection_history_v1`, `log1p` | `18 → 64-32 → 8` | **`0.9618`** | `0.4560` | `%0.38` | `%0.72` | **`%98.65`** | `0.8922` | [M05 Tiered Report](reports/m05_tiered_confirmation/report.md) |
| `M05` 3-Basamaklı Dengeli (`Q80` + `Q99.95/Q98/Q89`) | `connection_history_v1`, `log1p` | `18 → 64-32 → 8` | **`0.9618`** | `0.4560` | `%0.26` | `%0.57` | **`%96.92`** | `0.9027` | [M05 Tiered Report](reports/m05_tiered_confirmation/report.md) |
| **Ana Sistem: Tam — Adaptif (Median)** | `connection_history_v1`, `log1p` | `18 → 64-32 → 8` | `0.9618` | `0.4560` | `%0.41` | `%0.84` | **`%99.09`** | `0.8792` | [Adaptive Tiered Report](reports/adaptive_tiered_thresholds/report.md) |
| **Dengeli — Adaptif (Median)** | `connection_history_v1`, `log1p` | `18 → 64-32 → 8` | `0.9618` | `0.4560` | `%0.31` | `%0.62` | `%98.86` | `0.9056` | [Adaptive Tiered Report](reports/adaptive_tiered_thresholds/report.md) |
| **2. Yöntem (`4c`): Per-Proto + SPOT + Mahal** | `connection_history_v1`, `log1p` | `18 → 64-32 → 8` + Latent Mahal | **`0.9668`** | — | **`%0.19`** | **`%0.46`** | `%97.58` | **`0.9207`** | [FPR Reduction Study](reports/fpr_reduction_study/report.md) |
