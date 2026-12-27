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

## How to Run Experiments

Run all commands from the repository root after generating splits (`python -m scripts.split_dataset`):

```powershell
# Method 2: False Positive Reduction Study (Per-Protocol + SPOT/DSPOT + Latent Mahalanobis — 4c)
python -m experiments.runners.evaluate_fpr_reduction_methods

# Main System: 3-Tier Causal Alarm Confirmation + Adaptive Median Thresholds + M05
python -m experiments.runners.evaluate_tiered_m05

# M05 Adaptive Model Update Comparison (static vs recalibrated vs fixed_carryover)
python -m experiments.runners.evaluate_model_adaptation

# Autoencoder Bottleneck Ablation Study (k=8, 4, 3, 2)
python -m experiments.runners.run_bottleneck_ablation

# Optional: Independent 2-Day UNSW-NB15 Generalization Benchmark
python -m experiments.runners.download_unsw_nb15
python -m experiments.runners.evaluate_unsw_nb15_2days
```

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

---

## Independent Dataset Experiment: UNSW-NB15 (2-Day Generalization)

Zero-shot hyperparameter transfer of the exact CICIDS2017 architecture (`18 → 64-32 → 8`, `connection_history_v1`, `log1p`) onto the independent 2-day **UNSW-NB15** flow dataset (`2,059,415` total flows; Day 1 clean `168,594` test + Day 2 `1,036,218` stream containing `85,365` attacks across **9 zero-day attack families** after a 27-day drift gap):

| UNSW-NB15 Profile | Architecture | Gün 2 ROC-AUC | Gün 2 PR-AUC | Gün 1 Temiz FPR | Gün 2 FPR | Gün 2 Recall (`85.365`) | Gün 2 F1 | Report |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Eski M05` (`Q99.9` tek eşik) | `18 → 64-32 → 8` | `0.9499` | `0.4783` | `%0.06` | `%5.41` | `%54.8` | `0.5093` | [UNSW-NB15 Report](reports/unsw_nb15_2days/report.md) |
| `3 Basamaklı Dengeli (Sabit)` | `18 → 64-32 → 8` | **`0.9530`** | **`0.4859`** | `%0.63` | `%6.28` | `%85.5` | `0.6692` | [UNSW-NB15 Report](reports/unsw_nb15_2days/report.md) |
| `3 Basamaklı Dengeli (Adaptif Median)` | `18 → 64-32 → 8` | **`0.9530`** | **`0.4859`** | **`%0.23`** | `%6.28` | `%85.5` | `0.6692` | [UNSW-NB15 Report](reports/unsw_nb15_2days/report.md) |
| **Tam Adaptif (Median — Ana Sistem)** | `18 → 64-32 → 8` | **`0.9530`** | **`0.4859`** | `%0.42` | `%6.35` | **`%88.5`** (`75.572`) | **`0.6830`** | [UNSW-NB15 Report](reports/unsw_nb15_2days/report.md) |
