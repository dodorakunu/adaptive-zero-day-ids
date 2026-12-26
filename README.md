# Adaptive Zero-Day Intrusion Detection System

## Overview

This project aims to develop an adaptive autoencoder-based Intrusion Detection System (IDS) for detecting previously unseen network attacks. The proposed system integrates concept drift detection, adaptive model updates, dynamic anomaly thresholds, and explainable artificial intelligence (XAI) within a unified architecture.

## Project Objectives

- Detect previously unseen attacks using reconstruction-based anomaly detection.
- Monitor changes in network traffic distributions using ADWIN.
- Adapt the autoencoder to evolving network conditions.
- Reduce false positive rates through adaptive thresholding.
- Explain anomaly scores using Integrated Gradients.
- Support real-time and offline network traffic analysis.
- Evaluate detection performance, processing latency, and computational efficiency.

## Technology Stack

- Python 3.13
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- River (ADWIN)
- Streamlit
- SQLite
- Matplotlib
- Psutil
- Pytest

## Installation

```bash
git clone https://github.com/dodorakunu/adaptive-zero-day-ids.git
cd adaptive-zero-day-ids

# Windows
py -3.13 -m venv .venv
source .venv/Scripts/activate

# Linux / macOS
# python3 -m venv .venv
# source .venv/bin/activate

python -m pip install -r requirements.lock
```

## Usage

Run scripts as modules from the repository root:

```bash
# Exploratory data analysis
python -m scripts.inspect_dataset

# Chronological, session-disjoint dataset split
python -m scripts.split_dataset

# Fit preprocessing parameters on normal training traffic
python -m scripts.fit_preprocessing

# Train initial Tam Adaptif (Median) Autoencoder bundle (connection_history_v1, log1p, Q80, 3-tier Q99.9/Q97.5/Q88)
python -m scripts.train_static_prototype

# Run unified adaptive IDS pipeline (M01-M08, M10) with active Tam Adaptif (Median) bundle
python -m scripts.run_adaptive_ids

# Launch M09 operator dashboard
streamlit run src/ui/streamlit_app.py

# Run tests
pytest
```

## Active Main System Profile (`Tam — Adaptif (Median)`)

- **Config:** `config/tam_adaptif.json` (active bundle: `bundle-tam-adaptif-median`)
- **Features & Model:** `connection_history_v1` (18 features, `log1p`), Symmetric Autoencoder (`18 → 64 → 32 → 8`)
- **3-Tier Causal Alarm Confirmation:** Red (`Q99.9`, single-flow), Orange (`Q97.5`, source/DDoS burst), Yellow (`Q88.0`, dense burst)
- **Adaptive Tiered Thresholds:** Median-scaled per-tier EMA (`alpha`: `0.12 / 0.20 / 0.12`, asymmetric safety bounds, anti-forgetting anchor envelope, burst freeze anti-poisoning lock, atomic bundle rollback)

## Project Status

Under active development. This system is a research-oriented intrusion detection prototype, not a production-ready intrusion prevention system.

## Authors

- Feyza Sapan
- Yiğit Ünal

## Academic Information

Gazi University  
Faculty of Engineering  
Department of Computer Engineering  
Graduation Project — 2026–2027
