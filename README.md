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

# Train initial static Autoencoder, calibrate threshold, and activate bundle
python -m scripts.train_static_prototype

# Run tests
pytest
```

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
