"""Performance evaluation for the static Autoencoder IDS."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    auc,
)


def evaluate_static_predictions(labels, scores, threshold):
    """Evaluate anomaly predictions against ground-truth labels."""

    labels = np.char.upper(
        np.char.strip(np.asarray(labels, dtype=str))
    )

    scores = np.asarray(scores, dtype=np.float64)
    threshold = float(threshold)

    # Input validation
    if labels.ndim != 1 or scores.ndim != 1:
        raise ValueError("Labels and scores must be one-dimensional")

    if len(labels) != len(scores):
        raise ValueError("Labels and scores must have equal length")

    if len(labels) == 0:
        raise ValueError("Evaluation data cannot be empty")

    if not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("Invalid anomaly scores")

    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid threshold")

    if np.isin(labels, ["", "UNKNOWN", "NONE", "NAN", "<NA>"]).any():
        raise ValueError("Missing or unknown ground-truth labels")

    # BENIGN = 0, Attack = 1
    y_true = (labels != "BENIGN").astype(int)

    # Fixed threshold decision
    y_pred = (scores > threshold).astype(int)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    has_attacks = bool(tp + fn)
    has_normal = bool(tn + fp)

    # Threshold-based metrics
    metrics = {
        "total_records": int(len(labels)),
        "normal_records": int(tn + fp),
        "attack_records": int(tp + fn),
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ) if has_attacks else None,
        "f1_score": float(
            f1_score(y_true, y_pred, zero_division=0)
        ) if has_attacks else None,
        "false_positive_rate": (
            float(fp / (fp + tn)) if has_normal else None
        ),
        "false_negative_rate": (
            float(fn / (fn + tp)) if has_attacks else None
        ),
        "roc_auc": None,
        "pr_auc": None,
        "average_precision": None,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }

    # Threshold-independent metrics
    if has_attacks and has_normal:
        precision, recall, _ = precision_recall_curve(
            y_true, scores
        )

        metrics["roc_auc"] = float(
            roc_auc_score(y_true, scores)
        )

        metrics["pr_auc"] = float(
            auc(recall, precision)
        )

        metrics["average_precision"] = float(
            average_precision_score(y_true, scores)
        )

    # Attack-type-specific detection rates
    attack_results = {}

    for attack_type in np.unique(labels):
        if attack_type == "BENIGN":
            continue

        mask = labels == attack_type
        total = int(mask.sum())
        detected = int(y_pred[mask].sum())

        attack_results[str(attack_type)] = {
            "total": total,
            "detected": detected,
            "missed": total - detected,
            "detection_rate": detected / total,
        }

    metrics["attack_type_results"] = attack_results

    return metrics