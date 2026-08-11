from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(y_true, probability, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probability, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.minimum(np.digitize(p, edges[1:-1], right=True), n_bins - 1)
    total = len(y)
    ece = 0.0
    for i in range(n_bins):
        mask = ids == i
        if mask.any():
            ece += mask.mean() * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def select_f1_threshold(y_true, probability, grid: Iterable[float] | None = None) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    candidates = np.asarray(list(grid) if grid is not None else np.linspace(0.01, 0.99, 99))
    scores = np.array([f1_score(y, p >= t, zero_division=0) for t in candidates])
    best = np.flatnonzero(scores == scores.max())
    # Deterministic tie-break: closest to 0.5, then lower threshold.
    order = np.lexsort((candidates[best], np.abs(candidates[best] - 0.5)))
    return float(candidates[best[order[0]]])


def classification_metrics(y_true, probability, threshold: float, ece_bins: int = 10) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probability, dtype=float), 0.0, 1.0)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if tn + fp else 0.0
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    return {
        "auc_roc": float(roc_auc_score(y, p)),
        "auc_pr": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(specificity),
        "g_mean": float(math.sqrt(max(0.0, sensitivity * specificity))),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p, ece_bins),
        "threshold": float(threshold),
        "n": int(len(y)),
        "positives": int(y.sum()),
    }

