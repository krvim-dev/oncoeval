"""Discrimination, calibration and selective-prediction metrics.

All functions take P: (n, K) probability matrix and y: (n,) integer labels.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def accuracy(P: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(P.argmax(1) == y))


def brier(P: np.ndarray, y: np.ndarray) -> float:
    """Multiclass Brier score (sum over classes, mean over items). Range [0, 2]."""
    onehot = np.eye(P.shape[1])[y]
    return float(np.mean(np.sum((P - onehot) ** 2, axis=1)))


def nll(P: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], eps, 1.0))))


def reliability_bins(P: np.ndarray, y: np.ndarray, n_bins: int = 10):
    """Top-label reliability: per equal-width bin, (mean confidence, accuracy, count)."""
    conf = P.max(1)
    correct = (P.argmax(1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out.append((float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
        else:
            out.append((float("nan"), float("nan"), 0))
    return out


def ece(P: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Top-label expected calibration error with equal-width bins."""
    n = len(y)
    return float(
        sum(cnt / n * abs(c - a) for c, a, cnt in reliability_bins(P, y, n_bins) if cnt > 0)
    )


def risk_coverage(P: np.ndarray, y: np.ndarray):
    """Selective prediction: answer only the most confident items first.

    Returns (coverage, risk) arrays, where risk = error rate among answered items.
    """
    order = np.argsort(-P.max(1), kind="stable")
    errors = (P.argmax(1) != y)[order].astype(float)
    k = np.arange(1, len(y) + 1)
    return k / len(y), np.cumsum(errors) / k


def aurc(P: np.ndarray, y: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    _, risk = risk_coverage(P, y)
    return float(np.mean(risk))


def bootstrap_ci(
    fn: Callable[[np.ndarray, np.ndarray], float],
    P: np.ndarray,
    y: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile bootstrap CI (items resampled with replacement)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        stats[b] = fn(P[i], y[i])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return fn(P, y), float(lo), float(hi)
