"""Stability of the answer-or-refer decision under option re-ordering.

Conformal coverage is a *marginal* guarantee over questions. It says nothing
about whether the SAME question gets the same decision when its options are
shown in a different order. If a model has position bias, the prediction set
(and so the answer-alone / refer decision) can flip with presentation. We
measure that directly:

  - qhat is calibrated once, on the calibration split, using the original
    order (shift 0), exactly as a deployment would do.
  - Each test question is then scored under every rotation; the prediction
    set is computed with the same qhat; probabilities are already mapped back
    to the original option indices by `score.score_records`.

Reported per (alpha, score):
  decision_flip_rate   share of test questions whose answer-alone status
                       (set size == 1) differs between rotations
  mean_pairwise_jaccard  mean Jaccard overlap of prediction sets across
                       rotations (1.0 = identical sets)
  coverage_by_rotation  empirical coverage under each rotation
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .conformal import SCORE_FNS, conformal_quantile


def _by_item_and_shift(rows: list[dict]) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        out[r["id"]][r["shift"]] = r
    return out


def rotation_stability(
    rows: list[dict],
    alpha: float,
    score: str = "lac",
    cal_frac: float = 0.5,
    n_splits: int = 100,
    seed: int = 0,
) -> dict:
    items = _by_item_and_shift(rows)
    shifts = sorted({r["shift"] for r in rows})
    ids = [k for k, v in items.items() if len(v) == len(shifts)]
    if len(shifts) < 2 or len(ids) < 10:
        return {"available": False, "n_rotations": len(shifts), "n_items": len(ids)}

    # P[shift] : (n, K) probabilities mapped to ORIGINAL option order
    y = np.array([items[k][0]["answer_idx"] for k in ids], dtype=int)
    P = {s: np.array([items[k][s]["probs"] for k in ids], dtype=float) for s in shifts}
    P = {s: p / p.sum(1, keepdims=True) for s, p in P.items()}
    S = {s: SCORE_FNS[score](p) for s, p in P.items()}

    rng = np.random.default_rng(seed)
    n = len(ids)
    n_cal = int(round(cal_frac * n))
    flips, jaccards, cov = [], [], defaultdict(list)
    for _ in range(n_splits):
        perm = rng.permutation(n)
        cal, test = perm[:n_cal], perm[n_cal:]
        qhat = conformal_quantile(S[0][cal, y[cal]], alpha)
        sets = {s: S[s][test] <= qhat for s in shifts}
        sizes = np.stack([sets[s].sum(1) for s in shifts], axis=1)  # (n_test, R)
        single = sizes == 1
        flips.append(float(np.mean(single.min(1) != single.max(1))))
        # pairwise Jaccard across rotations
        jac = []
        for i, a in enumerate(shifts):
            for b in shifts[i + 1:]:
                inter = (sets[a] & sets[b]).sum(1)
                union = (sets[a] | sets[b]).sum(1)
                jac.append(np.where(union > 0, inter / np.maximum(union, 1), 1.0))
        jaccards.append(float(np.mean(jac)))
        for s in shifts:
            cov[s].append(float(sets[s][np.arange(len(test)), y[test]].mean()))

    return {
        "available": True,
        "alpha": alpha,
        "score": score,
        "n_rotations": len(shifts),
        "n_items": n,
        "n_splits": n_splits,
        "decision_flip_rate": float(np.mean(flips)),
        "decision_flip_rate_sd": float(np.std(flips)),
        "mean_pairwise_jaccard": float(np.mean(jaccards)),
        "coverage_by_rotation": {int(s): float(np.mean(v)) for s, v in cov.items()},
    }
