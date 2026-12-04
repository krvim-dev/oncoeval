"""Split conformal prediction for multiple-choice answers.

Clinical reading: the model returns a *set* of options guaranteed (under
exchangeability) to contain the correct answer with probability >= 1 - alpha.
A singleton set means "answer"; a larger set means "refer to a human".

Score functions return an (n, K) non-conformity matrix S; a label j enters the
prediction set for item i when S[i, j] <= qhat.

  LAC  (Sadinle et al., 2019):  S = 1 - p_j
  APS  (Romano et al., 2020):   S = total mass of labels at least as likely as j
                                (non-randomised, hence slightly conservative)

Mondrian (group-conditional) calibration computes a separate qhat per group,
e.g. per exam subject, to target coverage within each group.
"""

from __future__ import annotations

import math

import numpy as np


def lac_scores(P: np.ndarray) -> np.ndarray:
    return 1.0 - P


def aps_scores(P: np.ndarray) -> np.ndarray:
    # S[i, j] = sum_k P[i, k] * [P[i, k] >= P[i, j]]
    return np.einsum("ik,ijk->ij", P, (P[:, None, :] >= P[:, :, None]).astype(float))


SCORE_FNS = {"lac": lac_scores, "aps": aps_scores}


def conformal_quantile(cal_scores: np.ndarray, alpha: float) -> float:
    n = len(cal_scores)
    level = math.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:
        return float("inf")
    return float(np.quantile(cal_scores, level, method="higher"))


def _evaluate_sets(sets: np.ndarray, y: np.ndarray, P: np.ndarray) -> dict:
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    single = size == 1
    return {
        "coverage": float(covered.mean()),
        "mean_set_size": float(size.mean()),
        "singleton_rate": float(single.mean()),
        "empty_rate": float((size == 0).mean()),
        # accuracy when the model answers alone (set of size 1)
        "singleton_accuracy": float(covered[single].mean()) if single.any() else float("nan"),
    }


def split_conformal(
    P: np.ndarray,
    y: np.ndarray,
    alpha: float,
    score: str = "lac",
    cal_frac: float = 0.5,
    groups: np.ndarray | None = None,
    seed: int = 0,
) -> dict:
    """One random calibration/test split. If `groups` is given, use Mondrian qhat."""
    rng = np.random.default_rng(seed)
    n = len(y)
    perm = rng.permutation(n)
    n_cal = int(round(cal_frac * n))
    cal, test = perm[:n_cal], perm[n_cal:]
    S = SCORE_FNS[score](P)
    cal_scores = S[cal, y[cal]]

    if groups is None:
        qhat = np.full(len(test), conformal_quantile(cal_scores, alpha))
    else:
        global_q = conformal_quantile(cal_scores, alpha)
        qhat = np.empty(len(test))
        for g in np.unique(groups[test]):
            gm_cal = groups[cal] == g
            q = conformal_quantile(cal_scores[gm_cal], alpha) if gm_cal.any() else global_q
            qhat[groups[test] == g] = q

    sets = S[test] <= qhat[:, None]
    res = _evaluate_sets(sets, y[test], P[test])
    res["_test_idx"] = test
    res["_sets"] = sets
    return res


def repeated_conformal(
    P: np.ndarray,
    y: np.ndarray,
    alpha: float,
    score: str = "lac",
    n_splits: int = 200,
    cal_frac: float = 0.5,
    groups: np.ndarray | None = None,
    report_groups: np.ndarray | None = None,
    seed: int = 0,
) -> dict:
    """Average over many random splits; optionally report coverage per group."""
    keys = ["coverage", "mean_set_size", "singleton_rate", "empty_rate", "singleton_accuracy"]
    acc: dict[str, list[float]] = {k: [] for k in keys}
    group_cov: dict[str, list[float]] = {}
    for s in range(n_splits):
        r = split_conformal(P, y, alpha, score, cal_frac, groups, seed + s)
        for k in keys:
            acc[k].append(r[k])
        if report_groups is not None:
            test, sets = r["_test_idx"], r["_sets"]
            cov = sets[np.arange(len(test)), y[test]]
            for g in np.unique(report_groups[test]):
                m = report_groups[test] == g
                group_cov.setdefault(str(g), []).append(float(cov[m].mean()))
    out = {"alpha": alpha, "score": score, "n_splits": n_splits, "mondrian": groups is not None}
    for k in keys:
        v = np.array(acc[k], dtype=float)
        out[k] = float(np.nanmean(v))
        out[k + "_sd"] = float(np.nanstd(v))
    if report_groups is not None:
        out["group_coverage"] = {g: float(np.mean(v)) for g, v in sorted(group_cov.items())}
    return out
