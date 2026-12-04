"""Decision-curve analysis (DCA) for answer-or-refer policies.

DCA (Vickers & Elkin, 2006) is standard in clinical prediction modelling but
rarely applied to LLM selective prediction. We map it as follows:

  "treat"      = let the model answer on its own (no human review)
  "not treat"  = refer the question to a clinician
  true positive = answered alone AND correct
  false positive = answered alone AND wrong
  p_t = threshold probability: the minimum P(correct) at which a service is
        willing to let the model answer unsupervised. It encodes the harm
        ratio: p_t / (1 - p_t) = (harm of an unsupervised wrong answer) /
        (cost of an unnecessary referral).

  Net benefit(policy, p_t) = TP/N - FP/N * p_t / (1 - p_t)

Reference policies: "answer all" (TP = all correct, FP = all wrong) and
"refer all" (net benefit 0). A policy is only worth using at p_t if its net
benefit exceeds both. Reporting this across a range of p_t replaces a single
arbitrary confidence cut-off with a curve the clinical team can read.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def net_benefit(answered: np.ndarray, correct: np.ndarray, p_t: float) -> float:
    """answered, correct: boolean arrays over N questions."""
    n = len(answered)
    if n == 0 or not (0.0 < p_t < 1.0):
        raise ValueError("need N > 0 and 0 < p_t < 1")
    tp = float(np.sum(answered & correct))
    fp = float(np.sum(answered & ~correct))
    return tp / n - (fp / n) * (p_t / (1.0 - p_t))


def confidence_policy(P: np.ndarray, y: np.ndarray, p_t: float) -> tuple[np.ndarray, np.ndarray]:
    """Answer alone when the model's top confidence >= p_t (the natural rule
    when confidence is calibrated). Returns (answered, correct)."""
    conf = P.max(1)
    return conf >= p_t, P.argmax(1) == y


def fixed_coverage_policy(P: np.ndarray, y: np.ndarray, coverage: float) -> tuple[np.ndarray, np.ndarray]:
    """Answer the most confident `coverage` fraction of questions."""
    conf = P.max(1)
    k = int(round(coverage * len(y)))
    order = np.argsort(-conf, kind="stable")
    answered = np.zeros(len(y), dtype=bool)
    answered[order[:k]] = True
    return answered, P.argmax(1) == y


Policy = Callable[[float], tuple[np.ndarray, np.ndarray]]


def decision_curve(
    P: np.ndarray,
    y: np.ndarray,
    thresholds: Sequence[float] = tuple(np.round(np.arange(0.50, 0.99, 0.02), 3)),
    extra_policies: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict:
    """Net benefit of several policies across threshold probabilities.

    extra_policies: name -> (answered, correct) for policies whose decision
    does not depend on p_t (e.g. conformal singleton sets at a fixed alpha).
    """
    correct_all = P.argmax(1) == y
    rows = []
    for p_t in thresholds:
        row = {
            "p_t": float(p_t),
            "answer_all": net_benefit(np.ones(len(y), bool), correct_all, p_t),
            "refer_all": 0.0,
            "confidence>=p_t": net_benefit(*confidence_policy(P, y, p_t), p_t),
        }
        for name, (ans, cor) in (extra_policies or {}).items():
            row[name] = net_benefit(ans, cor, p_t)
        rows.append(row)
    return {"thresholds": [r["p_t"] for r in rows], "curves": rows}


def summarise_curve(dc: dict, policy: str) -> dict:
    """Range of p_t over which `policy` beats both reference policies."""
    wins = [r["p_t"] for r in dc["curves"]
            if r[policy] > r["answer_all"] + 1e-12 and r[policy] > 1e-12]
    return {"policy": policy, "useful_from": min(wins) if wins else None,
            "useful_to": max(wins) if wins else None, "n_thresholds_useful": len(wins)}
