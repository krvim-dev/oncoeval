"""Position-bias robustness from option-rotation scoring.

A model that understands a question should choose the same *content* no matter
where that option is displayed. With rotations 0..K-1 every option appears in
every position once, which separates content preference from position preference.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

LETTERS = "ABCD"


def group_by_item(rows: list[dict]) -> dict[str, list[dict]]:
    items: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        items[r["id"]].append(r)
    return items


def rotation_report(rows: list[dict]) -> dict:
    items = group_by_item(rows)
    shifts = sorted({r["shift"] for r in rows})
    complete = {k: v for k, v in items.items() if len(v) == len(shifts)}
    if len(shifts) < 2 or not complete:
        return {"n_rotations": len(shifts), "available": False}

    consistent, acc_per_shift = [], defaultdict(list)
    for v in complete.values():
        preds = [int(np.argmax(r["probs"])) for r in v]
        consistent.append(len(set(preds)) == 1)
        for r in v:
            acc_per_shift[r["shift"]].append(int(np.argmax(r["probs"])) == r["answer_idx"])

    pos_counts = np.zeros(len(LETTERS))
    for r in rows:
        pos_counts[r["pred_position"]] += 1
    pos_share = pos_counts / pos_counts.sum()
    accs = [float(np.mean(acc_per_shift[s])) for s in shifts]
    return {
        "available": True,
        "n_rotations": len(shifts),
        "n_items": len(complete),
        "consistency": float(np.mean(consistent)),
        "accuracy_by_rotation": dict(zip(map(int, shifts), accs)),
        "accuracy_range": float(max(accs) - min(accs)),
        "predicted_position_share": dict(zip(LETTERS, map(float, pos_share))),
        # total variation distance from uniform position choice (0 = no bias)
        "position_bias_tvd": float(0.5 * np.abs(pos_share - 1 / len(LETTERS)).sum()),
    }


def to_arrays(rows: list[dict], mode: str = "shift0"):
    """Build (ids, P, y, subjects). mode='shift0' uses the original order only;
    mode='average' averages probabilities over all rotations (position debiasing)."""
    items = group_by_item(rows)
    ids, P, y, subj = [], [], [], []
    for k, v in items.items():
        if mode == "shift0":
            v0 = [r for r in v if r["shift"] == 0]
            if not v0:
                continue
            p = np.array(v0[0]["probs"], dtype=float)
        elif mode == "average":
            p = np.mean([r["probs"] for r in v], axis=0)
        else:
            raise ValueError(mode)
        ids.append(k)
        P.append(p / p.sum())
        y.append(v[0]["answer_idx"])
        subj.append(v[0]["subject"])
    return ids, np.array(P), np.array(y, dtype=int), np.array(subj)
