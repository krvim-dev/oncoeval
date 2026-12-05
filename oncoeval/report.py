"""Turn scored JSONL files into a markdown report, a JSON summary and figures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import conformal, dca, metrics, robustness, stability
from .data import read_jsonl


def summarise_model(rows: list[dict], alphas=(0.05, 0.10, 0.20), n_splits: int = 200, seed: int = 0) -> dict:
    model = rows[0]["model"]
    out: dict = {"model": model}
    _, P, y, subj = robustness.to_arrays(rows, "shift0")
    out["n_items"] = int(len(y))
    out["mean_letter_mass"] = float(np.mean([r["letter_mass"] for r in rows if r["shift"] == 0]))

    def block(P, y):
        b = {}
        for name, fn in [("accuracy", metrics.accuracy), ("brier", metrics.brier),
                         ("nll", metrics.nll), ("ece", metrics.ece), ("aurc", metrics.aurc)]:
            est, lo, hi = metrics.bootstrap_ci(fn, P, y, seed=seed)
            b[name] = {"est": est, "lo": lo, "hi": hi}
        return b

    out["single_order"] = block(P, y)
    out["rotation"] = robustness.rotation_report(rows)
    if out["rotation"].get("available"):
        _, Pa, ya, _ = robustness.to_arrays(rows, "average")
        out["rotation_averaged"] = block(Pa, ya)

    out["conformal"] = []
    for a in alphas:
        for score in ("lac", "aps"):
            out["conformal"].append(conformal.repeated_conformal(
                P, y, a, score, n_splits=n_splits, report_groups=subj, seed=seed))
        out["conformal"].append(conformal.repeated_conformal(
            P, y, a, "lac", n_splits=n_splits, groups=subj, report_groups=subj, seed=seed))
    out["subject_counts"] = {str(k): int(v) for k, v in zip(*np.unique(subj, return_counts=True))}

    # Decision-curve analysis: confidence policy vs a conformal-singleton policy
    # (alpha = 0.10, LAC, one representative split) vs answer-all / refer-all.
    one = conformal.split_conformal(P, y, 0.10, "lac", seed=seed)
    test, sets = one["_test_idx"], one["_sets"]
    singleton = sets.sum(1) == 1
    extra = {"conformal_singleton(a=0.10)": (singleton, P[test].argmax(1) == y[test])}
    # the conformal policy is only defined on the test half; compare on that half
    out["dca"] = dca.decision_curve(P[test], y[test], extra_policies=extra)
    out["dca_summary"] = [dca.summarise_curve(out["dca"], k)
                          for k in ("confidence>=p_t", "conformal_singleton(a=0.10)")]

    # Stability of the answer-or-refer decision under option rotation
    out["stability"] = [stability.rotation_stability(rows, a, "lac", n_splits=min(n_splits, 100), seed=seed)
                        for a in alphas]
    return out


def _fmt(m: dict) -> str:
    return f"{m['est']:.3f} [{m['lo']:.3f}, {m['hi']:.3f}]"


def to_markdown(summaries: list[dict], precision: list[dict] | None = None) -> str:
    L = ["# OncoEval results", "",
         "Point estimates with 95% bootstrap CIs (2000 resamples over items).", "",
         "## Discrimination and calibration (original option order)", "",
         "| Model | N | Accuracy | Brier | NLL | ECE | AURC | Letter mass |",
         "|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        b = s["single_order"]
        L.append(f"| {s['model']} | {s['n_items']} | {_fmt(b['accuracy'])} | {_fmt(b['brier'])} | "
                 f"{_fmt(b['nll'])} | {_fmt(b['ece'])} | {_fmt(b['aurc'])} | {s['mean_letter_mass']:.3f} |")

    rot = [s for s in summaries if s["rotation"].get("available")]
    if rot:
        L += ["", "## Position-bias robustness (option rotations)", "",
              "| Model | Rotations | Consistency | Acc. range across rotations | Position-bias TVD | "
              "Accuracy (rotation-avg) | ECE (rotation-avg) |", "|---|---|---|---|---|---|---|"]
        for s in rot:
            r, ra = s["rotation"], s["rotation_averaged"]
            L.append(f"| {s['model']} | {r['n_rotations']} | {r['consistency']:.3f} | {r['accuracy_range']:.3f} | "
                     f"{r['position_bias_tvd']:.3f} | {_fmt(ra['accuracy'])} | {_fmt(ra['ece'])} |")

    L += ["", "## Conformal answer-or-refer (mean ± SD over random 50/50 splits)", "",
          "| Model | α | Method | Coverage | Mean set size | Answers alone | Accuracy when alone | "
          "Worst subject coverage |", "|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        for c in s["conformal"]:
            meth = c["score"].upper() + (" (Mondrian by subject)" if c["mondrian"] else "")
            gc = c.get("group_coverage", {})
            worst = min(gc.items(), key=lambda kv: kv[1]) if gc else ("-", float("nan"))
            L.append(f"| {s['model']} | {c['alpha']:.2f} | {meth} | {c['coverage']:.3f} ± {c['coverage_sd']:.3f} | "
                     f"{c['mean_set_size']:.2f} | {c['singleton_rate']:.3f} | {c['singleton_accuracy']:.3f} | "
                     f"{worst[1]:.3f} ({worst[0]}) |")
    L += ["", "Notes: 'Answers alone' = share of questions where the prediction set has one option. "
          "Subject coverage for subjects with few items is noisy; see subject counts in summary.json.", ""]

    L += ["## Decision-curve analysis of answer-or-refer policies", "",
          "p_t = minimum P(correct) at which the service lets the model answer unsupervised. "
          "A policy is useful at p_t only if its net benefit beats both 'answer all' and 'refer all' (0).", "",
          "| Model | Policy | Useful from p_t | Useful to p_t | NB @ p_t=0.80 | NB answer-all @ 0.80 |",
          "|---|---|---|---|---|---|"]
    for s in summaries:
        row80 = next((r for r in s["dca"]["curves"] if abs(r["p_t"] - 0.80) < 1e-9), None)
        for d in s["dca_summary"]:
            nb = f"{row80[d['policy']]:.3f}" if row80 else "-"
            nba = f"{row80['answer_all']:.3f}" if row80 else "-"
            L.append(f"| {s['model']} | {d['policy']} | {d['useful_from']} | {d['useful_to']} | {nb} | {nba} |")

    st = [s for s in summaries if s["stability"] and s["stability"][0].get("available")]
    if st:
        L += ["", "## Stability of the answer-or-refer decision under option rotation (LAC)", "",
              "qhat calibrated once on the original order; sets recomputed under each rotation.", "",
              "| Model | α | Decision flip rate | Mean pairwise Jaccard | Coverage by rotation |",
              "|---|---|---|---|---|"]
        for s in st:
            for r in s["stability"]:
                if not r.get("available"):
                    continue
                cov = ", ".join(f"{k}:{v:.3f}" for k, v in r["coverage_by_rotation"].items())
                L.append(f"| {s['model']} | {r['alpha']:.2f} | {r['decision_flip_rate']:.3f} ± {r['decision_flip_rate_sd']:.3f} | "
                         f"{r['mean_pairwise_jaccard']:.3f} | {cov} |")
    L += precision_markdown(precision or [])
    L.append("")
    return "\n".join(L)


REFERENCE_PRECISIONS = ("fp16", "fp32cpu", "fp32", "bf16")


def precision_comparison(model_rows: dict[str, list[dict]], summaries: list[dict],
                         n_boot: int = 2000, seed: int = 0) -> list[dict]:
    """Pre-registered precision comparison: each quantised arm against the full-precision
    reference of the same model family, paired on identical items (original option order).
    Deltas are quantised minus reference with a joint percentile bootstrap over items."""
    fams: dict[str, dict[str, str]] = {}
    for name in model_rows:
        fam, _, prec = name.rpartition("-")
        fams.setdefault(fam, {})[prec] = name
    fns = {"accuracy": metrics.accuracy, "brier": metrics.brier, "ece": metrics.ece}

    def singleton(name: str) -> tuple[float, float]:
        s = next(x for x in summaries if x["model"] == name)
        c = next(c for c in s["conformal"]
                 if abs(c["alpha"] - 0.10) < 1e-9 and c["score"].lower() == "lac" and not c["mondrian"])
        return float(c["singleton_rate"]), float(c["singleton_rate_sd"])

    out = []
    for fam, arms in fams.items():
        ref_prec = next((q for q in REFERENCE_PRECISIONS if q in arms), None)
        if ref_prec is None:
            continue
        ref_name = arms[ref_prec]
        ids_r, Pr, yr, _ = robustness.to_arrays(model_rows[ref_name], "shift0")
        pos_r = {i: k for k, i in enumerate(ids_r)}
        for prec, name in arms.items():
            if prec == ref_prec:
                continue
            ids_q, Pq, _, _ = robustness.to_arrays(model_rows[name], "shift0")
            pos_q = {i: k for k, i in enumerate(ids_q)}
            common = [i for i in ids_q if i in pos_r]
            a = np.array([pos_r[i] for i in common]); b = np.array([pos_q[i] for i in common])
            PR, Y, PQ = Pr[a], yr[a], Pq[b]
            n = len(common)
            rng = np.random.default_rng(seed)
            boots = {m: np.empty(n_boot) for m in fns}
            for t in range(n_boot):
                i = rng.integers(0, n, n)
                for m, fn in fns.items():
                    boots[m][t] = fn(PQ[i], Y[i]) - fn(PR[i], Y[i])
            row = {"family": fam, "reference": ref_name, "model": name, "n": int(n),
                   "argmax_agreement": float(np.mean(PQ.argmax(1) == PR.argmax(1)))}
            for m, fn in fns.items():
                lo, hi = np.quantile(boots[m], [0.025, 0.975])
                row["d_" + m] = {"est": float(fn(PQ, Y) - fn(PR, Y)), "lo": float(lo), "hi": float(hi)}
            sq, sdq = singleton(name); sr, sdr = singleton(ref_name)
            row["singleton_rate_a0.10"] = {"reference": sr, "reference_sd": sdr, "model": sq, "model_sd": sdq,
                                           "delta": sq - sr}
            out.append(row)
    return out


def precision_markdown(rows: list[dict]) -> list[str]:
    if not rows:
        return []
    L = ["", "## Precision comparison (quantised minus full-precision reference, paired on identical items)", "",
         "Original option order; 95% CIs by joint percentile bootstrap over items (2000 resamples). "
         "Singleton rate = share answered alone at α = 0.10 (LAC, marginal), mean over splits.", "",
         "| Family | Reference | Quantised | n | Δ Accuracy | Δ Brier | Δ ECE | Same top answer | Singleton rate ref → quant |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sg = r["singleton_rate_a0.10"]
        L.append(f"| {r['family']} | {r['reference']} | {r['model']} | {r['n']} | {_fmt(r['d_accuracy'])} | "
                 f"{_fmt(r['d_brier'])} | {_fmt(r['d_ece'])} | {r['argmax_agreement']:.3f} | "
                 f"{sg['reference']:.3f} → {sg['model']:.3f} (Δ {sg['delta']:+.3f}) |")
    return L


def make_figures(model_rows: dict[str, list[dict]], outdir: Path, alphas=np.linspace(0.02, 0.4, 20)) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    for name, rows in model_rows.items():
        _, P, y, _ = robustness.to_arrays(rows, "shift0")
        bins = [(c, a) for c, a, n in metrics.reliability_bins(P, y) if n > 0]
        ax.plot(*zip(*bins), "o-", label=name)
    ax.set(xlabel="Mean confidence", ylabel="Accuracy", title="Reliability diagram", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=7)
    p = outdir / "reliability.png"; fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); paths.append(str(p))

    fig, ax = plt.subplots(figsize=(5, 4))
    for name, rows in model_rows.items():
        _, P, y, _ = robustness.to_arrays(rows, "shift0")
        cov, risk = metrics.risk_coverage(P, y)
        ax.plot(cov, risk, label=name)
    ax.set(xlabel="Coverage (share of questions answered)", ylabel="Error rate among answered",
           title="Risk-coverage (answer most confident first)")
    ax.legend(fontsize=7)
    p = outdir / "risk_coverage.png"; fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); paths.append(str(p))

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, rows in model_rows.items():
        _, P, y, _ = robustness.to_arrays(rows, "shift0")
        dc = dca.decision_curve(P, y)
        ax.plot(dc["thresholds"], [r["confidence>=p_t"] for r in dc["curves"]], label=f"{name}: confidence ≥ p_t")
        ax.plot(dc["thresholds"], [r["answer_all"] for r in dc["curves"]], "--", lw=1, label=f"{name}: answer all")
    ax.axhline(0, color="k", lw=1, label="refer all")
    ax.set(xlabel="Threshold probability p_t", ylabel="Net benefit", title="Decision curve: answer alone vs refer")
    ax.set_ylim(bottom=max(-0.5, ax.get_ylim()[0]))
    ax.legend(fontsize=6)
    p = outdir / "decision_curve.png"; fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); paths.append(str(p))

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for name, rows in model_rows.items():
        _, P, y, _ = robustness.to_arrays(rows, "shift0")
        res = [conformal.repeated_conformal(P, y, a, "lac", n_splits=50) for a in alphas]
        axes[0].plot(1 - alphas, [r["coverage"] for r in res], label=name)
        axes[1].plot(1 - alphas, [r["singleton_rate"] for r in res], label=name)
    axes[0].plot([0.6, 1], [0.6, 1], "k--", lw=1)
    axes[0].set(xlabel="Target coverage (1 - α)", ylabel="Empirical coverage", title="Conformal coverage (LAC)")
    axes[1].set(xlabel="Target coverage (1 - α)", ylabel="Share answered alone", title="Cost of the guarantee")
    axes[0].legend(fontsize=7)
    p = outdir / "conformal.png"; fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); paths.append(str(p))
    return paths


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def build_report(result_files: list[str], outdir: str, n_splits: int = 200) -> Path:
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    model_rows = {}
    for f in result_files:
        rows = read_jsonl(f)
        model_rows[rows[0]["model"]] = rows
    summaries = [summarise_model(r, n_splits=n_splits) for r in model_rows.values()]
    precision = precision_comparison(model_rows, summaries)
    (out / "summary.json").write_text(json.dumps(_jsonable(summaries), indent=2), encoding="utf-8")
    (out / "precision_comparison.json").write_text(json.dumps(_jsonable(precision), indent=2), encoding="utf-8")
    (out / "report.md").write_text(to_markdown(summaries, precision), encoding="utf-8")
    make_figures(model_rows, out)
    return out / "report.md"
