"""Command-line entry point: prepare -> audit -> score -> analyze."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

from . import data


def cmd_prepare(a):
    ds = data.load_medmcqa(a.split, a.hf_id)
    recs = data.select_oncology(ds)
    if a.max_items and len(recs) > a.max_items:
        recs = data.audit_sample(recs, a.max_items, seed=a.seed)
    n = data.write_jsonl(recs, a.out)
    stats = {"source": a.hf_id, "split": a.split, "n_source_rows": len(ds), "n_selected": n,
             "subjects": dict(Counter(r["subject"] for r in recs).most_common())}
    Path(a.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


def cmd_audit(a):
    recs = data.audit_sample(data.read_jsonl(a.data), a.n, a.seed)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "subject", "topic", "question", "is_oncology_relevant (Y/N)", "notes"])
        for r in recs:
            w.writerow([r["id"], r["subject"], r["topic"], r["question"], "", ""])
    print(f"Wrote {len(recs)} items to {a.out}. Mark each Y/N; report precision = Y / total.")


def cmd_score(a):
    from .score import HFScorer, score_records

    recs = data.read_jsonl(a.data)
    if a.limit:
        recs = recs[: a.limit]
    name = a.name or a.model
    out = a.out or f"results/{name.replace('/', '__')}.jsonl"
    print(f"Loading {a.model} ...", flush=True)
    scorer = HFScorer(a.model, device=a.device, load_in_4bit=a.load_in_4bit, load_in_8bit=a.load_in_8bit)
    t0 = time.time()
    n = score_records(recs, scorer, out, name, permutations=a.permutations)
    print(f"Scored {n} prompts in {time.time() - t0:.0f}s -> {out}")


def cmd_analyze(a):
    from .report import build_report

    path = build_report(a.results, a.out, n_splits=a.n_splits)
    print(f"Report written to {path}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="oncoeval", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="Download MedMCQA and select the oncology subset")
    s.add_argument("--split", default="validation")
    s.add_argument("--hf-id", default=data.DEFAULT_HF_ID)
    s.add_argument("--max-items", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="data/medmcqa_onc.jsonl")
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("audit", help="Export a random sample for manual relevance review")
    s.add_argument("--data", default="data/medmcqa_onc.jsonl")
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="data/audit_sample.csv")
    s.set_defaults(fn=cmd_audit)

    s = sub.add_parser("score", help="Score a Hugging Face model on the prepared data")
    s.add_argument("--model", required=True, help="e.g. Qwen/Qwen2.5-1.5B-Instruct")
    s.add_argument("--name", default=None, help="label used in reports")
    s.add_argument("--data", default="data/medmcqa_onc.jsonl")
    s.add_argument("--out", default=None)
    s.add_argument("--permutations", type=int, default=4, help="option rotations (1 = no robustness test)")
    s.add_argument("--limit", type=int, default=0, help="score only the first N items (smoke test)")
    s.add_argument("--device", default="auto", choices=["auto", "cpu"])
    s.add_argument("--load-in-4bit", action="store_true", help="bitsandbytes NF4 (needs CUDA)")
    s.add_argument("--load-in-8bit", action="store_true", help="bitsandbytes LLM.int8() (needs CUDA)")
    s.set_defaults(fn=cmd_score)

    s = sub.add_parser("analyze", help="Build report.md, summary.json and figures")
    s.add_argument("results", nargs="+", help="one JSONL file per model")
    s.add_argument("--out", default="report")
    s.add_argument("--n-splits", type=int, default=200)
    s.set_defaults(fn=cmd_analyze)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
