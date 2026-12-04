"""Load MedMCQA and select the oncology-related subset.

MedMCQA (Pal et al., 2022) contains ~194k four-option questions from Indian
medical entrance exams (AIIMS PG, NEET PG). The public *test* split has no
answer labels, so the default evaluation split here is *validation*.

The oncology filter is a transparent keyword heuristic over the question stem
and topic name. It is deliberately simple and must be audited by hand: use
`oncoeval audit` to export a random sample for clinician review and report
the measured precision in the write-up.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Iterable

DEFAULT_HF_ID = "openlifescienceai/medmcqa"

ONCOLOGY_PATTERN = re.compile(
    r"(cancer|carcinoma|tumou?r|neoplas|oncolog|malignan|metasta|lymphoma|"
    r"leuk(a)?emia|myeloma|sarcoma|melanoma|chemotherap|radiotherap|blastoma|"
    r"glioma|mesothelioma|seminoma|teratoma|carcinoid|brca|\btnm\b)",
    re.IGNORECASE,
)


def is_oncology(question: str, topic: str | None) -> bool:
    text = f"{question} {topic or ''}"
    return bool(ONCOLOGY_PATTERN.search(text))


def normalise_record(raw: dict) -> dict | None:
    """Convert a raw MedMCQA row into the project schema, or None if unusable."""
    answer = raw.get("cop")
    if answer is None or int(answer) not in (0, 1, 2, 3):
        return None
    if raw.get("choice_type", "single") != "single":
        return None
    options = [raw.get(k) for k in ("opa", "opb", "opc", "opd")]
    if any(o is None or str(o).strip() == "" for o in options):
        return None
    return {
        "id": str(raw["id"]),
        "question": str(raw["question"]).strip(),
        "options": [str(o).strip() for o in options],
        "answer_idx": int(answer),
        "subject": raw.get("subject_name") or "Unknown",
        "topic": raw.get("topic_name") or "",
    }


def select_oncology(rows: Iterable[dict]) -> list[dict]:
    out = []
    for raw in rows:
        rec = normalise_record(raw)
        if rec is not None and is_oncology(rec["question"], rec["topic"]):
            out.append(rec)
    return out


def load_medmcqa(split: str = "validation", hf_id: str = DEFAULT_HF_ID):
    from datasets import load_dataset  # optional dependency

    return load_dataset(hf_id, split=split)


def write_jsonl(records: Iterable[dict], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def audit_sample(records: list[dict], n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    return rng.sample(records, min(n, len(records)))
