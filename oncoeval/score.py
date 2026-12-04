"""Score multiple-choice questions by reading the model's next-token
distribution over the answer letters (no sampling, no answer parsing).

Why logit scoring: it yields a full probability vector per question, which is
what calibration and conformal prediction need, and it is deterministic and
cheap enough to run on a 4 GB GPU or a CPU.

Each question can be scored under several cyclic rotations of its options.
Probabilities are always mapped back to the ORIGINAL option order, so
rotation-induced changes isolate position bias.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Sequence

LETTERS = "ABCD"

SYSTEM_PROMPT = "You are a medical expert answering a multiple-choice exam question."


def user_prompt(question: str, options: Sequence[str]) -> str:
    lines = [f"Question: {question}", ""]
    lines += [f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options)]
    lines += ["", "Answer with only the letter of the single best option (A, B, C, or D)."]
    return "\n".join(lines)


def rotate(options: Sequence[str], shift: int) -> tuple[list[str], list[int]]:
    """Return rotated options and `perm`, where rotated[j] == options[perm[j]]."""
    k = len(options)
    perm = [(j + shift) % k for j in range(k)]
    return [options[p] for p in perm], perm


# A scorer maps (question, options) -> (probabilities over displayed options,
# probability mass the model put on the four letters before renormalising).
ScoreFn = Callable[[str, Sequence[str]], tuple[list[float], float]]


def score_records(
    records: Sequence[dict],
    score_fn: ScoreFn,
    out_path: str | Path,
    model_name: str,
    permutations: int = 1,
    progress: bool = True,
) -> int:
    """Score records, appending to `out_path` (JSONL). Resumes if interrupted."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, int]] = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["id"], r["shift"]))

    written = 0
    total = len(records) * permutations
    with out_path.open("a", encoding="utf-8") as f:
        for i, rec in enumerate(records):
            for shift in range(permutations):
                if (rec["id"], shift) in done:
                    continue
                shown, perm = rotate(rec["options"], shift)
                probs_shown, mass = score_fn(rec["question"], shown)
                probs = [0.0] * len(perm)
                for j, p in enumerate(perm):
                    probs[p] = float(probs_shown[j])
                row = {
                    "model": model_name,
                    "id": rec["id"],
                    "subject": rec["subject"],
                    "topic": rec.get("topic", ""),
                    "answer_idx": rec["answer_idx"],
                    "shift": shift,
                    "probs": probs,
                    "pred_position": int(max(range(len(probs_shown)), key=lambda j: probs_shown[j])),
                    "letter_mass": float(mass),
                }
                f.write(json.dumps(row) + "\n")
                written += 1
            if progress and (i + 1) % 25 == 0:
                f.flush()
                print(f"  {min((i + 1) * permutations, total)}/{total} scored", flush=True)
    return written


class HFScorer:
    """Hugging Face causal LM scorer. Works on CPU, a small GPU, or 4-bit."""

    def __init__(self, model_id: str, device: str = "auto", load_in_4bit: bool = False,
                 load_in_8bit: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        kwargs: dict = {}
        if load_in_4bit or load_in_8bit:
            from transformers import BitsAndBytesConfig

            if load_in_4bit:
                qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                        bnb_4bit_compute_dtype=torch.float16)
            else:
                qc = BitsAndBytesConfig(load_in_8bit=True)
            kwargs["quantization_config"] = qc
            kwargs["device_map"] = "auto"
        else:
            use_cuda = torch.cuda.is_available() and device != "cpu"
            kwargs["dtype"] = torch.float16 if use_cuda else torch.float32
            kwargs["device_map"] = "auto" if use_cuda else None
        # transformers >= 5 swaps in Hugging Face Hub kernels (e.g. liger) when the
        # `kernels` package is present; those need Triton and fail on Windows.
        kwargs["use_kernels"] = False
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        except TypeError:
            # older transformers: no `use_kernels`, and dtype is spelled `torch_dtype`
            kwargs.pop("use_kernels", None)
            if "dtype" in kwargs:
                kwargs["torch_dtype"] = kwargs.pop("dtype")
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.letter_ids = [self._letter_token_ids(L) for L in LETTERS]

    def _letter_token_ids(self, letter: str) -> list[int]:
        ids = set()
        for variant in (letter, " " + letter):
            toks = self.tok.encode(variant, add_special_tokens=False)
            if len(toks) == 1:
                ids.add(toks[0])
        if not ids:
            raise ValueError(f"No single-token encoding for letter {letter!r}")
        return sorted(ids)

    def build_prompt(self, question: str, options: Sequence[str]) -> tuple[str, bool]:
        """Return (prompt text, whether special tokens are already included)."""
        user = user_prompt(question, options)
        if getattr(self.tok, "chat_template", None):
            for msgs in (
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
                [{"role": "user", "content": SYSTEM_PROMPT + "\n\n" + user}],  # no system role
            ):
                try:
                    text = self.tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    return text, True
                except Exception:
                    continue
        return f"{SYSTEM_PROMPT}\n\n{user}\nAnswer:", False

    def __call__(self, question: str, options: Sequence[str]) -> tuple[list[float], float]:
        torch = self.torch
        text, has_special = self.build_prompt(question, options)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=not has_special).to(self.device)
        with torch.no_grad():
            logits = self.model(**enc).logits[0, -1].float()
        logp = torch.log_softmax(logits, dim=-1)
        letter_lp = [torch.logsumexp(logp[ids], dim=0).item() for ids in self.letter_ids]
        mass = sum(math.exp(v) for v in letter_lp)
        m = max(letter_lp)
        expd = [math.exp(v - m) for v in letter_lp]
        z = sum(expd)
        return [e / z for e in expd], mass
