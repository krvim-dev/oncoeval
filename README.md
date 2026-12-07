# OncoEval

**Beyond accuracy: do deployment choices change whether a small local LLM can be trusted to answer an oncology question on its own?**

Hospitals in low-resource settings can't send patient data to cloud APIs, so the models they can actually run are small (≤4B parameters, ≤4 GB of GPU memory) and usually quantized. Benchmarks report accuracy. A deployment needs more:

1. **Calibration:** when the model says it is 90% sure, is it right 90% of the time?
2. **Robustness:** does the answer change when the same options are shown in a different order?
3. **Answer-or-refer:** can a conformal wrapper let the model answer alone only when that is safe, and refer the rest?
4. **Decision stability (this project):** does that answer-or-refer *decision* survive a change of option order or of numerical precision (FP16 → INT8 → NF4)?
5. **Net benefit (this project):** at which clinically chosen harm ratios is unsupervised answering worth it at all? (Decision-curve analysis, borrowed from clinical prediction modelling.)

OncoEval measures these on the **oncology subset of MedMCQA** (Indian postgraduate entrance exams, AIIMS PG / NEET PG).

> **Status (7 Dec 2026):** harness built and unit-tested; all seven arms run on 4 Dec 2026 under the pre-registered protocol in [`docs/PROTOCOL.md`](docs/PROTOCOL.md). Results below; keyword-filter audit still pending.

## Results (4 Dec 2026, T400, 102 items, 7 arms)

Verdicts on the nine pre-registered hypotheses are in [docs/RESULTS.md](docs/RESULTS.md); full tables in `report/report.md`.
In one line: at 0.5B–3B, calibration fails (ECE 0.26–0.49), the 0.5B model answers by position (A on 66% of prompts),
no confidence threshold ever beats referring everything, the conformal guarantee calibrated on one option order
does not survive re-ordering, and NF4 quantisation changes the top answer on 17–61% of items while leaving accuracy
within the CI.

## Prior work and what this adds

Conformal prediction and calibration on medical MCQ with small or quantized models have been studied before and this project **replicates** them as a check, on oncology items: Ke et al. 2025 (*Mathematics*, 1–3B models), Mariya 2026 ([arXiv 2611.16821](https://arxiv.org/abs/2611.16821), 7B NF4 on MedMCQA validation), Tian Lu 2026 (DOI 10.54097/jceim.283, 4B models with per-subject calibration). Abstention benchmarks exist: MedAbstain (Machcha et al., EACL 2026) and MedQAbstain (Cocchieri et al., ACL 2026). Quantization effects on biomedical calibration are known to depend on the scoring rule (Rasmussen & Qin 2026, [arXiv 2608.03854](https://arxiv.org/abs/2608.03854)); certify-or-escalate between quantized and BF16 models has been done for 7–72B models (Lazem & Teahan 2026, [arXiv 2610.26937](https://arxiv.org/abs/2610.26937)).

What I could not find in the literature as of 4 Dec 2026 (see [`docs/PRIOR_WORK.md`](docs/PRIOR_WORK.md)): the effect of precision on calibration and abstention of the **same sub-4B model** on medical MCQ; the **stability of conformal answer-or-refer decisions under option re-ordering**; **decision-curve analysis** of LLM selective prediction; and an **oncology-specific**, manually audited subset.

## What it measures

| Question | Metric | Module |
|---|---|---|
| Does it get answers right? | Accuracy (95% bootstrap CI) | `metrics.py` |
| Are its confidences honest? | Brier score, NLL, expected calibration error, reliability diagram | `metrics.py` |
| If it answers only its most confident questions, how many errors remain? | Risk–coverage curve, AURC | `metrics.py` |
| Does option order change the answer? | Rotation consistency, position-bias TVD, accuracy range across rotations | `robustness.py` |
| Does averaging over orders fix it? | Metrics on rotation-averaged probabilities | `robustness.py` |
| Can it answer alone with a guarantee? | Split conformal prediction (LAC, APS): coverage, set size, share answered alone, accuracy when alone | `conformal.py` |
| Does the guarantee hold for every subject? | Per-subject coverage; Mondrian (subject-conditional) conformal | `conformal.py` |
| Does the answer-or-refer decision survive a change of option order? | Decision flip rate, pairwise Jaccard of sets, coverage per rotation (qhat fixed from the original order) | `stability.py` |
| When is unsupervised answering worth it? | Net benefit vs threshold probability for answer-all, refer-all, confidence ≥ p_t, conformal singleton | `dca.py` |
| Does precision change any of the above? | Same model scored in FP16 / INT8 / NF4 (`--load-in-8bit`, `--load-in-4bit`) and compared item-paired | `score.py`, `report.py` |

**Method notes**
- Answers are read from the model's next-token probabilities over `A/B/C/D`. There is no sampling or answer parsing, so every question yields a full probability vector, and runs are deterministic.
- "Letter mass" records how much probability the model put on the four letters at all. Low mass means the model is not following the answer format, and the renormalised probabilities should be read with care.
- A separate **Inspect** task (`tasks/medmcqa_onc.py`) runs the same questions as free-text generation. This uses the UK AI Security Institute's evaluation framework and serves as a cross-check.

## Quick start

```bash
pip install -e ".[score,inspect,dev]"     # add ",quant" for 4-bit loading on small GPUs
pytest -q                                  # unit tests (no model or internet needed)

oncoeval prepare                           # download MedMCQA validation, select oncology items
oncoeval audit --n 100                     # export 100 random items for manual relevance review

# smoke test on 20 items, then the full run (4 option rotations per question)
oncoeval score --model Qwen/Qwen2.5-1.5B-Instruct --limit 20
oncoeval score --model Qwen/Qwen2.5-1.5B-Instruct --name qwen2.5-1.5b-fp16
oncoeval score --model Qwen/Qwen2.5-1.5B-Instruct --name qwen2.5-1.5b-int8 --load-in-8bit   # CUDA only
oncoeval score --model Qwen/Qwen2.5-1.5B-Instruct --name qwen2.5-1.5b-nf4  --load-in-4bit   # CUDA only
oncoeval score --model Qwen/Qwen2.5-3B-Instruct   --name qwen2.5-3b-nf4    --load-in-4bit

oncoeval analyze results/*.jsonl --out report
```

Hardware notes (measured on a 4 GB NVIDIA T400, 4 Dec 2026): a 1.5B model in FP16 needs ~3.1 GB for weights and does not fit once the CUDA context is counted, so its full-precision reference ran in FP32 on the CPU (6.5 min, 5.9 GB free RAM); the 3B model fits only in NF4 (2.9 GB). On CPU, use `--device cpu` and skip the INT8/NF4 arms, which need CUDA for bitsandbytes. The scoring loop resumes if interrupted. Step-by-step Windows instructions: [`docs/SETUP_WINDOWS.md`](docs/SETUP_WINDOWS.md).

The Inspect cross-check, with any model Inspect supports (Ollama shown):

```bash
inspect eval tasks/medmcqa_onc.py --model ollama/qwen2.5:1.5b
inspect eval tasks/medmcqa_onc.py --model ollama/qwen2.5:1.5b -T shuffle=true
inspect view
```

**Compute (measured):** each question needs one forward pass per rotation. All seven arms (102 items × 4 rotations each) took 65 minutes end to end on the T400 and an i5-12500.

## Outputs

`oncoeval analyze` writes:
- `report/report.md`: tables for all metrics, by model
- `report/summary.json`: machine-readable results, including per-subject coverage and counts
- `report/reliability.png`, `report/risk_coverage.png`, `report/conformal.png`

## Limitations (read before citing any result)

- **Exam questions are not clinical practice.** MedMCQA tests recall and reasoning on curated vignettes, not messy records or real decisions.
- **The subset is a keyword filter.** Its precision is measured by manual audit (`oncoeval audit`) and reported with the results.
- **Contamination is likely.** MedMCQA has been public since 2022 and may be in the models' training data. That inflates accuracy, but comparisons across precision and option order of the *same* model remain valid.
- **Answer positions are skewed.** In the single-choice validation set the correct option is A about 34% of the time (Mariya 2026), so "always A" scores ~0.34. Rotations put every option in every position.
- **Calibration numbers are specific to the scoring rule** (next-token probability over the letters A–D). Rasmussen & Qin 2026 show rankings can reverse under other scoring rules. `letter_mass` is reported as a format check.
- **Conformal guarantees are marginal and assume exchangeability.** They hold on average over questions drawn like the calibration set. They don't hold for every individual question, or under distribution shift such as different hospitals or question styles.
- **Small subjects give noisy per-subject coverage.** Counts are always reported alongside it.

## Roadmap

- **Phase 2 (planned, not started):** an evaluator for retrieval-augmented answers about oncology drugs built on public-domain FDA drug labels (openFDA / DailyMed): retrieval recall against annotated gold passages, an entity-attribution ("deceptive grounding") check, claim-level support without relying on an LLM judge alone, and abstention when the gold evidence is withheld. Oncology *guideline* corpora (NICE, ESMO) are not freely licensed for AI use and are out of scope.

## Repository layout

```
oncoeval/   data.py  score.py  metrics.py  robustness.py  conformal.py  stability.py  dca.py  report.py  cli.py
tasks/      medmcqa_onc.py                 Inspect task
tests/      unit tests and a 3-item fixture
docs/       PROTOCOL.md                    pre-registered hypotheses, analysis plan, deviations log
            RESULTS.md                     verdict on each hypothesis, exploratory findings, open items
            PRIOR_WORK.md                  closest prior work, what it leaves open, licensing notes
            SETUP_WINDOWS.md               runbook for a 4 GB Windows workstation
```

## Authorship and AI assistance

I drafted the code with AI assistance and reviewed it. The research question, hypotheses, protocol, manual audit, model runs and interpretation are mine.

## References

- Pal, Umapathi & Sankarasubbu (2022). MedMCQA: a large-scale multi-subject multi-choice dataset for medical domain question answering. *CHIL*.
- Angelopoulos & Bates (2023). Conformal prediction: a gentle introduction. *Foundations and Trends in ML*.
- Sadinle, Lei & Wasserman (2019). Least ambiguous set-valued classifiers with bounded error levels. *JASA*.
- Romano, Sesia & Candès (2020). Classification with valid and adaptive coverage. *NeurIPS*.
- Zheng et al. (2024). Large language models are not robust multiple choice selectors. *ICLR*.
- Guo et al. (2017). On calibration of modern neural networks. *ICML*.
- Vickers & Elkin (2006). Decision curve analysis: a novel method for evaluating prediction models. *Medical Decision Making*.
- Ke et al. (2025). Correctness coverage evaluation for medical MCQA based on the enhanced conformal prediction framework. *Mathematics* 13(9):1538.
- Mariya (2026). Calibration and conformal prediction for medical question answering in Arabic and English. arXiv:2611.16821.
- Machcha et al. (2026). Knowing when to abstain: medical LLMs under clinical uncertainty. *EACL*.
- Cocchieri et al. (2026). LLMs (almost) never abstain under medical uncertainty. *ACL*.
- Rasmussen & Qin (2026). When calibration depends on the scoring rule: quantized biomedical LLM classification. arXiv:2608.03854.
- Lazem & Teahan (2026). Do we need the largest LLMs for every clinical decision? arXiv:2610.26937.

## License

MIT
