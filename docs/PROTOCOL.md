# Pre-registered protocol (v2, 4 Dec 2026)

> **Rewrite this into your own words and commit it BEFORE scoring any model.**
> The commit timestamp is the evidence that hypotheses came before results.
> `[DECIDE]` marks choices the author must make.

## Research question
Beyond accuracy, how do two deployment choices — numerical precision (FP16 / INT8 / NF4)
and the order in which options are shown — change the *safety profile* of small
(≤4B) locally runnable LLMs on oncology exam questions: calibration, conformal
answer-or-refer sets, the stability of that decision, and its net benefit?

## Prior work this study replicates (cite; do not claim as new)
- Ke et al. 2025 (*Mathematics* 13:1538): conformal prediction on MedMCQA/MedQA with 1–3B Llama-3.2/Qwen2.5.
- Mariya 2026 (arXiv 2611.16821): letter-logit scoring, temperature scaling, split conformal, selective prediction, position bias on MedMCQA validation with 7B NF4 models.
- Tian Lu 2026 (DOI 10.54097/jceim.283): conformal + per-subject calibration with 4B-class models on medical MCQ.
- Machcha et al. 2026 (EACL) and Cocchieri et al. 2026 (ACL): abstention benchmarks on medical MCQA.
- Rasmussen & Qin 2026 (arXiv 2608.03854): calibration of quantized biomedical LLMs depends on scoring rule.
- Lazem & Teahan 2026 (arXiv 2610.26937): certify-or-escalate between quantized and BF16 models (7–72B).

## What this study adds (the claims that will be tested)
(a) precision × calibration/abstention on the *same* sub-4B model; (b) stability of the
conformal answer-or-refer decision under option rotation; (c) decision-curve (net
benefit) analysis of answer-or-refer policies; (d) an oncology-specific, manually
audited subset.

## Data
- MedMCQA validation split (the test split has no public labels); four options, single
  correct answer; oncology keyword filter in `oncoeval/data.py`.
- Filter audit: 100 random included items reviewed manually for oncology relevance;
  precision reported with a Wilson 95% CI. `[DECIDE: reviewer(s)]`
- Known skew: in the single-choice validation set the correct answer is A for ~34% of
  items (Mariya 2026 §3.1). Rotations make every option appear in every position.
- No items are removed after looking at model outputs.

## Models `[DECIDE]`
Planned: Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct (FP16, INT8, NF4);
optional Qwen2.5-3B-Instruct or MedGemma-4B-it (NF4 only, if VRAM ≤ 4 GB).
Scoring rule fixed in advance: next-token probability over the letters A–D after a
chat-templated prompt (`oncoeval/score.py`). `letter_mass` is reported as a format check.

## Hypotheses `[DECIDE: keep, edit or drop each before running]`
- **H1 (calibration):** every model/precision has top-label ECE > 0.05 on the original order.
- **H2 (robustness):** for models ≤1.5B, consistency of the chosen answer across 4 rotations is < 80%.
- **H3 (debiasing):** averaging probabilities over rotations lowers ECE vs the original order.
- **H4 (replication, marginal coverage):** LAC at α = 0.10 gives coverage within 0.90 ± 0.02 (mean over 200 splits).
- **H5 (replication, subject coverage):** with marginal calibration, ≥1 subject with ≥30 items falls below 0.85 coverage; Mondrian calibration brings every such subject to ≥0.88.
- **H6 (usefulness):** at α = 0.10 the best model answers alone on < 50% of questions.
- **H7 (precision, new):** NF4 vs FP16 of the same model changes accuracy by ≤ 2 pp **but** changes ECE by ≥ 0.03 or the singleton (answer-alone) rate at α = 0.10 by ≥ 5 pp. Two-sided; direction not predicted.
- **H8 (decision stability, new):** at α = 0.10, the answer-alone/refer decision flips across rotations for ≥ 10% of questions in models ≤ 1.5B, while per-rotation coverage stays within ±0.02 of target.
- **H9 (net benefit, new):** the range of threshold probabilities p_t over which "answer alone when confidence ≥ p_t" has positive net benefit **and** beats "answer all" is narrower than [0.50, 0.90] for every model; i.e., unsupervised answering is only justified for part of the clinically plausible harm-ratio range.

## Analysis plan
- 95% CIs by percentile bootstrap over items (2000 resamples).
- Conformal: 200 random 50/50 splits; α ∈ {0.05, 0.10, 0.20}; LAC and APS; Mondrian LAC by subject.
- Stability: qhat from the original order on the calibration half; sets under each rotation on the test half; 100 splits.
- DCA: thresholds 0.50–0.98 step 0.02; policies: answer-all, refer-all, confidence ≥ p_t, conformal singleton (α = 0.10).
- ECE: 10 equal-width bins, top label. Report Brier and NLL alongside.
- Precision comparison: paired on identical items; report Δ with bootstrap CI.
- Report every pre-registered metric for every model, including null results.
- Any analysis added after seeing results is labelled **exploratory**.

## Deviations log
| Date | Change | Reason |
|---|---|---|
| | | |
