# Pre-registered protocol (v2, 4 Dec 2026)

> Hypotheses and analysis plan committed in a5ceb66 on 4 Dec 2026, before any model was scored.
> Every later change is in the deviations log at the end; nothing above it was edited after the runs except wording.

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
  precision reported with a Wilson 95% CI. Single reviewer (me), which is a limitation.
- Known skew: in the single-choice validation set the correct answer is A for ~34% of
  items (Mariya 2026 §3.1). Rotations make every option appear in every position.
- No items are removed after looking at model outputs.

## Models
Qwen2.5-0.5B-Instruct in FP16, INT8 and NF4; Qwen2.5-1.5B-Instruct at full precision, INT8 and NF4
(the full-precision reference for 1.5B is FP32 on CPU; see the deviations log);
Qwen2.5-3B-Instruct in NF4 as an optional exploratory arm if VRAM allows.
Scoring rule fixed in advance: next-token probability over the letters A–D after a
chat-templated prompt (`oncoeval/score.py`). `letter_mass` is reported as a format check.

## Hypotheses (fixed before any run)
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
| 2026-12-04 | Oncology subset is n = 102 items (validation split, 4,183 rows; 13 subjects, Pathology 32 / Surgery 22 / Radiology 8 / Medicine 8). | Keyword filter yield on the pre-registered split. 95% CIs will be about ±10 pp on accuracy. The train split yields 7,657 items; not used because the protocol pre-registers validation. Recorded before any model output was read. |
| 2026-12-04 | Full-precision reference for the 1.5B model is FP32 on CPU, not FP16 on GPU. | FP16 weights (≈3.1 GB) exceed free VRAM on a 4 GB T400. The 0.5B model keeps FP16 on GPU. |
| 2026-12-04 | Scorer passes `use_kernels=False` to `from_pretrained`. | transformers 5.26 auto-loads Hub kernels (liger) when the `kernels` package is present; they need Triton, absent on Windows. Plain PyTorch layers give the same logits. |
| 2026-12-04 | Report and stats files written with explicit UTF-8. | Windows default codec (cp1252) cannot encode ± and α; a test failed. No numeric effect. |
| 2026-12-04 | Smoke test: Qwen2.5-0.5B-Instruct, 10 items, 1 permutation, GPU: 10 s, mean letter mass 0.998. Output deleted before the pre-registered runs. | Format check per SETUP_WINDOWS §3. |
| 2026-12-04 | Optional arm added: Qwen2.5-3B-Instruct NF4 (2.9 GB VRAM). Reported as exploratory; no hypothesis targets it. | VRAM was free after the six pre-registered arms. |
| 2026-12-04 | `report.precision_comparison` (paired Δ accuracy / Brier / ECE with joint bootstrap, top-answer agreement, singleton-rate Δ) implemented after the first report was read. | The analysis plan pre-registered a paired Δ with bootstrap CI but the scaffold had not implemented it. Computation follows the plan; timing is a deviation. |
| 2026-12-04 | All six pre-registered arms completed 19:46–20:20 IST; CPU reference ran with 5.9 GB free RAM in 6.5 min. | Measured; the setup guide's time estimates were 10× too high. |
| 2026-12-07 | Filter audit still pending: the 100-item sample (`data/audit_sample.csv`) is exported but not yet reviewed. | Runs went ahead on the keyword subset; the audit precision will be added to RESULTS.md when done. |
| 2026-12-07 | Editorial pass: placeholders and drafting notes removed; models section states the arms as run. | Wording only. No hypothesis, threshold or analysis changed. |
