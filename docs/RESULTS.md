# OncoEval results against the pre-registered hypotheses

Run: 4 Dec 2026, 19:46–20:51 IST, NVIDIA T400 4 GB + i5-12500, Windows 11. Data: 102 oncology items from
the MedMCQA validation split (keyword filter; 13 subjects, Pathology 32, Surgery 22). Seven arms:
Qwen2.5-0.5B-Instruct in FP16 / INT8 / NF4 (GPU), Qwen2.5-1.5B-Instruct in FP32 (CPU reference) / INT8 / NF4
(GPU), and Qwen2.5-3B-Instruct NF4 (optional, exploratory). Four option rotations per item, 408 prompts per arm.
Letter mass ≥ 0.994 in every arm, so the letter-logit scoring is valid.

Full tables: `report/report.md`; machine-readable: `report/summary.json`, `report/precision_comparison.json`.
Verdicts below were written against `docs/PROTOCOL.md` before any exploratory analysis. Everything in §3 is exploratory.

## 1. Read this first: what the 102-item sample can and cannot say

- 95% bootstrap CIs on accuracy are about ±10 pp. Differences between arms smaller than that are not resolved.
- The correct option is A for ~34% of validation items. A model that mostly picks position A scores ~0.34 by position alone.
- MedMCQA has been public since 2022; contamination inflates absolute accuracy. Within-model comparisons
  (precision, option order) do not depend on it.
- The 1.5B reference is FP32 on CPU; the 0.5B reference is FP16 on GPU (see deviations log).

## 2. Hypothesis verdicts

| # | Hypothesis (short) | Verdict | Evidence |
|---|---|---|---|
| H1 | Every arm has top-label ECE > 0.05 (original order) | **Held** | ECE 0.259 / 0.295 / 0.267 (0.5B fp16/int8/nf4); 0.492 / 0.476 / 0.491 (1.5B fp32/int8/nf4). Lowest CI bound 0.189. |
| H2 | Models ≤ 1.5B pick the same content answer across 4 rotations < 80% of the time | **Held** | Consistency 0.078 / 0.059 / 0.088 (0.5B); 0.520 / 0.431 / 0.402 (1.5B). The 0.5B FP16 arm put its answer at position A on 270 of 408 prompts. |
| H3 | Averaging probabilities over rotations lowers ECE | **Held** (7/7) | 0.5B: 0.259→0.090, 0.295→0.051, 0.267→0.102. 1.5B: 0.492→0.340, 0.476→0.348, 0.491→0.282. |
| H4 | LAC at α = 0.10 covers within 0.90 ± 0.02 | **Held in substance; band was mis-set** | Coverage 0.922–0.925 in all six arms. With 51 calibration items the finite-sample target is ⌈52·0.9⌉/51 = 0.922, so the observed values are exactly the conservative coverage theory predicts; the ±0.02 band assumed a larger calibration set. |
| H5 | Marginal calibration leaves ≥ 1 subject with ≥ 30 items below 0.85; Mondrian lifts every such subject to ≥ 0.88 | **First clause not held; second held** | Only Pathology has ≥ 30 items (32). Marginal LAC coverage on Pathology: 0.883 / 0.861 / 0.891 (0.5B), 0.921 / 0.901 / 0.866 (1.5B): four arms below 0.90, none below 0.85. Mondrian: 0.944–0.951 in every arm. |
| H6 | At α = 0.10 the best model answers alone on < 50% | **Held** | Singleton rate (LAC, marginal) 0.038–0.170 for arms ≤ 1.5B; 0.185 for the 3B arm. |
| H7 | NF4 vs reference: accuracy within 2 pp but ECE Δ ≥ 0.03 or singleton-rate Δ ≥ 5 pp | **Not supported as stated** | Paired Δ accuracy (quantised − reference): INT8 0.000 [−0.069, 0.069] and NF4 −0.049 [−0.176, 0.078] at 0.5B; INT8 −0.010 [−0.049, 0.029] and NF4 −0.029 [−0.088, 0.029] at 1.5B. Δ ECE: +0.036 [−0.030, 0.095] (0.5B INT8), all others within ±0.016. Singleton-rate Δ: +3.9, −3.3, −1.0, +2.8 pp. The NF4 accuracy premise fails at both sizes (−4.9 and −2.9 pp point estimates); no CI excludes zero. |
| H8 | At α = 0.10 the answer/refer decision flips for ≥ 10% of items under rotation while per-rotation coverage stays within ±0.02 of 0.90 | **First clause held; second not** | Flip rate 0.167 / 0.223 / 0.112 (0.5B), 0.230 / 0.178 / 0.297 (1.5B). Per-rotation coverage with q̂ from the original order: 0.5B FP16 0.843–0.927, INT8 0.840–0.924, NF4 0.873–0.949, 1.5B FP32 0.890–0.927, INT8 0.926–0.960, NF4 0.816–0.925. The guarantee calibrated on one option order does **not** transfer to re-ordered options for five of six arms. |
| H9 | The "answer alone when confidence ≥ p_t" policy beats both answer-all and refer-all only on a range narrower than [0.50, 0.90] | **Held, in the strongest form** | The useful range is empty for every arm: at no p_t in 0.50–0.98 does the confidence policy beat refer-all. The conformal-singleton policy is useful on [0.50, 0.62] (0.5B FP16), [0.50, 0.58] (0.5B INT8), never (0.5B NF4), [0.50, 0.88] (1.5B FP32), [0.50, 0.74] (1.5B INT8), [0.50, 0.62] (1.5B NF4). |

Summary: five hypotheses held (H1, H2, H3, H6, H9), two held in substance with a mis-set numerical band or
clause (H4, H5), and two were not supported in the form pre-registered (H7, H8). In both H7 and H8 the data point
to something the hypothesis did not anticipate (§3.1, §3.2).

## 3. Exploratory findings (not pre-registered)

### 3.1 Quantisation changes *which* answer, not the aggregate scores
Share of items on which the quantised arm gives the same top answer as its reference (original order):
0.5B INT8 0.814, 0.5B NF4 **0.392**, 1.5B INT8 0.922, 1.5B NF4 0.833. The 0.5B NF4 arm disagrees with FP16
on 61% of questions while its accuracy CI overlaps FP16's. Accuracy and ECE are blind to this; item-level
agreement is not. This is the measurement H7 should have specified.

### 3.2 Position bias is the dominant behaviour at 0.5B and the coverage guarantee breaks with it
0.5B FP16 chose position A on 66% of prompts (position-bias TVD 0.41); NF4 reduced the TVD to 0.26 but by
moving to a different position preference, not by attending to content. Because the conformal score depends on
the option order, q̂ calibrated on one order under-covers on others (down to 0.84 for 0.5B, 0.82 for 1.5B NF4).
Exchangeability holds across items, not across orderings of the same item; a deployment that shuffles
options invalidates a guarantee calibrated on fixed order.

### 3.3 The larger models are more overconfident, not better calibrated
ECE rises from 0.26–0.30 (0.5B) to 0.48–0.49 (1.5B) and 0.43 (3B); NLL from 1.7 to 3.7 and 5.7. Rotation
averaging helps every arm but leaves the 1.5B arms at ECE 0.28–0.35.

### 3.4 Optional 3B NF4 arm
Accuracy 0.549 [0.451, 0.647], consistency 0.441, TVD 0.037 (little position preference), flip rate 0.331,
per-rotation coverage 0.881–0.935, singleton rate 0.185, conformal-singleton policy useful on [0.50, 0.68].
More accurate and less position-driven than 1.5B, equally overconfident. Ran in 2.9 GB of VRAM.

## 4. What this means for a local oncology QA deployment at this scale
- None of these models can be allowed to answer unsupervised on a confidence threshold at any clinically
  plausible harm ratio; the decision curve puts every confidence policy below "refer everything".
- A conformal answer-or-refer gate is useful only over a narrow low-stakes range and only if the option order
  at deployment matches the calibration order.
- Subject-wise (Mondrian) calibration costs about 2–4 pp of singleton rate and removes the Pathology under-coverage.

## 5. Open items
- Keyword-filter audit: `data/audit_sample.csv` (100 items) awaits manual Y/N; report precision here when done.
- The precision-comparison code (`report.precision_comparison`) was written after the first results were seen;
  the computation follows the pre-registered plan (paired on items, bootstrap Δ) but its timing is logged as a deviation.
- Sample size: a train-split run (7,657 oncology items available) would shrink CIs to about ±1.5 pp but is a
  protocol change; decide before running.
