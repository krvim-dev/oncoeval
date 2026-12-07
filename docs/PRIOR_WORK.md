# Prior work and what it leaves open

Literature check done on 4 Dec 2026, before the protocol was committed. Priority: the last 90 days, then 12 months.
Sources I read in full are marked; the rest are from records and abstracts.

## The seven closest papers

| # | Paper | What it does | What it leaves open for OncoEval |
|---|---|---|---|
| 1 | Mariya (2026). *Calibration and conformal prediction for medical QA in Arabic and English.* [arXiv 2611.16821](https://arxiv.org/abs/2611.16821). Read in full. | Letter-logit scoring, temperature scaling, split conformal and selective prediction on the MedMCQA validation single-choice set (n = 2,816) with Qwen2.5-7B and Jais-7B in NF4 on a T4. Coverage within 0.006 of target in all 24 settings; sets hold 63–89% of options at 90% coverage; temperature scaling removes 82–93% of ECE; Jais answers "C" 49% of the time. | One precision only (NF4); one prompt per model; no option rotation; no net-benefit analysis; not oncology. Same scoring pipeline as OncoEval, which is why I treat the conformal part of this project as a replication. |
| 2 | Ke et al. (2025). *Correctness coverage evaluation for medical MCQA based on the enhanced conformal prediction framework.* Mathematics 13(9):1538. | Conformal prediction on MedMCQA/MedQA with Llama-3.2 and Qwen2.5 at 1–3B. | No precision comparison, no rotation, no decision-curve analysis. |
| 3 | Tian Lu (2026). *Uncertainty quantification and abstention for small language models.* DOI 10.54097/jceim.283. Record only; minor venue. | Conformal prediction with per-subject calibration on medical MCQ with three 4B-class models. At a 90% target the models abstain on more than half the questions; per-subject calibration fixes under-coverage on hard subjects but needs hundreds of labelled items per subject. | Pre-empts H5 (Mondrian by subject). Says nothing about precision or option order. |
| 4 | Machcha et al. (2026). *Knowing when to abstain: medical LLMs under clinical uncertainty* (MedAbstain). EACL 2026. [Code](https://github.com/sravanthi6m/MedAbstain), CC-BY-NC. | Conformal set size, adversarial perturbation and an explicit "I don't know" option across 25+ models on MedQA and a private AMBOSS set. An explicit abstain option raises safe abstention more than scaling or prompting does. | Protocol worth reusing; the private half of the data is not released. |
| 5 | Cocchieri et al. (2026). *LLMs (almost) never abstain under medical uncertainty* (MedQAbstain). ACL 2026. [Code](https://github.com/disi-unibo-nlp/llm-medical-abstention), no licence file. | Gold answer removed so abstaining is the only safe option; models still commit. Includes option-swapping and MedMCQA filtering scripts. | Closest existing design to position bias × abstention, but it reports abstention rates, not decision flips or set overlap under permutation. No licence, so I did not copy any code. |
| 6 | Rasmussen & Qin (2026). *When calibration depends on the scoring rule: quantized biomedical LLM classification.* [arXiv 2608.03854](https://arxiv.org/abs/2608.03854). | FP16/INT8/NF4 × four templates × two scoring rules on PubMed-RCT with Mistral-7B variants. The calibration ranking of two models reverses when the scoring rule changes while accuracy moves ≤ 1.4 pp; INT8 changes accuracy ≤ 1.1 pp; NF4 effects are heterogeneous. | Classification, not QA; 7B only. It is the reason OncoEval fixes the scoring rule in advance and reports `letter_mass`. |
| 7 | Lazem & Teahan (2026). *Do we need the largest LLMs for every clinical decision?* (CERTA). [arXiv 2610.26937](https://arxiv.org/abs/2610.26937). | Certify-or-escalate between quantized and BF16 models with conformal risk control, Mondrian by class, on 2,500 verification decisions; 11 models at 7–72B. INT8 certified 99.8–100%; NF4 model-dependent; cost down to about 26% of BF16. | Verification task, not MCQ; certifies agreement with the large model, not correctness; nothing below 7B. |

Related, used for framing only: Peng et al. 2026, *Guardrail erosion in domain fine-tuned LLMs* ([arXiv 2611.08780](https://arxiv.org/abs/2611.08780); fine-tuning lowers appropriate abstention); *Unanimously wrong* ([arXiv 2610.07570](https://arxiv.org/abs/2610.07570); 13.4% of unanimous self-consistency votes on MedQA are wrong); Boie et al. 2026, J Med Syst (verbalised-confidence ECE on MedMCQA varies threefold across specialties); Zheng et al. 2024, ICLR (LLMs are not robust multiple-choice selectors).

## The four gaps this project targets

1. **Deployment precision × safety profile on sub-4B medical MCQ.** No paper I found measures ECE, conformal set size, abstention and position bias for the *same* small model across FP16, INT8 and NF4. Closest: CERTA (7–72B, verification agreement) and Rasmussen & Qin (classification). Moderate confidence: four searches and two full texts.
2. **Stability of the answer-or-refer decision under option re-ordering.** Position-bias papers report accuracy shifts; conformal papers report marginal coverage; none I found reports decision flip rates or set overlap across permutations. Moderate confidence.
3. **Decision-curve analysis (net benefit) for LLM selective prediction.** A dedicated search returned nothing that combines DCA with LLM abstention. Moderate to high confidence.
4. **Oncology-specific evaluation of calibration and abstention.** None found. Moderate confidence.

Conformal prediction on medical MCQ with small or quantized models has been done at least three times (papers 1–3), so the conformal results in this repository are a replication on oncology items, not a contribution on their own. The contribution is the combination: precision, option order, decision stability and net benefit measured on the same model and the same items.

## Data and licensing

- MedMCQA is Apache-2.0 (Hugging Face card). The validation split is used because the test split has no public labels. The correct answer is A for about 34% of single-choice validation items (Mariya 2026 §3.1), so "always A" scores about 0.34; the four rotations put every option in every position.
- MedMCQA has been public since 2022 and is likely in the models' training data. Absolute accuracy is therefore not interpretable; comparisons across precision and rotation of the same model are.
- Qwen2.5 models are ungated on Hugging Face. Llama-3.2 needs licence acceptance; Gemma-3 needs terms acceptance. Neither was used.
- The MedQAbstain repository has no licence file; no code from it was copied. MedAbstain is CC-BY-NC.
- Oncology guideline corpora (NICE, ESMO) are not freely licensed for AI use, which is why the planned retrieval phase uses public-domain openFDA / DailyMed drug labels instead.

## Tooling checked

- Inspect AI 0.3.294 and `UKGovernmentBEIS/inspect_evals` (HEAD 1 Dec 2026; 131 evals, no `medmcqa` task; external evals go through the register, not pull requests). The Inspect task in `tasks/` is a cross-check, not a submission.
- The three prior-work repositories (Mariya, MedAbstain, MedQAbstain) are notebook or single-script level. OncoEval is packaged with unit tests.
