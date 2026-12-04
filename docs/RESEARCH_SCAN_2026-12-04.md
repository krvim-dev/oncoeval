# Healthcare AI evaluation — research & project audit (4 Dec 2026)

Scope: Section 16 tasks 1–8 of the operating brief. Evidence labels used throughout:
**[verified]** = read in full text or executed here; **[record]** = from a Consensus/alphaXiv record or search snippet (abstract-level); **[3rd-party]** = blog/aggregator, unverified; **[inference]** = my reasoning.

---

## Task 1 — Research capability audit (actual access, tested 4 Dec 2026)

| Channel | Status | Notes |
|---|---|---|
| Consensus (400M+ papers, abstracts + OA excerpts) | **Working** | 4 searches run; records carry DOI, date, venue, citations |
| alphaXiv (arXiv full text) | **Working** (connected mid-session) | Full text of 2611.16821 read; 2610.26937 and 2608.03854 retrieved |
| PubMed, bioRxiv/medRxiv, ClinicalTrials.gov connectors | Available (loaded, not yet needed) | |
| Web search | **Working** | Snippet-level only; no page fetch |
| arxiv.org, semanticscholar, pubmed.gov, openalex, crossref, huggingface.co, kaggle, linkedin, ai-evaluation.org (direct HTTP) | **Blocked** (DNS-denied in this cloud session) | Use alphaXiv/Consensus instead; HF model downloads must run on your machine |
| GitHub | **Read-only clones of public repos work**; GitHub API and push **blocked** | inspect_evals + 3 prior-work repos cloned and inspected |
| Chrome / LinkedIn / Coursera | **Not reachable** | No browser tools are exposed to this cloud session and no computer is registered for Remote Control; the earlier session that read LinkedIn ran on your desktop |
| Local compute here | 4 vCPU, 15 GB RAM, **no GPU**, Python 3.13 | Unit tests run; no model inference possible (no HF access) |

## Task 2 — Existing portfolio audit: OncoEval (`/home/user/oncoeval`)

**[verified by execution]** `pytest`: 24 passed, 1 skipped (the skipped test is a live Inspect `mockllm` run blocked by this sandbox's network; the task definition itself is unit-tested). ~1,300 lines of Python across 9 modules + Inspect task + 6 test files. **Not a git repository yet. No model has been run. `data/` and `results/` are empty.**

| Component | Status |
|---|---|
| MedMCQA loading + oncology keyword filter + manual audit export | Implemented, unit-tested; **never run on real data** (HF blocked here) |
| Logit scoring over A–D with cyclic option rotations, resume support | Implemented, unit-tested with fake scorers; **`HFScorer` never executed against a real model** |
| Accuracy / Brier / NLL / ECE / risk–coverage / AURC + bootstrap CIs | Implemented, unit-tested |
| Split conformal (LAC, APS) + Mondrian-by-subject, repeated splits | Implemented, unit-tested (coverage guarantee verified on synthetic calibrated data) |
| Position-bias robustness (consistency, TVD, rotation-averaged metrics) | Implemented, unit-tested |
| **New today:** decision-curve analysis of answer-or-refer policies (`dca.py`) | Implemented, unit-tested |
| **New today:** stability of conformal decisions under option rotation (`stability.py`) | Implemented, unit-tested |
| **New today:** `--load-in-8bit` for FP16 / INT8 / NF4 comparison | Implemented; bitsandbytes path **untested** (needs CUDA) |
| Report (markdown + JSON + 4 figures) | Implemented; end-to-end run on synthetic rows only |
| Inspect task (`tasks/medmcqa_onc.py`) | Implemented; dataset build unit-tested |
| Pre-registration protocol | Draft; must be rewritten in your words and committed before any run |

**Verdict:** a working evaluation *harness*, not a study. The original scoping (conformal + Mondrian on oncology MCQ) is now a replication — see Task 3, development 2.

---

## Task 3 — Research scan (priority: last 90 days; then 12 months)

### A. Executive intelligence summary — five developments that matter

1. **Abstention is now a first-class evaluation axis for medical MCQA, with open code.** MedAbstain (EACL 2026; conformal sets + adversarial perturbation + explicit "I don't know"; 25+ models; code CC-BY-NC, last commit 22 Jan 2026 **[verified clone]**) and MedQAbstain (ACL 2026; gold answer removed, abstain is the only safe option; LLMs "almost never abstain"; code last commit 24 Jun 2026, **no LICENSE file [verified clone]**). Two Nov-2026 follow-ons: *Guardrail Erosion* (arXiv 2611.08780, ML4H 2026 workshop; 25 biomedical fine-tunes vs 11 base checkpoints; fine-tuning **lowers** appropriate abstention **[record]**) and *Unanimously Wrong* (NeurIPS 2026; 13.4% of unanimous self-consistency votes on MedQA are wrong; process features lift AUROC to 0.696 **[record]**).
2. **Conformal prediction on medical MCQ with small/quantized models has been replicated three times — it is no longer a contribution on its own.** Ke et al. 2025 (*Mathematics*; Llama-3.2/Qwen2.5 1–3B on MedMCQA/MedQA **[record]**); Mariya, arXiv 2611.16821 (Nov 2026; Qwen2.5-7B & Jais-7B in NF4, MedMCQA validation single-choice n=2,816; coverage within 0.006 of target in all 24 settings; sets held 63–89% of options at 90% coverage; temperature scaling removed 82–93% of ECE; Jais answered "C" 49% of the time; per-subject coverage 0.78–0.96 "exploratory" **[verified full text]**); Tian Lu, *J. Computing & Electronic Information Management*, **24 Nov 2026** (three 4B-class models; at 90% target models abstain on >50% of questions; **per-subject calibration corrects under-coverage of harder subjects but needs several hundred labelled examples per subject** **[record; minor venue]**). The Mariya repo scores letters from next-token probabilities exactly as OncoEval does.
3. **The validity of the evaluation itself is the frontier.** LiveMedBench (KDD 2026: weekly-harvested post-cutoff cases; 84% of 38 models degrade on post-cutoff items; rubric scoring agrees with physicians better than LLM-as-judge **[record]**). Rasmussen & Qin, arXiv 2608.03854 (Aug 2026): on PubMed-RCT classification the **calibration ranking of two 7B models reverses** when switching from summed to mean-token log-likelihood scoring while accuracy moves ≤1.4 pp; INT8 changed accuracy ≤1.1 pp, NF4 effects "heterogeneous" **[verified alphaXiv report]**. MedHELM in *Nature Medicine* (Jan 2026): LLM-jury vs clinician ICC 0.47, clinician–clinician 0.43 **[record]**. JAMA Netw Open (Apr 2026): differential-diagnosis failure rates >0.80 for all 21 frontier models **[record]**.
4. **Agentic clinical evaluation moved to execution-grounded EHR environments — beyond solo reach, and prompt injection is a stated gap.** PhysicianBench (May 2026 preprint; 100 long-horizon tasks, 670 checkpoints; best 46% pass@1, open-source ≤19% **[record]**); GPAgentBench-2K (EMNLP 2026; frontier models violate safety constraints in >50% of high-risk cases **[record]**); FHIR-AgentBench (public suite **[record]**); PatientAgentBench (Jul 2026). *Towards autonomous medical AI agents* (Nature 2026) tested 880 prompt-injection/social-engineering prompts **[snippet]**; MedBench v5 includes injection samples **[snippet]**. **None of the 30 agent-evaluation abstracts in the Consensus pull states tool-level prompt injection** [verified extraction].
5. **Clinical RAG evaluation is converging on layered designs that do not rely on an LLM judge alone — but corpus licensing blocks oncology guidelines.** Vollmer et al., *Diagnostics* Aug 2026 (self-controlled with/without guideline access; citation groundedness 0%→51–89%, hallucination 42%→4%, recall@5 = 92%; expert blinding failed at 98.5% recognition; pipeline openly released **[record]**); Kim et al. Nov 2025 (18 experts, 80,502 annotations: only 22% of top-16 passages relevant; RAG lowered factuality up to 6% **[record]**); *Deceptive Grounding* (Jul 2026 preprint: 8–87% entity-attribution failure, worst in medically fine-tuned models **[record]**); MedRAGChecker (EMNLP 2026 Findings; NLI + knowledge-graph claim verification **[record]**); JMIR scoping review of 157 RAG studies (Aug 2026): only 29.9% evaluate retrieval independently, LLM-judge bias controls in 36.6% **[record]**. **NICE content cannot be used for AI without written permission; ESMO guideline material is all-rights-reserved** **[search snippets of official pages]** — an oncology-guideline RAG corpus is not freely buildable; openFDA/DailyMed drug labels (US public domain) are the realistic open alternative **[inference]**.

### B. Research evidence table (strongest items; all links are the source records)

| # | Title | Authors | Date | Source | Problem | Method | Data / models | Evaluation | Finding (numbers) | Limitation | Code | Relevance | Feasible for you |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Calibration and Conformal Prediction for Medical QA in Arabic and English | Mariya | Nov 2026 (arXiv v1 ~12 Nov) | [arXiv 2611.16821](https://arxiv.org/abs/2611.16821) **[verified]** | Does confidence track correctness; do conformal sets help | Letter-logit scoring, temp scaling, split conformal, selective prediction | MedMCQA val single-choice 2,816; MedAraBench 4,927; Qwen2.5-7B, Jais-7B (NF4, T4) | ECE(15 bins), Brier, AUROC of margin, coverage, set size, AURC | Acc 0.561/0.369 (EN); ECE raw 0.386/0.242 → 0.068/0.042 scaled; 90% sets = 63–89% of options; Jais predicts C 49% | 2 models, 1 prompt each; per-subject coverage exploratory; marginal guarantee only | [GitHub](https://github.com/Mariyaaleem/arabic-english-medqa-uncertainty) (last commit 22 Nov 2026; 1 .py + notebooks) **[verified]** | Nearest prior work to OncoEval; confirms method; leaves rotation stability, DCA, quantization, oncology open | Yes — same pipeline |
| 2 | UQ and Abstention for Small LMs: review + case study | Tian Lu | 24 Nov 2026 | [Consensus record](https://consensus.app/papers/details/w:b0a7a97c-6796-4337-86ce-4ddfa083f94d/?utm_source=claude_desktop), DOI 10.54097/jceim.283 | Small models overconfident; abstention on device | Conformal; per-subject calibration | Medical MCQ; three 4B-class models | Coverage, abstention rate | >50% abstention at 90% target; per-subject calibration fixes hard subjects but needs 100s of labels/subject | Minor venue; details not read | not stated | Directly pre-empts OncoEval H5 (Mondrian by subject) | — |
| 3 | Knowing When to Abstain (MedAbstain) | Machcha et al. | EACL 2026 (arXiv Jan 2026) | [ACL Anthology](https://aclanthology.org/2026.eacl-long.291/) | Models fail to abstain under uncertainty | Conformal set size + perturbations + explicit abstain option | MedQA (open) + AMBOSS (private); 25+ open/closed models | Set size, abstention rate | Explicit abstain option raises safe abstention far more than scaling or prompting | AMBOSS not released | [GitHub](https://github.com/sravanthi6m/MedAbstain) CC-BY-NC; last commit 22 Jan 2026 **[verified]** | Protocol to reuse; baseline median appropriate abstention 8.3% (per Guardrail Erosion) | Yes (open subset) |
| 4 | LLMs (Almost) Never Abstain Under Medical Uncertainty (MedQAbstain) | Cocchieri et al. | ACL 2026 | [ACL](https://consensus.app/papers/details/w:9eae1fac-5b94-4899-a991-991b104e1a3c/?utm_source=claude_desktop) | Overcommitment | Remove gold answer, add "I abstain" | Repurposed MedMCQA/MedQA/AfriMedQA; HF dataset | Abstention rate, ECE, Brier, AUC | Abstention weakly coupled to calibration; medical fine-tunes better calibrated but still commit | — | [GitHub](https://github.com/disi-unibo-nlp/llm-medical-abstention) last commit 24 Jun 2026; **no LICENSE file** **[verified]** | Has `swap_options.py` and `filter_medmcqa.py` — closest to a position-bias × abstention design | Yes |
| 5 | Guardrail Erosion in Domain Fine-Tuned LLMs | Peng et al. | Nov 2026 (ML4H ws) | [arXiv 2611.08780](https://arxiv.org/abs/2611.08780) | Fine-tuning erodes abstention | Paired audit, MedAbstain + ClinDet-Bench | 25 fine-tunes vs 11 bases | Appropriate-abstention rate | Fine-tuned models abstain less on ambiguous items | Code not found | not found | Supports testing base vs medical fine-tune (e.g., Qwen vs MedPsy) | Yes |
| 6 | Unanimously Wrong (ProbeGuard) | — | NeurIPS 2026 (arXiv Oct 2026) | [arXiv 2610.07570](https://arxiv.org/abs/2610.07570) | Consensus ≠ correctness | Process features + counter-evidence probe + Learn-then-Test | MedQA, MedXpertQA | AUROC, selective risk | 13.4% of unanimous votes wrong on MedQA; 79% on MedXpertQA; AUROC 0.696 | Needs sampling (cost) | not checked | Shows self-consistency is a weak safeguard | Partly (sampling cost on CPU) |
| 7 | When Calibration Depends on the Scoring Rule (quantized biomedical LLMs) | Rasmussen & Qin | Aug 2026 | [arXiv 2608.03854](https://arxiv.org/abs/2608.03854) **[verified report]** | Are calibration comparisons stable | FP16/INT8/NF4 × 4 templates × 2 scoring rules | PubMed-RCT 2,000 sentences; Mistral-7B base/Instruct/BioMistral | ECE, Brier, NLL, macro-F1 | Calibration ranking reverses with scoring rule; INT8 Δacc ≤1.1 pp; NF4 heterogeneous | Classification, not QA; exploratory prompt selection | not stated | Methodological warning: report scoring choice; quantization effects are model-specific | Yes (same bnb stack) |
| 8 | Do We Need the Largest LLMs for Every Clinical Decision? (CERTA) | Lazem & Teahan | 17 Oct 2026 | [arXiv 2610.26937](https://arxiv.org/abs/2610.26937) **[verified excerpts]** | When may a quantized model replace BF16 | Certify-or-escalate via conformal risk control, Mondrian by class | 2,500 verification decisions (PMC-Patients); 11 models 7–72B | Certified coverage, agreement, cost | INT8 certified 99.8–100%; NF4 model-dependent; cost to ~26% of BF16 | 7–72B only; verification task, not MCQ; certifies agreement, not correctness | not checked | Methodological template; leaves sub-4B MCQ calibration under quantization open | No (72B) |
| 9 | LiveMedBench | Yan et al. | KDD 2026 | [DOI 10.1145/3770855.3817579](https://consensus.app/papers/details/w:58fd6167-3556-444d-b1fb-2ac49c6e6b98/?utm_source=claude_desktop) | Contamination | Weekly post-cutoff cases, rubric eval | 2,756 cases, 38 models | Rubric score | Best model 39.2%; 84% of models degrade post-cutoff | — | [GitHub](https://github.com/ZhilingYan/LiveMedBench/) | Contamination control idea for MedMCQA | Partly |
| 10 | MedHELM | Bedi et al. | Nat Med, Jan 2026 | [DOI 10.1038/s41591-025-04151-2](https://consensus.app/papers/details/w:a735036a-900c-4b2e-92cd-80795c1810b5/?utm_source=claude_desktop) | Exam scores ≠ practice | 121 tasks, LLM jury | 9 frontier models | Win rate, ICC | Jury–clinician ICC 0.47 vs 0.43 clinician–clinician | — | leaderboard | Judge-validity reference | — |
| 11 | Self-Controlled Benchmark of RAG on Clinical Guideline Questions | Vollmer et al. | Aug 2026 | [Diagnostics](https://consensus.app/papers/details/w:b0f38f30-e11b-4d4b-a9c1-df643e29c45b/?utm_source=claude_desktop) | RAG value with bias control | Paired with/without guideline; deterministic log metrics | 50 S3-guideline questions; 6 LLMs | Groundedness, recall@5, hallucination, Likert | Groundedness 0→51–89%; hallucination 42→4%; blinding failed (98.5% recognised) | One guideline; 24–120B models | pipeline released | Design template for Phase-2 RAG eval | Partly (models too big) |
| 12 | Rethinking RAG for Medicine (expert evaluation) | Kim et al. | Nov 2025 preprint | [arXiv 2511.06738](https://consensus.app/papers/details/w:738cfd47-5b29-4e83-aeaa-0e1d416e06ca/?utm_source=claude_desktop) | Does RAG ground answers | Stage-wise expert annotation | 200 queries, 80,502 annotations; GPT-4o, Llama-3.1-8B | Passage relevance, selection P/R, factuality | 22% of top-16 passages relevant; RAG lowered factuality ≤6% | Expert cost | not stated | Layered RAG metrics to copy | Partly |
| 13 | Deceptive Grounding | Caruzzo et al. | Jul 2026 preprint | [arXiv 2607.09349](https://consensus.app/papers/details/w:50528a1b-a242-4f84-92b2-167486e69b84/?utm_source=claude_desktop) | Evidence about the wrong entity | Factorial benchmark + production audit | 13 models; 740 drug–disease pairs | DG rate, verifier P/R | DG 8–87%; medical fine-tunes up to 86.7%; verifier 97.0% P / 98.7% R | Preprint, 0 citations | not stated | Cheap, high-value RAG check for oncology drugs | Yes (idea) |
| 14 | MedRAGChecker | Ji et al. | EMNLP 2026 Findings | [DOI 10.18653/2026.findings-emnlp.399](https://consensus.app/papers/details/w:fe9ee57b-cb18-4ab3-ba5f-c01eadacc1e8/?utm_source=claude_desktop) | Claim-level support | NLI + KG, distilled small verifiers | 4 biomedical QA sets | Faithfulness, under-evidence, contradiction rates | Flags unsupported claims; no numbers in abstract | Release unclear | ? | Non-LLM-judge verifier design | Partly |
| 15 | PhysicianBench | Liu et al. | May 2026 preprint | [arXiv 2605.02240](https://consensus.app/papers/details/w:37939343-1f87-4746-88f0-8d6263855d54/?utm_source=claude_desktop) | Long-horizon EHR agents | 100 tasks, 670 checkpoints, real APIs | 13 agents | pass@1 | Best 46%; open-source ≤19% | Real records | unclear | Capstone-scale reference | No |
| 16 | GPAgentBench-2K | Chen et al. | EMNLP 2026 | [DOI 10.18653/2026.emnlp-main.644](https://consensus.app/papers/details/w:48346ce5-ad3e-4a15-906e-2653e1359661/?utm_source=claude_desktop) | Safety in constrained action space | Constrained-MDP; abstention as outcome | 16 LLMs | Constraint violation rate | >50% violations in high-risk cases | Release unclear | ? | Abstention-as-action framing | Partly |
| 17 | MEDIC | Kanithi et al. | TMLR Jul 2026 | [arXiv 2409.07314](https://consensus.app/papers/details/w:b6fec2ff-ab02-4869-8afb-787ee93dfbd6/?utm_source=claude_desktop) | Safety/utility indicators | Cross-examination hallucination metric | leaderboard | Refusal vs error-detection | Passive safety (refusal) ≠ active safety (error detection) | — | leaderboard | Refusal is not safety | Partly |
| 18 | Calibration of Self-Reported Confidence in Medical QA | Boie et al. | J Med Syst, Jun 2026 | [DOI 10.1007/s10916-026-02430-0](https://consensus.app/papers/details/w:86d3a562-b6dc-4965-aae8-69283090cbcd/?utm_source=claude_desktop) | Verbalised confidence | 12,000 MedMCQA responses, 6 frontier models | ECE by specialty | ECE 0.06–0.127; specialty spread 0.041–0.141 (3×) | Verbalised, not logit | — | Specialty heterogeneity motivates subject-conditional reporting | — |
| 19 | Assessing safety and trustworthiness of LLMs in medicine (MedGuard-Bench) | Yang et al. | Commun Med, Sep 2026 | [DOI 10.1038/s43856-026-01881-3](https://consensus.app/papers/details/w:d511ddad-f6c8-4f27-8e8b-23c22effa637/?utm_source=claude_desktop) | Five safety principles | 1,000 expert-verified items, 16 LLMs | — | Models "generally perform poorly" | No numbers in abstract | ? | Safety taxonomy | Partly |
| 20 | Red-Teaming Medical AI | — | medRxiv Feb 2026 | [medRxiv](https://www.medrxiv.org/content/10.64898/2026.02.26.26347212v1) | Guardrail attacks | 160 adversarial prompts | — | Attack success | ~86% full refusal; 6.9% ASR | Repo name inconsistent; `tekram/medical-ai-red-teaming` **not found on GitHub [verified]** | ? | Small red-team set if located | Partly |

### C. Industry & repository intelligence

| Item | Verified fact | Implication |
|---|---|---|
| `UKGovernmentBEIS/inspect_evals` | HEAD 1 Dec 2026; **131 evals**; has `healthbench` (judge default `openai/gpt-4o-mini`, configurable to any Inspect model incl. local), `healthbench_meta_eval` (judge vs physician grading, macro-F1), `medqa`, `pubmedqa`, `abstention_bench`, `agentharm`, `agentdojo`, `ipi_coding_agent`, `sycophancy`, `strong_reject`, `xstest`, `mask`; **no `medmcqa`**. CONTRIBUTING: "We no longer accept code submissions for new eval implementations" — external evals go through the *Register* **[verified clone]** | OncoEval's Inspect task can be *registered*, not merged; HealthBench meta-eval with a local judge is runnable |
| Inspect AI | 0.3.294 installed here; release 1 Dec 2026 **[verified pip + snippet]** | Current |
| RAGAS | Last release v0.4.3 (13 Jan 2026), no commits since Feb 2026 **[3rd-party]** | Treat as stale; prefer deterministic metrics + DeepEval/promptfoo if a framework is needed |
| DeepEval, promptfoo | Commits Aug 2026 **[3rd-party]** | Active; both LLM-judge-centric by default |
| MedHELM leaderboard | medhelm.org updated 23 Nov 2026 **[snippet]** | — |
| HealthBench Professional | arXiv 2604.27470 (Apr 2026) **[snippet]** | — |
| MedPsy 1.7B/4B | arXiv 2611.02011, NeurIPS 2026; GGUF Q4_K_M within ~1 point of BF16 **[snippet]** | Candidate medical fine-tune for base-vs-fine-tune comparison |
| VRAM | MedGemma-4B Q4_K_M ≈ 2.3–2.8 GB weights **[3rd-party]**; Gemma-3-1B int4 0.5 GB, 4B int4 2.6 GB, BF16 8 GB **[Google official post]** | 4-bit 4B fits a 4 GB GPU at short context; FP16 4B does not |
| Prior-work repos | Mariya (22 Nov 2026), MedAbstain (22 Jan 2026, CC-BY-NC), MedQAbstain (24 Jun 2026, no LICENSE) **[verified clones]** | All small, notebook/script level — OncoEval's packaging + tests is already above this bar |
| Job market | Merck "AI Evals Engineer" lists Inspect AI, DeepEval, Ragas, LangSmith; scope includes red-team, RAG faithfulness, agent trajectories. Bask Health & Sedgwick list Ragas/DeepEval/promptfoo; healthcare experience is a nice-to-have **[snippets]** | Inspect + RAG metrics + agent traces are the named skills |
| Programme | Apply page: deadline **11 Dec 2026 23:59 AoE**; decisions 15 Jan 2027; online 1 Feb–25 Jun 2027; capstone teams of 3–4 with mentor Mar–Jun; Valencia week late May/early June subject to funding **[snippets of official page]** | Capstone = team evaluation study → your Q5 should propose a team-sized, data-accessible study |

### D. Healthcare application mapping

| Development | Clinical AI use |
|---|---|
| Abstention benchmarks (1, 3, 4, 5) | Any local LLM in an oncology workflow needs an "answer / refer" policy; these give the protocols and the baseline (median appropriate abstention ≈8%) |
| Conformal replications (2) | Confirms conformal wrappers are trustworthy but uninformative when accuracy is low — a 4B model will refer most questions; the question is *which* |
| Scoring-rule and quantization sensitivity (7, 8) | A hospital will deploy quantized models; calibration claims must be re-measured per precision and per scoring rule |
| Deceptive grounding, layered RAG metrics (11–14) | For CRDA Phase 2: measure retrieval recall, entity attribution and claim support separately; never report only a faithfulness score |
| Agent benchmarks (15, 16) | Capstone-scale; abstention-as-action and constraint violations are the right framing for registry-extraction agents |

### E. Research gaps (what I could **not** find; confidence stated)

1. **Deployment precision × safety profile on sub-4B medical MCQ** — no paper measuring ECE / conformal set size / abstention / position bias for the *same* small model across FP16, INT8, NF4. Closest: CERTA (7–72B, verification agreement) and Rasmussen & Qin (classification). *Moderate confidence (4 searches + 2 full texts).*
2. **Stability of the answer-or-refer decision under option re-ordering** — position-bias papers measure accuracy shifts; conformal papers report marginal coverage; none found that reports decision flip rates or set overlap across permutations. *Moderate confidence.*
3. **Decision-curve analysis (net benefit) for LLM selective prediction** — no retrieved source combines DCA with LLM abstention. *Moderate–high confidence (dedicated search returned nothing).*
4. **Oncology-specific evaluation of calibration/abstention** — none found. *Moderate confidence.*
5. **Tool-level prompt injection in clinical agents** — stated in no agent-benchmark abstract; exists only inside larger Nature/MedBench studies. *High confidence that it is a gap; low feasibility solo.*
6. **Local-judge meta-evaluation** — HealthBench-Psych used three API judges; no study found of small local judges vs physician grading. *Moderate confidence.*

### F. Ten candidate projects, scored (weights: HC 20, AI-eval/safety 20, novelty 15, feasibility 2–10 d 15, reproducibility 10, publication 10, career 10)

| # | Project | HC | Eval | Nov | Feas | Repro | Pub | Career | **Score** | Hardware / data / cost | Main failure point |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | **OncoEval re-scoped: "deployment knobs change the safety profile" — FP16/INT8/NF4 × calibration, conformal sets, position bias, decision stability, DCA on oncology MedMCQA, ≤4B models** | 4 | 5 | 3 | 5 | 5 | 3 | 5 | **4.30** | ≤4 GB GPU or CPU; MedMCQA Apache-2.0; $0 | bitsandbytes on Windows; small oncology N; MedMCQA contamination |
| P3 | Abstention × option order: does the "I abstain" choice flip with position? (MedQAbstain protocol, small models) | 4 | 5 | 4 | 4 | 4 | 3 | 4 | 4.10 | same as P1 | MedQAbstain has no licence file — ask authors |
| P2 | Local-judge meta-evaluation: `healthbench_meta_eval` with Qwen3-1.7B/4B, MedGemma-4B as judge vs physician grading | 5 | 5 | 3 | 3 | 4 | 3 | 4 | 4.00 | thousands of rubric judgements → days on 4 GB GPU | throughput; HealthBench download |
| P5 | Oncology drug-label RAG evaluator on openFDA/DailyMed (public domain): retrieval recall, deceptive-grounding check, evidence-withheld abstention | 5 | 4 | 3 | 4 | 4 | 2 | 4 | 3.85 | CPU embeddings OK; small generator | question-set annotation effort (yours) |
| P10 | Scoring-rule sensitivity audit of medical calibration claims (letter-logit vs option-text scoring) | 3 | 5 | 3 | 4 | 5 | 3 | 3 | 3.75 | same as P1 | incremental |
| P4 | Oncology **guideline** RAG evaluator (ESMO/NICE) | 5 | 4 | 3 | 2 | 3 | 3 | 5 | 3.65 | — | **licensing blocks the corpus** |
| P8 | Contamination probe: MedMCQA vs fresh post-cutoff oncology items | 4 | 5 | 3 | 2 | 3 | 3 | 4 | 3.55 | — | sourcing fresh items legally |
| P6 | Prompt-injection red-team of a toy clinical tool-using agent (mock FHIR tools, AgentDojo-style) | 4 | 5 | 3 | 2 | 3 | 2 | 4 | 3.45 | small model agent loops are weak | agent competence floor |
| P9 | Audit/replication of MedAbstain on GGUF sub-4B models with clinical reading of failures | 4 | 4 | 2 | 4 | 4 | 2 | 3 | 3.40 | CPU | low novelty |
| P7 | Register OncoEval's MedMCQA-oncology task in the Inspect Evals Register | 3 | 4 | 1 | 5 | 5 | 1 | 4 | 3.30 | none | — (do it anyway, 1 day) |

Scores are 1–5 judgements **[inference]**; the ordering is robust to ±1 on any single cell except P1 vs P3, which are near-ties and are merged below.

### G. Recommended immediate project — P1 (+P3 folded in)

**Working title:** *Beyond accuracy: how quantization and option order change the safety profile of small local LLMs on oncology exam questions.*

Why it beats the alternatives: (i) 80% of the harness exists and is tested; (ii) every claim is measurable on a ≤4 GB GPU or a CPU with public data and no API; (iii) the scan shows three recent replications of the *old* scope and **no** paper on the deployment-knob × decision-stability × net-benefit combination; (iv) it cites four papers from the last 60 days, which is exactly what a programme reviewer wants to see; (v) the DCA framing is yours (clinical prediction modelling) and nobody else in the pool will have it; (vi) it is honest — it replicates Mariya/Ke/Tian Lu on oncology as a *check*, then adds three measured things.

Contribution statement (use in Q3/Q5): "Conformal wrappers deliver marginal coverage (confirmed on oncology MCQ), but the *decision* a hospital acts on — answer alone or refer — can change with the model's precision and with the order options are shown. I measure that instability and express the trade-off as net benefit at clinically chosen thresholds."

### H. Implementation plan — Dec 4–11 (deadline 11 Dec 23:59 AoE)

| Day | Deliverable | Done-when |
|---|---|---|
| **Thu 4** | Repo on GitHub (you create `oncoeval`, push). Rewrite `docs/PROTOCOL.md` in your own words; **commit before any run**. Tell me GPU/RAM/OS. | Commit hash of protocol exists |
| **Fri 5** | `pip install -e ".[score,dev]"`, `oncoeval prepare`, `oncoeval audit --n 100`; smoke `oncoeval score --model Qwen/Qwen2.5-0.5B-Instruct --limit 20` | `data/medmcqa_onc.stats.json` shows N; 20 rows scored; letter_mass > 0.9 |
| **Sat 6** | Manual relevance audit of 100 items (your clinical judgement) → precision + Wilson CI. Full runs: Qwen2.5-0.5B and 1.5B in FP16 (4 rotations) | 2 result files; `oncoeval analyze` produces report |
| **Sun 7** | Quantization arm: same models in INT8 and NF4 (`--load-in-8bit` / `--load-in-4bit`; needs CUDA; otherwise skip and say so). Optional 3B/4B NF4 | 4–6 result files |
| **Mon 8** | Read `report.md`; write 1-page results note: which hypotheses held; one failure case you read as a clinician | `docs/RESULTS.md` |
| **Tue 9** | Q1–Q4 final (300 words each, your voice); Q5 capstone = Phase 2 (openFDA oncology RAG evaluator, P5); CV with repo link | drafts to me by 09:00 for cut-to-length |
| **Wed 10** | Submit application. Add results + figures to README. | Submission receipt |
| **Thu 11** | Buffer. Register the Inspect task (P7) if time. | — |

Everything that touches a model runs **on your machine**: this session cannot reach Hugging Face.

### I. Career and application impact

- **Evidence of capability, not claims:** a tested repo with a pre-registered protocol, CIs, and a documented replication of two Nov-2026 papers — reviewers can click it.
- **Named skills matched to job postings:** Inspect task (Merck), deterministic + bootstrap evaluation, abstention/selective prediction (MedAbstain, MedQAbstain families), quantized deployment (hospital reality).
- **Differentiator:** DCA/net-benefit framing and the oncology subject audit are things only a clinical-research person does.
- **Application text:** Q3 (what evaluations miss) = marginal coverage hides decision instability; Q4 (under/over-estimated risk) = "refusal ≠ safety" (MEDIC) and "fine-tuning erodes abstention" (Guardrail Erosion) — both evidence-backed; Q5 = Phase-2 RAG evaluator on public-domain drug labels, team-sized.
- **LinkedIn:** cannot be edited from here. After results exist: headline "Healthcare AI evaluation | clinical ML validation, calibration & abstention for local LLMs"; About built around the repo; fix the overlapping role dates.

### J. Risks and unresolved questions

1. **Your hardware is still unknown.** If CPU-only: run 0.5B/1.5B in fp32 (≈2–6 GB RAM); drop INT8/NF4 (bitsandbytes needs CUDA) and say so; the quantization arm becomes "planned".
2. **bitsandbytes on Windows** is uncertain **[inference]**; use WSL2 if available.
3. **Oncology subset size** is unknown until `prepare` runs; if N < 250, CIs will be ±6 pp and per-subject conformal is underpowered — report it, don't hide it.
4. **MedMCQA answer positions are skewed** (A = 33.7% in the single-choice validation set **[verified, Mariya §3.1]**) — always-A scores 0.337; rotations handle this but the README must state it.
5. **Contamination:** MedMCQA is in many training sets; absolute accuracy is uninterpretable; comparisons across precision/rotation of the *same* model are valid.
6. **Scoring-rule dependence (Rasmussen & Qin):** your calibration numbers are specific to letter-logit scoring; say so, and run `letter_mass` checks.
7. **Prior-art citation duty:** cite Mariya 2026, Ke 2025, Tian Lu 2026, Machcha 2026, Cocchieri 2026, Rasmussen & Qin 2026, Lazem & Teahan 2026 in README and protocol.
8. **Licences:** MedMCQA Apache-2.0 (per HF card, via Mariya); MedQAbstain repo has no licence file — do not copy its code.
9. **Model gating:** Llama-3.2 needs HF licence acceptance; Qwen2.5/Qwen3/Gemma-3 are ungated (Gemma needs terms acceptance).
10. **Not verified here:** `HFScorer` with a real model; chat-template `enable_thinking=False` on non-Qwen models (harmless if ignored, but check `letter_mass`).
