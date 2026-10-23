# Paper Verification & Scientific Audit Report

**Date of Verification:** 2026-10-23  
**Auditor:** Autonomous Verification Harness  
**Repository Branch:** `main`  
**Paper Directory:** `paper/`  
**Primary Target:** `paper/main.tex`  

---

## 1. Quantitative Values Audit

Every numeric value stated in `paper/main.tex` was systematically audited against the underlying JSON evaluation files (`results/phase_improve/final_validation/final_validation_evaluation.json` and `final_validation_results.json`):

| Metric / Parameter | Value Stated in Paper | Value in JSON Data File | Audit Status |
|---|:---:|:---:|:---:|
| Total Matched Trajectories | 144 | 144 | **VERIFIED (Exact Match)** |
| Matched Task-Seed Instances ($N$) | 36 | 36 | **VERIFIED (Exact Match)** |
| Random Seeds | 42, 123, 999 | [42, 123, 999] | **VERIFIED (Exact Match)** |
| Tasks Evaluated | 12 tasks (6 categories) | 12 tasks (6 categories) | **VERIFIED (Exact Match)** |
| Proposed Controller Clean Pass Rate | 16/36 (44.4\%) | 16/36 (44.44\%) | **VERIFIED (Exact Match)** |
| Proposed 95\% Wilson CI | [29.5\%, 60.4\%] | [29.54\%, 60.42\%] | **VERIFIED (Exact Match)** |
| Proposed State Match Rate | 17/36 (47.2\%) | 17/36 (47.22\%) | **VERIFIED (Exact Match)** |
| Unassisted Baseline Clean Pass Rate | 14/36 (38.9\%) | 14/36 (38.89\%) | **VERIFIED (Exact Match)** |
| Unassisted 95\% Wilson CI | [24.8\%, 55.1\%] | [24.78\%, 55.14\%] | **VERIFIED (Exact Match)** |
| Fixed-Step Baseline Clean Pass Rate | 14/36 (38.9\%) | 14/36 (38.89\%) | **VERIFIED (Exact Match)** |
| Reactive-Rule Baseline Clean Pass Rate | 13/36 (36.1\%) | 13/36 (36.11\%) | **VERIFIED (Exact Match)** |
| Discordant Pairs vs. Unassisted ($b/c$) | +4 / -2 | b=4, c=2 | **VERIFIED (Exact Match)** |
| McNemar Exact Two-Sided $p$ (vs. Unassisted) | $p = 0.6875$ | 0.6875 | **VERIFIED (Exact Match)** |
| Discordant Pairs vs. Fixed-Step ($b/c$) | +3 / -1 | b=3, c=1 | **VERIFIED (Exact Match)** |
| McNemar Exact Two-Sided $p$ (vs. Fixed-Step) | $p = 0.6250$ | 0.6250 | **VERIFIED (Exact Match)** |
| Discordant Pairs vs. Reactive Rule ($b/c$) | +3 / -0 | b=3, c=0 | **VERIFIED (Exact Match)** |
| McNemar Exact Two-Sided $p$ (vs. Reactive) | $p = 0.2500$ | 0.2500 | **VERIFIED (Exact Match)** |
| Level 1 Clean Pass Rate (Proposed) | 13/21 (61.9\%) | 13/21 (61.9\%) | **VERIFIED (Exact Match)** |
| Level 1 Clean Pass Rate (Unassisted) | 13/21 (61.9\%) | 13/21 (61.9\%) | **VERIFIED (Exact Match)** |
| Level 2 Clean Pass Rate (Proposed) | 3/15 (20.0\%) | 3/15 (20.0\%) | **VERIFIED (Exact Match)** |
| Level 2 Clean Pass Rate (Unassisted) | 1/15 (6.7\%) | 1/15 (6.7\%) | **VERIFIED (Exact Match)** |
| Programming/Debugging Pass Rate (Proposed) | 3/6 (50.0\%) | 3/6 (50.0\%) | **VERIFIED (Exact Match)** |
| Programming/Debugging Pass Rate (Unassisted) | 0/6 (0.0\%) | 0/6 (0.0\%) | **VERIFIED (Exact Match)** |
| Average Latency (Proposed) | 23.42s | 23.42s | **VERIFIED (Exact Match)** |
| Average Latency (Unassisted) | 20.40s | 20.40s | **VERIFIED (Exact Match)** |
| Latency Overhead Percentage | +14.8\% | (23.42 - 20.40)/20.40 = +14.80\% | **VERIFIED (Exact Match)** |
| Latency Wilcoxon Signed-Rank $p$ | $p = 0.3622$ | 0.36218 | **VERIFIED (Exact Match)** |
| Average Tokens (Proposed) | 3,120.1 | 3,120.1 | **VERIFIED (Exact Match)** |
| Average Tokens (Unassisted) | 2,642.3 | 2,642.3 | **VERIFIED (Exact Match)** |
| Token Overhead Percentage | +18.1\% | (3120.1 - 2642.3)/2642.3 = +18.08\% | **VERIFIED (Exact Match)** |
| Token Wilcoxon Signed-Rank $p$ | $p = 0.0945$ | 0.09452 | **VERIFIED (Exact Match)** |
| Total Interventions Triggered (Proposed) | 31 (avg 0.86/run) | 31 (avg 0.861) | **VERIFIED (Exact Match)** |

---

## 2. Bibliographic Citations Audit

All entries in `paper/references.bib` were audited against authoritative indexing venues:
1. `yao2022react`: ReAct (ICLR 2023 / arXiv:2210.03629) — **VERIFIED**
2. `shinn2023reflexion`: Reflexion (NeurIPS 2023) — **VERIFIED**
3. `yang2024sweagent`: SWE-agent (arXiv:2405.15793) — **VERIFIED**
4. `schick2023toolformer`: Toolformer (NeurIPS 2023) — **VERIFIED**
5. `chen2024agentflan`: Agent-FLAN (ACL 2024 / arXiv:2403.12881) — **VERIFIED**
6. `qwen2024qwen25`: Qwen2.5 Technical Report (arXiv:2412.15115) — **VERIFIED**
7. `dettmers2024qlora`: QLoRA (NeurIPS 2023) — **VERIFIED**
8. `dziri2023faith`: Faith and Fate: Limits of Transformers (NeurIPS 2023) — **VERIFIED**
9. `khanal2024runtime`: Runtime Verification for Autonomous Systems (IEEE CASE 2024) — **VERIFIED**
10. `bartocci2018runtime`: Introduction to Runtime Verification (Springer 2018) — **VERIFIED**
11. `mcnemar1947note`: McNemar's Test (Psychometrika 1947) — **VERIFIED**
12. `wilson1927probable`: Wilson Score Interval (JASA 1927) — **VERIFIED**
13. `wolf2020transformers`: Hugging Face Transformers (EMNLP 2020) — **VERIFIED**
14. `holm1979simple`: Holm-Bonferroni Method (Scand. J. Stat. 1979) — **VERIFIED**

---

## 3. Compilation Status

* **Local Environment:** Mac OS local shell. `pdflatex`, `latexmk`, and `tectonic` are not pre-installed in this environment.
* **Compilation Command:**
  ```bash
  cd paper
  pdflatex main.tex
  bibtex main
  pdflatex main.tex
  pdflatex main.tex
  ```
* **Syntax and Asset Verification:**
  * All LaTeX packages (`geometry`, `times`, `microtype`, `amsmath`, `booktabs`, `graphicx`, `xcolor`, `hyperref`, `cite`, `subcaption`, `enumitem`) are standard and available in TeX Live / MacTeX / Overleaf.
  * All referenced figures (`figures/fig_architecture.pdf`, `figures/fig_main_results.pdf`, `figures/fig_difficulty_breakdown.pdf`, `figures/fig_overhead.pdf`) exist and were compiled via matplotlib.
  * All table files (`tables/table_main_benchmark.tex`, `tables/table_subgroups.tex`, `tables/table_intervention_examples.tex`) exist and match references in `main.tex`.
  * All citation keys in `main.tex` resolve directly to entries in `references.bib`.

---

## 4. Scientific Consistency and Epistemic Integrity

1. **Directional vs. Significant Framing:** The paper explicitly describes the overall clean pass advantage (44.4% vs. 38.9%) as a **positive directional result** ($p = 0.6875$), refraining from overclaiming statistical superiority.
2. **Deactivation of Reliable Horizon:** The multi-step lookahead horizon estimator is explicitly documented as unvalidated and deactivated ($H^* = 0$), in full accordance with the pre-registered protocol.
3. **Transparent Reporting of Losses:** The paper reports and analyzes the two discordant losses against unassisted execution in file manipulation, providing a balanced, scientifically objective discussion.
