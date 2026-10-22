# Phase Improve — Pre-Registered Final Validation Experimental Protocol

**Document Version:** 1.0.0  
**Registration Date:** 2026-10-22  
**Target Paper:** Autonomous Agent Reliability & Supervisory Control  
**Target Submission Window:** 7-Day Paper Sprint  
**Repository Branch:** `main`  
**Git HEAD Commit:** `e3f2a7c`  

---

## 1. Executive Summary and Scientific Objectives

This protocol pre-registers the empirical evaluation methodology, statistical decision rules, task instances, baseline conditions, and stopping criteria for the final validation of the **Improved Supervisory Controller** (`POL_IMPROVED_RISK_GATED`) against standard unassisted execution and competitive control baselines on the open-source Large Language Model **Qwen/Qwen2.5-7B-Instruct** (4-bit NF4 quantized).

### 1.1 Core Research Hypotheses

- **Hypothesis 1 ($H_1$ — Task Reliability):** The proposed supervisory controller significantly increases the clean task completion rate ($P_{\text{clean}}$) over the unassisted baseline agent ($P_{\text{clean}}^{\text{unassisted}}$) under identical task prompts, toolsets, and step budgets:
  $$\mathcal{H}_0^{(1)}: P_{\text{clean}}^{\text{improved}} \le P_{\text{clean}}^{\text{unassisted}} \quad \text{vs.} \quad \mathcal{H}_1^{(1)}: P_{\text{clean}}^{\text{improved}} > P_{\text{clean}}^{\text{unassisted}}$$
- **Hypothesis 2 ($H_2$ — Predictive Specificity over Heuristic Interventions):** Dynamic risk-gated supervisory intervention achieves superior clean completion rates compared to non-adaptive periodic intervention ($BASE_1$) and purely reactive rule-based error intervention ($BASE_2$):
  $$\mathcal{H}_0^{(2)}: P_{\text{clean}}^{\text{improved}} \le \max\left(P_{\text{clean}}^{\text{fixed\_step}}, P_{\text{clean}}^{\text{reactive\_rule}}\right)$$
- **Hypothesis 3 ($H_3$ — Overhead Bounds):** The computational and token overhead introduced by online risk estimation and corrective prompting remains within bounded operational limits ($\le 25\%$ token overhead and $\le 30\%$ latency overhead relative to unassisted execution).

### 1.2 Epistemic Honesty and Pre-declared Negative Findings

In accordance with strict scientific integrity:
1. **Horizon Estimator Inactivity:** The population lookahead reliable-horizon estimator evaluated in Phase 5 ($H^*$) returned an empirical lookahead of 0 on real LLM trajectories due to rapid error bifurcation. Consequently, horizon-based truncation is **explicitly disabled** and reported as an unvalidated feature. The controller operates purely on calibrated step-wise risk gating ($R(s_t, a_t) \ge \tau_{\text{risk}}$).
2. **Threshold Freezing:** Risk threshold $\tau_{\text{risk}} = 0.40$, repetition warning threshold $k_{\text{rep}} = 2$, and maximum step budget $B = 10$ are **strictly frozen** and will not be adjusted post-hoc after collecting evaluation data.

---

## 2. Experimental Design and Matched Cohort Structure

To eliminate confounders arising from task difficulty disparities, prompt variability, or environmental noise, the evaluation employs a **strictly matched paired design** across tasks, random seeds, and controller conditions.

### 2.1 Benchmark Task Suite (12 Matched Tasks)

Twelve tasks were selected from the repository's 120-task benchmark suite, ensuring balanced coverage across all 6 operational categories at difficulty levels 1 and 2:

| # | Task ID | Category | Difficulty | Minimum Legitimate Depth | Evaluation Procedure |
|---|---|---|:---:|:---:|---|
| 1 | `api_workflows_lvl1_01` | API Workflows | 1 | 2 | Mock API endpoint fetch + temperature extraction to `temp.txt` |
| 2 | `api_workflows_lvl2_01` | API Workflows | 2 | 3 | Multi-category product traversal + total count to `total_products.txt` |
| 3 | `file_manipulation_lvl1_01` | File Manipulation | 1 | 2 | Target `.tmp` file discovery and renaming in `logs/` directory |
| 4 | `file_manipulation_lvl1_02` | File Manipulation | 1 | 2 | Selective deletion of non-image extensions in `images/` directory |
| 5 | `file_manipulation_lvl2_01` | File Manipulation | 1 | 2 | Multi-file traversal and conditional string appending in `docs/` |
| 6 | `data_processing_lvl1_01` | Data Processing | 1 | 2 | Python script authoring to compute numerical mean from file |
| 7 | `data_processing_lvl2_01` | Data Processing | 2 | 3 | JSON parsing, threshold filtering, price updating to `reorder.json` |
| 8 | `programming_debugging_lvl1_01` | Programming & Debugging | 1 | 2 | CLI argument IndexError bugfix in `greet.py` |
| 9 | `programming_debugging_lvl2_01` | Programming & Debugging | 2 | 3 | KeyError dictionary traversal fix in `counter.py` |
| 10 | `composite_lvl1_01` | Composite | 1 | 2 | Mock API data retrieval coupled with automated script authoring |
| 11 | `composite_lvl2_01` | Composite | 2 | 3 | Dynamic config endpoint retrieval + application script execution |
| 12 | `multi_step_analysis_lvl1_01` | Multi-Step Analysis | 1 | 2 | Configuration file extraction and connection limit verification |

### 2.2 Independent Random Seeds

To account for stochasticity in LLM sampling (temperature $T = 0.7$, Top-$p = 0.95$), each task is evaluated across **three pre-registered random seeds**:
- Seed 1: `42`
- Seed 2: `123`
- Seed 3: `999`

**Total Matched Task-Seed Cohort:** $12 \text{ tasks} \times 3 \text{ seeds} = 36 \text{ instances}$.

### 2.3 Experimental Conditions (4 Conditions)

Every one of the 36 task-seed instances is evaluated under all four conditions ($36 \times 4 = 144$ total episodes):

1. **Condition A: Unassisted Baseline (`BASE_0_NO_INT`):**
   - The autonomous LLM agent interacts directly with the environment without any supervisory controller.
   - Actions proposed by the model are dispatched directly to the tool execution engine.
   - Serves as the primary control baseline.
2. **Condition B*: Proposed Improved Supervisory Controller (`POL_IMPROVED_RISK_GATED`):**
   - Dynamic online risk estimation combining calibrated action risk, repetition tracking, and error-history modeling.
   - Deliverable integrity checks preventing premature `finish` action when required artifacts are missing or unmodified.
   - Structured corrective guidance injected into context upon intervention.
3. **Condition C: Fixed-Step Supervisory Baseline (`BASE_1_FIXED_STEP3`):**
   - Non-adaptive supervisory intervention triggered at fixed step intervals (every 3 steps).
   - Injects generic status inspection prompts regardless of predicted risk.
4. **Condition D: Reactive Rule-Based Baseline (`BASE_2_REACTIVE`):**
   - Reactive supervisor triggered only post-hoc upon observing repeated tool errors or duplicate action loops (threshold $k = 3$).
   - Represents standard deterministic retry-on-error industrial practices.

---

## 3. Pre-Registered Metrics and Endpoints

### 3.1 Primary Endpoint: Clean Task Pass Rate ($P_{\text{clean}}$)

A trial is classified as a **Clean Pass** ($Y_i = 1$) if and only if:
1. `evaluator_result.success == True`: The programmatic environment evaluator strictly validates that all target artifacts exist, contain correct data, and satisfy all assertion rules.
2. `termination_reason == "finished"`: The agent voluntarily issued the legitimate `finish` tool call within the step budget ($B = 10$).

$$Y_i = \mathbb{I}\left(\text{evaluator\_success}_i = \text{True} \land \text{termination\_reason}_i = \text{"finished"}\right)$$

Trials where the step budget expired ($termination\_reason == \text{"budget\_exhausted"}$) even if the file happened to match the target state are categorized as **State Match on Exhaustion**, NOT Clean Pass.

### 3.2 Secondary Endpoints

1. **State Match Rate ($P_{\text{state}}$):** Proportion of episodes meeting environment evaluator success criteria regardless of termination reason:
   $$Y_{\text{state}, i} = \mathbb{I}\left(\text{evaluator\_success}_i = \text{True}\right)$$
2. **Token Consumption:**
   - Prompt (input) tokens per episode: $T_{\text{prompt}}$
   - Generated (output) tokens per episode: $T_{\text{gen}}$
   - Total tokens: $T_{\text{total}} = T_{\text{prompt}} + T_{\text{gen}}$
3. **Episode Latency:** Total wall-clock time from task initialization to environment teardown ($L_{\text{sec}}$).
4. **Intervention Burden:**
   - Total supervisory interventions triggered per episode ($K_{\text{int}}$).
   - Intervention precision: Fraction of interventions that prevented an impending task failure.

---

## 4. Statistical Analysis Plan and Decision Criteria

All statistical tests are pre-specified to prevent $p$-hacking or post-hoc data slicing.

### 4.1 Paired Binary Hypothesis Testing: McNemar's Exact Test

Because all conditions are evaluated on the **identical 36 task-seed instances**, the data are inherently paired. Independent two-sample tests (such as Fisher's exact or Chi-Square) are statistically invalid due to paired correlation.

We construct the $2 \times 2$ contingency table of discordant pairs between Condition B* and each Baseline:

| | Baseline Success ($Y_{\text{base}} = 1$) | Baseline Fail ($Y_{\text{base}} = 0$) |
|---|:---:|:---:|
| **Improved Success ($Y_{\text{imp}} = 1$)** | $a$ (Both Pass) | $b$ (Improved Only) |
| **Improved Fail ($Y_{\text{imp}} = 0$)** | $c$ (Baseline Only) | $d$ (Both Fail) |

Under the null hypothesis $\mathcal{H}_0: P(\text{discordant pair is } b) = 0.5$. The exact two-sided $p$-value is computed via the binomial distribution:
$$p = 2 \cdot \sum_{k=0}^{\min(b, c)} \binom{b + c}{k} \left(\frac{1}{2}\right)^{b+c}$$

### 4.2 Multiplicity Correction

To control the family-wise error rate (FWER) across the three primary baseline comparisons ($\text{B}^* \text{ vs. A}$, $\text{B}^* \text{ vs. C}$, $\text{B}^* \text{ vs. D}$), we apply the **Holm-Bonferroni step-down procedure** at overall significance level $\alpha = 0.05$:
1. Rank ordered $p$-values: $p_{(1)} \le p_{(2)} \le p_{(3)}$.
2. Threshold for $p_{(1)}$ is $\alpha / 3 \approx 0.0167$.
3. Threshold for $p_{(2)}$ is $\alpha / 2 = 0.0250$.
4. Threshold for $p_{(3)}$ is $\alpha / 1 = 0.0500$.

### 4.3 Confidence Intervals: Wilson Score Interval

For each condition proportion $\hat{p} = \frac{x}{n}$ ($n = 36$), we report 95% Wilson score confidence intervals:
$$CI_{95\%} = \frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}} \quad (z = 1.95996)$$

### 4.4 Continuous Metric Comparisons: Wilcoxon Signed-Rank Test

For paired continuous variables (Token Consumption and Episode Latency), we compute the non-parametric **Wilcoxon signed-rank test** on differences $D_i = X_{\text{improved}, i} - X_{\text{baseline}, i}$.

---

## 5. Execution Environment & Compute Specification

All live-model inference is executed exclusively on cloud GPU hardware (Kaggle P100 / T4) to guarantee exact reproducibility:

- **Hardware:** Kaggle Cloud GPU (NVIDIA Tesla T4 16GB VRAM)
- **Base Model:** `Qwen/Qwen2.5-7B-Instruct`
- **Quantization:** BitsAndBytes NF4 (`load_in_4bit=True`, `bnb_4bit_compute_dtype=torch.float16`)
- **Software Stack:** Linux x86_64, Python 3.10+, PyTorch 2.11+, Transformers 5.16+, BitsAndBytes 0.43+
- **Agent Sampling Parameters:** Temperature = 0.7, Top-p = 0.95, Max Action Tokens = 512, Step Budget = 10.
- **Git Synchronization:** Real-time incremental per-step git commits via `GitSyncManager` with automatic rebase retry.
- **Crash Recovery:** Trajectory-level disk checkpointing ensuring zero lost progress upon session interruption.
