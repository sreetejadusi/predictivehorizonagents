# Phase 4.2 Report: Trajectory Degradation Analysis (Khanal26 RDS & GDS)

## 1. Executive Summary

In accordance with authorization for **Option C: Execute Both**, Phase 4.2 implements and evaluates the trajectory degradation metrics from *Khanal et al. (2026), "Beyond pass@1: A Reliability Science Framework for Long-Horizon LLM Agents"*, arXiv:2603.29231.

This analysis evaluates the complete, frozen Phase 4 dataset of **360 trajectories** (120 tasks $\times$ 3 independent repetitions at `temperature: 0.7`) across two strictly separated analytical tiers:

1.  **Primary Analysis — Published Pass@1-based RDS (Source-Grounded Reproduction):**
    Evaluates the Reliability Decay Slope ($\text{RDS}$) using the paper's published empirical formulation (Table 5 & Table 8) on the multi-trial bucket pass rates. Directly verified from the raw trajectory records, the linear decay slope is **$-0.1267$** ($R^2 = 0.9655$).
2.  **Secondary Analysis — Adapted Rule-Fraction GDS & RDS (Methodological Adaptation):**
    Evaluates an adapted Graceful Degradation Score ($\text{GDS}_{\text{rules}}$) and its associated decay slope ($\text{RDS}_{\text{GDS-rules}} = \mathbf{-0.1154}$) by treating existing programmatic evaluation rules as uniformly weighted subtasks. This is explicitly disclosed as an adaptation, as **94 of 120 tasks (78.3%)** have only a single terminal evaluation rule, which collapses partial credit to binary pass/fail for the majority of the suite.

All Phase 3 baselines and completed Phase 4.1 artifacts remain strictly untouched and preserved.

---

## 2. Primary Analysis: Published Pass@1-based RDS (Primary Reproduction)

### A. Formulation and Exact Derivation
In Section 3.2 and benchmark result Tables 5 and 8 of Khanal et al. (2026), the Reliability Decay Slope is operationalized as the linear regression coefficient of bucket pass rate against the integer duration bucket index $b \in \{1, 2, 3, 4\}$ (Level 1 Short to Level 4 Very Long):

$$\text{RDS}_{\text{pass@1}} = \frac{\sum_{b=1}^4 (b - \bar{b})\left(\text{pass@1}(b) - \overline{\text{pass@1}}\right)}{\sum_{b=1}^4 (b - \bar{b})^2}$$

Where:
*   $\bar{b} = \frac{1 + 2 + 3 + 4}{4} = 2.5$
*   Denominator: $\sum_{b=1}^4 (b - 2.5)^2 = (-1.5)^2 + (-0.5)^2 + (0.5)^2 + (1.5)^2 = 2.25 + 0.25 + 0.25 + 2.25 = 5.0$

### B. Underlying Empirical Data & Verification
From our 360 Phase 4 trajectories (30 unique tasks per bucket, each evaluated over $k=3$ independent trials):

| Bucket Index ($b$) | Difficulty Level | Task Count ($N_b$) | Episodes ($3 \times N_b$) | Empirical Pass Rate ($\text{pass@1}(b)$) | Standard Error ($\text{SE}$) | Variance ($\sigma^2$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | Level 1 (Short) | 30 | 90 | **0.6778** (67.8%) | $\pm 0.0758$ | 0.1723 |
| **2** | Level 2 (Moderate) | 30 | 90 | **0.5333** (53.3%) | $\pm 0.0776$ | 0.1809 |
| **3** | Level 3 (Long) | 30 | 90 | **0.3667** (36.7%) | $\pm 0.0703$ | 0.1483 |
| **4** | Level 4 (Very Long)| 30 | 90 | **0.3111** (31.1%) | $\pm 0.0677$ | 0.1374 |

### C. Step-by-Step Arithmetic Verification
*   Overall mean pass rate: $\overline{\text{pass@1}} = \frac{0.6777778 + 0.5333333 + 0.3666667 + 0.3111111}{4} = 0.4722222$
*   Bucket deviation products $(b - 2.5) \cdot (\text{pass@1}(b) - \overline{\text{pass@1}})$:
    *   $b=1$: $(-1.5) \cdot (0.6777778 - 0.4722222) = (-1.5) \cdot (+0.2055556) = -0.3083333$
    *   $b=2$: $(-0.5) \cdot (0.5333333 - 0.4722222) = (-0.5) \cdot (+0.0611111) = -0.0305556$
    *   $b=3$: $(+0.5) \cdot (0.3666667 - 0.4722222) = (+0.5) \cdot (-0.1055556) = -0.0527778$
    *   $b=4$: $(+1.5) \cdot (0.3111111 - 0.4722222) = (+1.5) \cdot (-0.1611111) = -0.2416667$
*   Numerator sum: $-0.3083333 - 0.0305556 - 0.0527778 - 0.2416667 = -0.6333333$
*   Slope: $\text{RDS}_{\text{pass@1}} = \frac{-0.6333333}{5.0} = \mathbf{-0.1267}$ (approximately $-0.128$ under coarse two-decimal roundings).

### D. Regression Quality
*   **Slope ($\text{RDS}_{\text{pass@1}}$):** **$-0.1267$**
*   **Intercept:** $0.7889$
*   **Coefficient of Determination ($R^2$):** **$0.9655$**
*   **Standard Error of Slope ($\text{SE}_{\text{slope}}$):** $0.0169$

**Interpretation:** The strong linear fit ($R^2 = 0.966$) confirms a steady, predictable decay in model capability of approximately **$12.7\%$ per difficulty level**. This provides empirical reproduction of the linear decay slope reported in Khanal26 Table 5/8.

*(Classification: Primary Source-Grounded Reproduction. Note: This metric represents the pass@1-based RDS and must not be conflated with the GDS-based RDS).*

---

## 3. Secondary Analysis: Adapted Rule-Fraction GDS & RDS (Methodological Adaptation)

### A. Adaptation Operationalization
Khanal et al. (2026) Definition 5 defines GDS as a weighted sum over discrete subtasks with criticality weights $\sum w_i = 1$. Because our task corpus lacks pre-assigned weights and dedicated milestone evaluators, we operationalized an adapted rule-fraction proxy:
1.  For each task, subtasks are defined as the programmatic assertions in `evaluation_procedure.rules` ($M = \text{len(rules)}$).
2.  Each rule is assigned uniform weight $w_i = \frac{1}{M}$.
3.  For each trajectory $\tau$:
    $$\text{GDS}_{\text{rules}}(\tau) = \frac{\max(0, M - \text{len}(\text{failures}))}{M}$$
    *(If the trajectory is fully successful, $\text{GDS}_{\text{rules}} = 1.0$. If single-rule and failed, $\text{GDS}_{\text{rules}} = 0.0$).*
4.  Per-task GDS is the mean of $\text{GDS}_{\text{rules}}$ across the 3 independent trials.
5.  Bucket GDS $\text{GDS}(b)$ is the mean across the 30 tasks in bucket $b$.
6.  The adapted slope is computed via linear regression of $\text{GDS}(b)$ against $b \in \{1, 2, 3, 4\}$.

### B. Explicit Methodological Disclosure and Structural Limitation
A strict audit of the 120 task definitions reveals that **94 of the 120 tasks (78.3%) possess only $M=1$ terminal rule** (e.g., executing a python verification script `.eval.py` that asserts all state conditions at once).
*   **Level 1:** 25 single-rule tasks / 5 multi-rule tasks (83.3% single-rule)
*   **Level 2:** 22 single-rule tasks / 8 multi-rule tasks (73.3% single-rule)
*   **Level 3:** 24 single-rule tasks / 6 multi-rule tasks (80.0% single-rule)
*   **Level 4:** 23 single-rule tasks / 7 multi-rule tasks (76.7% single-rule)

Consequently, for nearly four out of five tasks in our benchmark, $\text{GDS}_{\text{rules}}$ collapses to binary $\{0, 1\}$ evaluation. Graded partial credit is only active on the remaining 26 multi-rule tasks. This represents a major methodological limitation that must be documented in all research reporting.

### C. Empirical Results for Adapted GDS & RDS
From the 360 Phase 4 trajectories:

| Bucket Index ($b$) | Difficulty Level | Task Count ($N_b$) | Single-Rule Tasks | Mean Adapted GDS ($\text{GDS}(b)$) | Standard Error ($\text{SE}$) | Variance ($\sigma^2$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | Level 1 (Short) | 30 | 25 (83.3%) | **0.6978** | $\pm 0.0754$ | 0.1705 |
| **2** | Level 2 (Moderate) | 30 | 22 (73.3%) | **0.5967** | $\pm 0.0714$ | 0.1528 |
| **3** | Level 3 (Long) | 30 | 24 (80.0%) | **0.4026** | $\pm 0.0700$ | 0.1470 |
| **4** | Level 4 (Very Long)| 30 | 23 (76.7%) | **0.3778** | $\pm 0.0652$ | 0.1275 |

### D. Regression Quality for Adapted RDS
*   Overall mean GDS: $\overline{\text{GDS}} = 0.5187$
*   Numerator sum: $-0.5770$
*   **Slope ($\text{RDS}_{\text{GDS-rules}}$):** **$-0.1154$**
*   **Intercept:** $0.8072$
*   **Coefficient of Determination ($R^2$):** **$0.9316$**
*   **Standard Error of Slope ($\text{SE}_{\text{slope}}$):** $0.0221$

*(Classification: Methodological Adaptation. Explicitly NOT a faithful reproduction of Khanal26 Definition 5).*

---

## 4. Comparative Synthesis: Pass@1 vs. Adapted GDS

Comparing the primary reproduction against the secondary adaptation highlights key behavioral dynamics:

| Metric | Level 1 | Level 2 | Level 3 | Level 4 | Decay Slope ($\text{RDS}$) | Linear Fit ($R^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pass@1 (Primary)** | 0.6778 | 0.5333 | 0.3667 | 0.3111 | **$-0.1267$** | $0.9655$ |
| **Adapted GDS (Secondary)**| 0.6978 | 0.5967 | 0.4026 | 0.3778 | **$-0.1154$** | $0.9316$ |
| **GDS – Pass@1 Gap** | **+0.0200** | **+0.0633** | **+0.0359** | **+0.0667** | **+0.0113** (flatter) | — |

### Key Observations:
1.  **Partial Credit Softens the Decay Slope:**
    Partial credit lifts the performance score across all buckets, particularly on harder tasks where agents achieve partial milestones before crashing (e.g. Level 4 GDS is $0.378$ vs. pass rate of $0.311$). As a result, the decay slope softens slightly from $-0.1267$ to $-0.1154$ (a difference of $+0.0113$).
2.  **Muted Gap Expansion Relative to Khanal26:**
    In Khanal et al. (Table 9), the gap between GDS and pass@1 expands dramatically at long horizons (often exceeding $+0.30$), demonstrating substantial partial progress when complete execution fails. In our benchmark, the gap remains small ($+0.020$ to $+0.067$). This is a direct consequence of the structural benchmark constraint: 78.3% of our tasks feature all-or-nothing terminal assertions where partial completion is unmeasured.

---

## 5. Artifacts Created & Modified

1.  `scripts/evaluate_phase4_2_rds_gds.py`:
    Dedicated evaluation script computing both primary pass@1 RDS and secondary rule-fraction GDS/RDS directly from raw trajectory logs.
2.  `results/phase4/phase4_2_rds_gds_evaluation.json`:
    Complete machine-readable records containing per-trajectory rule outcomes, per-task pass and GDS rates, bucket summaries, and full regression parameters.
3.  `results/phase4/phase4_2_gds_rds_feasibility_report.md`:
    Pre-implementation feasibility audit documenting the absence of pre-assigned weights and evaluating adaptation options.
4.  `results/phase4/phase4_2_rds_gds_report.md`:
    This comprehensive report.

---

## 6. Integrity Confirmation

*   [x] Evaluated on all 360 Phase 4 trajectories ($120 \text{ tasks} \times 3 \text{ repetitions}$).
*   [x] Zero Phase 3 baseline data or artifacts were modified.
*   [x] Completed Phase 4.1 artifacts (`vaf_rdc_evaluation.json`, `mop_calibration.json`, `mop_final_evaluation.json`) remain unchanged.
*   [x] Zero parameter tuning or heuristic cherry-picking was performed.
*   [x] Every value was verified directly from the underlying JSON files without copying summary estimates.
*   [x] Explicit boundaries between primary reproduction and secondary adaptation are preserved.

Execution is stopped at Phase 4.2. Awaiting review and authorization before proceeding to Phase 4.3.
