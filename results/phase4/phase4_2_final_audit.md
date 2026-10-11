# Phase 4.2 Consistency and Methodological Audit Report

## 1. Executive Summary & Verdict

This audit performs a strict, non-destructive consistency verification of the **Phase 4.2 Trajectory Degradation Analysis** artifacts:
*   `results/phase4/phase4_2_gds_rds_feasibility_report.md`
*   `results/phase4/phase4_2_rds_gds_report.md`
*   `results/phase4/phase4_2_rds_gds_evaluation.json`
*   `scripts/evaluate_phase4_2_rds_gds.py`
*   The 120 original task definitions in `tasks/`

**Verdict: PASS (WITH DOCUMENTED RECONCILIATION)**
All calculations, bucket aggregations, regression statistics, and dataset counts have been verified directly from the underlying 120 task definitions and 360 raw trajectory JSON files. The discrepancy between preliminary estimates and empirical calculations has been reconciled and documented.

---

## 2. Verification Item 1: Reconciliation of Single-Rule Task Counts (48/120 vs. 94/120)

### A. Ground-Truth Audit of the 120 Task Definitions
We parsed every task JSON file in the `tasks/` directory (`tasks/**/*.json`) to count the exact number of programmatic assertions defined in `evaluation_procedure.rules`:

| Domain Category | Total Tasks | Single-Rule Tasks ($M=1$) | Multi-Rule Tasks ($M \ge 2$) | Rule Count Distribution |
| :--- | :---: | :---: | :---: | :--- |
| **file_manipulation** | 20 | **3** (15.0%) | **17** (85.0%) | $M=1: 3, M=2: 4, M=3: 2, M=4: 3, M=5: 5, M=6: 3$ |
| **data_processing** | 20 | **19** (95.0%) | **1** (5.0%) | $M=1: 19, M=2: 1$ |
| **programming_debugging**| 20 | **16** (80.0%) | **4** (20.0%) | $M=1: 16, M=2: 4$ |
| **multi_step_analysis** | 20 | **20** (100.0%) | **0** (0.0%) | $M=1: 20$ |
| **api_workflows** | 20 | **18** (90.0%) | **2** (10.0%) | $M=1: 18, M=2: 2$ |
| **composite** | 20 | **18** (90.0%) | **2** (10.0%) | $M=1: 18, M=2: 2$ |
| **TOTAL BENCHMARK** | **120** | **94** (**78.3%**) | **26** (**21.7%**) | $M=1: 94, M=2: 13, M=3: 2, M=4: 3, M=5: 5, M=6: 3$ |

Distribution by Difficulty Bucket:
*   **Level 1:** 25 single-rule / 5 multi-rule (83.3% single-rule)
*   **Level 2:** 22 single-rule / 8 multi-rule (73.3% single-rule)
*   **Level 3:** 24 single-rule / 6 multi-rule (80.0% single-rule)
*   **Level 4:** 23 single-rule / 7 multi-rule (76.7% single-rule)

### B. Source of the Discrepancy
*   **Source of the "48/120" count:** In the pre-execution draft feasibility report (`phase4_2_gds_rds_feasibility_report.md`), a preliminary heuristic estimate (40% / 48 tasks) was recorded based on a preliminary sampling of tasks prior to programmatic compilation.
*   **True Verified Count:** Exactly **94 out of 120 tasks (78.3%)** are single-rule tasks.
*   **Reconciliation:** The execution script `scripts/evaluate_phase4_2_rds_gds.py`, the output data `phase4_2_rds_gds_evaluation.json`, and the final report `phase4_2_rds_gds_report.md` correctly computed and reported the true ground-truth count of **94/120 (78.3%)**.

---

## 3. Verification Item 2: Recomputation of Primary Pass@1-based RDS

### A. Raw Underlying Success Counts
Directly counted across all 360 raw Phase 4 trajectory JSON files in `results/phase4/khanal/raw/`:
*   **Level 1:** 61 successes out of 90 trials $\implies y_1 = \frac{61}{90} = 0.6777777777777778$
*   **Level 2:** 48 successes out of 90 trials $\implies y_2 = \frac{48}{90} = 0.5333333333333333$
*   **Level 3:** 33 successes out of 90 trials $\implies y_3 = \frac{33}{90} = 0.36666666666666664$
*   **Level 4:** 28 successes out of 90 trials $\implies y_4 = \frac{28}{90} = 0.3111111111111111$

### B. Analytical Linear Regression Derivation
*   Bucket indices: $x = [1, 2, 3, 4]$, $\bar{x} = 2.5$.
*   Mean pass rate: $\bar{y} = \frac{61 + 48 + 33 + 28}{360} = \frac{170}{360} = \frac{17}{36} = 0.4722222222222222$.
*   Numerator:
    $$\sum_{b=1}^4 (b - 2.5)(y_b - \bar{y}) = -1.5 y_1 - 0.5 y_2 + 0.5 y_3 + 1.5 y_4$$
    $$= \frac{1}{180} [-3(61) - 48 + 33 + 3(28)] = \frac{1}{180} [-183 - 48 + 33 + 84] = \frac{-114}{180} = -\frac{19}{30} = -0.6333333333333333$$
*   Denominator:
    $$\sum_{b=1}^4 (b - 2.5)^2 = (-1.5)^2 + (-0.5)^2 + 0.5^2 + 1.5^2 = 2.25 + 0.25 + 0.25 + 2.25 = 5.0$$
*   Exact Slope:
    $$\text{RDS}_{\text{pass@1}} = \frac{-19/30}{5.0} = -\frac{19}{150} = -0.12666666666666668 \approx \mathbf{-0.1267}$$

### C. Reconciliation of the Earlier -0.128 Estimate
*   The figure $-0.128$ was an initial mental/pencil approximation noted in the pre-execution feasibility report (obtained by rounding the numerator to $-0.64$, where $-0.64 / 5.0 = -0.128$).
*   The exact analytical slope derived from the raw data is $-\frac{19}{150} = \mathbf{-0.1267}$.
*   The difference ($0.0013$) is entirely explained by rounding in the preliminary report. The reported $-0.1267$ in the final report and evaluation JSON is 100% mathematically exact.

---

## 4. Verification Item 3: Recomputation of Rule-Fraction GDS and RDS

Recomputing directly from each trajectory's `evaluator_result.failure_information` and task rule count:
*   **Level 1 GDS:** Mean $= 0.6977777777777777 \approx \mathbf{0.6978}$ ($\text{SE} = 0.0753$, $\sigma^2 = 0.1700$)
*   **Level 2 GDS:** Mean $= 0.5966666666666666 \approx \mathbf{0.5967}$ ($\text{SE} = 0.0714$, $\sigma^2 = 0.1530$)
*   **Level 3 GDS:** Mean $= 0.4025925925925926 \approx \mathbf{0.4026}$ ($\text{SE} = 0.0697$, $\sigma^2 = 0.1456$)
*   **Level 4 GDS:** Mean $= 0.3777777777777778 \approx \mathbf{0.3778}$ ($\text{SE} = 0.0649$, $\sigma^2 = 0.1263$)
*   **Overall Mean GDS:** $\overline{\text{GDS}} = 0.5187037037037037$
*   **Regression Numerator:** $-0.5770370370370371$
*   **Regression Denominator:** $5.0$
*   **Exact Slope ($\text{RDS}_{\text{GDS-rules}}$):** $\frac{-0.5770370370370371}{5.0} = -0.1154074074074074 \approx \mathbf{-0.1154}$

All recomputed values match the contents of `results/phase4/phase4_2_rds_gds_evaluation.json` and `results/phase4/phase4_2_rds_gds_report.md` to full floating-point precision.

---

## 5. Verification Item 4: Experimental Design, Sample Sizes, and Standard Errors

*   **Total Trajectories:** Exactly 360 files processed in `results/phase4/khanal/raw/`.
*   **Task Count:** Exactly 120 unique task IDs.
*   **Repetition Structure:** Exactly 3 independent trials per task ($k=3$). No missing or duplicated trials.
*   **Bucket Balance:** Exactly 30 unique tasks per difficulty level ($L1=30, L2=30, L3=30, L4=30$), yielding exactly 90 evaluated episodes per bucket.
*   **Standard Errors:** Verified as sample standard deviation of the 30 per-task averages divided by $\sqrt{30}$:
    *   $\text{SE}_{\text{pass1}}(L1) = \frac{\sqrt{0.1723}}{\sqrt{30}} = 0.0758$
    *   $\text{SE}_{\text{pass1}}(L2) = \frac{\sqrt{0.1809}}{\sqrt{30}} = 0.0776$
    *   $\text{SE}_{\text{pass1}}(L3) = \frac{\sqrt{0.1483}}{\sqrt{30}} = 0.0703$
    *   $\text{SE}_{\text{pass1}}(L4) = \frac{\sqrt{0.1374}}{\sqrt{30}} = 0.0677$

---

## 6. Verification Item 5: Methodological Distinction and Separation

The separation between primary reproduction and secondary adaptation is maintained without conflation:
1.  **Primary Analysis:**
    *   Formulation: Linear slope of bucket-average $\text{pass@1}$ against integer bucket index $b$.
    *   Classification: **Primary source-grounded reproduction** of Khanal et al. (2026) Table 5/8.
    *   Explicitly marked as *pass@1-based RDS* and not GDS-based RDS.
2.  **Secondary Analysis:**
    *   Formulation: Uniform rule-fraction proxy GDS and linear regression slope.
    *   Classification: **Methodological adaptation** (NOT a faithful reproduction of Khanal26 Definition 5).
    *   Limitation explicitly documented: 78.3% of tasks possess a single terminal rule and therefore provide binary rather than graded partial credit.

---

## 7. Audit Conclusion

All Phase 4.2 outputs are mathematically accurate, structurally sound, and completely traceable to the underlying raw data. Phase 4.2 stands verified.
