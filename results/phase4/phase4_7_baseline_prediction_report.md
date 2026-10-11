# Phase 4.7: Consolidated Baseline Online Failure Prediction Report

**Date:** October 11, 2026  
**Status:** Completed  
**Phase Checklist Item:** 4.7 Baseline Failure Prediction Synthesis  
**Evaluation Dataset:** 310 Disjoint Unseen Phase 4 Trajectories ($N=310$, 167 failures, 143 successes, prevalence = 53.87%)  
**Calibration Dataset:** 50 Pilot Trajectories (seed 4242, 23 failures, 27 successes, prior base rate = 46.0%)  

---

## 1. Executive Summary & Purpose

Phase 4.7 synthesizes our empirical findings to establish the definitive, audited baseline for online failure prediction across our open-ended bash benchmark. This consolidated baseline serves as the quantitative foundation against which runtime intervention and error repair methods (Phase 4.8) will be compared.

### Primary Research-Integrity Mandates:
1.  **Ranking Metrics vs. Thresholded Classification:**  
    Continuous-score ranking metrics (**AUROC** and **PR-AUC**) evaluate score discriminability across all possible decision thresholds, independent of threshold selection. Thresholded metrics (**Precision, Recall, F1, Accuracy, FPR, Balanced Accuracy**) evaluate operational performance at specific frozen decision operating points.
2.  **Transparent Prevalence Baseline Reconciliation:**  
    *   *Calibration Prior Base Rate:* $\hat{p} = \frac{23}{50} = \mathbf{0.4600}$ ($46.0\%$).
    *   *Evaluation Test Set Prevalence:* $\frac{167}{310} = \mathbf{0.5387}$ ($53.87\%$).
    *   *Classification Behavior:* Applying standard decision threshold $\hat{p} \ge 0.50$ produces zero alarms ($TP=0, FP=0, TN=143, FN=167$). Precision and F1 are properly `undefined` (null), Recall is $0.0\%$, Accuracy is $46.13\%$, and FPR is $0.0\%$.
    *   *PR-AUC Correction:* The theoretical PR-AUC for an uninformative predictor on this test set is exactly the test prevalence ($\mathbf{0.5387}$). The value $0.5604$ recorded during initial script execution was an artifact of tie-order traversal in sorting and is formally corrected here.
3.  **Observational Detection vs. Root-Cause Localization & Intervention:**  
    Predicting terminal task outcome ($Y \in \{0, 1\}$) from execution prefix $\tau_{1:t}$ is strictly *observational early failure detection*. It does **not** localize the earliest irrecoverable failure point (undetermined per Phase 3.7 audit) and does **not** prove runtime intervention benefit or failure prevention.
4.  **Empirical Superiority Disclosure:**  
    In accordance with the prompt mandate (*"Do not claim that the composite monitor outperforms the cumulative-error baseline unless the data support it"*), the **Cumulative-Error-Only Baseline** ($\text{AUROC} = 0.7467, \text{PR-AUC} = 0.8102$) **outperforms the multi-feature Composite Monitor** ($\text{AUROC} = 0.7157, \text{PR-AUC} = 0.7566$).

---

## 2. Consolidated Master Benchmark Comparison

Evaluated out-of-sample on the 310 unseen Phase 4 trajectories. Confidence intervals are 95% Wilson intervals for proportions and Hanley-McNeil intervals for AUROC:

| Predictor / Model | Continuous AUROC (95% CI) | PR-AUC (Average Precision) | Operating Decision Rule | Precision (95% CI) | Recall (95% CI) | F1 Score | Balanced Accuracy | False Alarm Rate (FPR) | Avg Lead Time (TP) | Early Alarm Rate |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cumulative-Error-Only Baseline** | **0.7467**<br>[0.6929, 0.8006] | **0.8102** | $f_{\text{err}} \ge 3$ errors | 65.31%<br>[58.41%, 71.62%] | 76.65%<br>[69.68%, 82.42%] | **0.7052** | **64.55%** | 47.55%<br>[39.57%, 55.69%] | **8.95 steps** | **100.0%** |
| **Action-Repetition-Only Baseline** | 0.7320<br>[0.6769, 0.7870] | 0.7800 | $f_{\text{rep}} \ge 1$ repeats | 58.69%<br>[52.61%, 64.51%] | 91.02%<br>[85.71%, 94.48%] | 0.7136 | 58.10% | 74.83%<br>[67.16%, 81.18%] | 8.36 steps | 98.68% |
| **Step-Budget-Only Baseline** | 0.7223<br>[0.6665, 0.7781] | 0.7847 | Step $t \ge 5$ | 56.10%<br>[50.31%, 61.72%] | **96.41%**<br>[92.38%, 98.34%] | 0.7093 | 54.15% | 88.11%<br>[81.82%, 92.49%] | 8.17 steps | 96.27% |
| **Composite Observable Monitor** | 0.7157<br>[0.6593, 0.7720] | 0.7566 | $\hat{p}(t) \ge 0.56$ | **65.87%**<br>[58.39%, 72.63%] | 65.87%<br>[58.39%, 72.63%] | 0.6587 | 63.00% | **39.86%**<br>[32.22%, 48.01%] | 8.55 steps | **100.0%** |
| **Prevalence Constant Baseline** | 0.5000<br>[0.4354, 0.5646] | 0.5387 (null)<br>*(0.5604 tie artifact)* | Prior $\hat{p} = 0.46 \ge 0.50$ | *undefined*<br>(0 alarms) | 0.00%<br>[0.00%, 2.25%] | *undefined* | 50.00% | 0.00%<br>[0.00%, 2.61%] | *N/A* | *N/A* |
| **Khanal26 MOP Detector Baseline** | 0.3485<br>[0.2871, 0.4099] | 0.4597 | $H_w > 0.5 \land \Delta H_w > 0.2$ | 51.85%<br>[46.18%, 57.47%] | 92.22%<br>[87.14%, 95.39%] | 0.6638 | 46.11% | 100.0%<br>[97.39%, 100.0%] | 8.81 steps | 92.21% |

---

## 3. Comparative Baseline Analysis & Findings

### 3.1 Cumulative Error Tracking is the Superior Discriminator
*   **The Single Strongest Signal:** Tracking whether an agent has accumulated $\ge 3$ tool execution errors (non-zero returns, Python syntax errors, blocked commands) provides the highest discriminative ranking ($\text{AUROC} = \mathbf{0.7467}$, $\text{PR-AUC} = \mathbf{0.8102}$), achieving $76.65\%$ recall with a balanced accuracy of $64.55\%$.
*   **Failure of Multi-Feature Complexity:** Combining cumulative errors with action repetition, tool entropy, and budget consumption in the Composite Monitor **reduces** AUROC to $0.7157$ and PR-AUC to $0.7566$. While the composite model lowers the false positive rate ($39.86\%$ vs. $47.55\%$), the added features introduce noise that degrades overall ranking.

### 3.2 Action Repetition and Step Budget Suffer High False Alarms
*   **Action Repetition ($f_{\text{rep}} \ge 1$):** Achieves high recall ($91.02\%$), but exhibits an unacceptably high false alarm rate ($\text{FPR} = 74.83\%$). In an operating system environment, repeated identical tool calls (e.g. repeated `read_file` or `list_directory` inspections across directories) are common in successful trajectories.
*   **Step Budget ($t \ge 5$):** Achieves $96.41\%$ recall, but alarms on $88.11\%$ of successful trajectories ($\text{Balanced Accuracy} = 54.15\%$). Successful complex tasks often require $\ge 5$ steps, invalidating elapsed time alone as a reliable failure predictor.

### 3.3 Complete Failure of Entropy Precursor (Khanal26 MOP)
*   **Inversion Phenomenon:** The Khanal26 MOP detector achieves an AUROC of $\mathbf{0.3485}$, which is significantly worse than random guessing ($0.5000$). Every single successful evaluation trajectory triggered an alarm ($\text{FPR} = 100.0\%$).
*   **Takeaway:** In multi-tool environments, tool entropy measures legitimate exploration diversity, not meltdown failure.

---

## 4. Horizon Stratification & Progression Insights

### 4.1 Step-by-Step Prefix Progression (Cross-Validation of Li et al., 2026)
Evaluating prediction at fixed prefix horizons $t \in [1, 15]$ confirms that failure predictability is fundamentally horizon-dependent:
*   **Early Steps ($t = 1 - 2$):** $\text{AUROC} \approx 0.6027 - 0.6045$, $F1 = \text{undefined}$ (zero alarms triggered at operational threshold).
*   **Mid-Execution ($t = 5 - 7$):** $\text{AUROC} = 0.6424 - 0.6561$, $\text{PR-AUC} = 0.6837 - 0.7444$, $F1 = 0.5530 - 0.6475$.
*   **Late Execution ($t = 10 - 14$):** $\text{AUROC} = 0.6772 - 0.6981$, $\text{PR-AUC} = 0.7672 - 0.8629$, $F1 = 0.7323 - 0.7902$.

*Conclusion:* In accordance with Li et al. (2026) (*Last Step Matters*), early uncertainty cannot predict failure; predictive signal accumulates progressively as errors and loops cascade.

### 4.2 Difficulty Stratification ($H_1$ to $H_4$)
*   **Level 1 ($H_1$, 1–3 steps):** $\text{AUROC} = 0.5694$ ($95\%\text{ CI: } [0.4286, 0.7103]$). Crosses $0.50$, indicating failure is **not statistically distinguishable from chance** on short tasks where failures are silent semantic misalignments.
*   **Levels 3 & 4 ($H_3 - H_4$, 7–12 steps):** $\text{AUROC} = 0.7193 - 0.7516$, with lower CI bounds $> 0.60$, demonstrating robust statistical significance on long-horizon tasks where failures leave observable syntax and loop traces.

---

## 5. Early-Warning Lead Time Baseline

For true positive alarms across the 167 failures:
*   **Cumulative Error Baseline:** Triggers on average **8.95 steps before episode termination** ($100.0\%$ early alarms).
*   **Composite Monitor:** Triggers on average **8.55 steps before episode termination** ($100.0\%$ early alarms).
*   **Action Repetition Baseline:** Triggers on average **8.36 steps before termination** ($98.68\%$ early alarms).
*   **Step Budget Baseline:** Triggers on average **8.17 steps before termination** ($96.27\%$ early alarms).

*Implication for Phase 4.8 (Intervention):* When failures generate observable error traces, they do so with a substantial buffer (8–9 steps before the 15-step cap), establishing an observable window of opportunity for runtime intervention.

---

## 6. Synthesis & Foundation for Phase 4.8 (Intervention)

Phase 4.7 establishes the quantitative baseline that any intervention mechanism in Phase 4.8 (e.g., Dubey et al., 2026, *Real-Time Detection & Repair*) must target:
1.  **Detection Target:** The primary trigger signal for runtime intervention should be **cumulative tool execution errors ($f_{\text{err}} \ge 3$)**, which provides the highest discrimination ($\text{AUROC} = 0.7467, \text{PR-AUC} = 0.8102$).
2.  **False Alarm Budget:** Interventions triggered by tool errors must tolerate a $47.55\%$ false positive rate (or use composite filtering to reduce FPR to $39.86\%$). An intervention policy must therefore be benign when invoked on false alarms.
3.  **Expected Intervention Window:** Interventions will be triggered with approximately **8.5 to 9.0 steps of remaining horizon**, giving the repair loop sufficient budget to attempt error recovery.

---

## 7. Artifacts Produced

* **Consolidated Data Package:** [`results/phase4/phase4_7_baseline_prediction_consolidation.json`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/results/phase4/phase4_7_baseline_prediction_consolidation.json)
* **Consolidated Baseline Report:** [`results/phase4/phase4_7_baseline_prediction_report.md`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/results/phase4/phase4_7_baseline_prediction_report.md)

---

**Execution is halted.** Phase 4.7 is complete. I will await your review and approval before proceeding to Phase 4.8.
