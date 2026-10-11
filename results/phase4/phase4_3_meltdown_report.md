# Phase 4.3 Report: Existing Meltdown Detection Evaluation (Khanal26 MOP)

## 1. Executive Summary

Phase 4.3 implements and evaluates the existing meltdown detection method from *Khanal et al. (2026), "Beyond pass@1: A Reliability Science Framework for Long-Horizon LLM Agents"*, arXiv:2603.29231 (Section 3.5, Section 6.4, and Appendix A.2).

We conducted a comprehensive empirical evaluation across all valid ground-truth labels available in our research data:
1.  **Primary Evaluation Set ($N=310$):** The unseen Phase 4 trajectories (excluding the 50 pilot episodes used for calibration), evaluated against terminal task failure outcomes ($\text{Failure}=167, \text{Success}=143$).
2.  **Audited Pilot Set ($N=50$):** The 50 pilot trajectories evaluated against the manually audited qualitative meltdown labels (`mop_pilot_labels.csv`: 24 Meltdowns, 26 Non-Meltdowns).
3.  **Full Phase 4 Benchmark ($N=360$):** Stratified by difficulty levels (Levels 1 through 4).
4.  **Phase 3 Baseline ($N=120$):** Independent out-of-distribution validation check.

To ensure total fidelity to the literature, we evaluated two distinct threshold configurations side-by-side:
*   **Threshold Set 1 (Locally Calibrated / Phase 4.1):** $\theta_H = 0.5\text{ nats}, \delta = 0.2\text{ nats}, w=5$ (calibrated via F1 optimization on the pilot set).
*   **Threshold Set 2 (Khanal26 Published Global Thresholds):** $H^* = 1.711\text{ bits}, \delta^* = 0.000\text{ bits}, w=5$ (published in Khanal26 Section 6.4 / Table 12).

---

## 2. Published Method & Implementation Specifications

### A. Mathematical Definition (Khanal26 Definition 6)
Given a trajectory $\tau = (a_1, \dots, a_T)$ of tool calls, the sliding-window tool-call distribution over window $[t - w, t]$ is:
$$p_t(\text{tool}_i) = \frac{|\{j \in [t - w, t] : a_j = \text{tool}_i\}|}{w}$$

Window entropy at step $t$ is:
$$H(t) = -\sum_i p_t(\text{tool}_i) \log p_t(\text{tool}_i)$$

The **Meltdown Onset Point (MOP)** is the earliest step $t^*$ satisfying:
$$H(t^*) > \theta_H \quad \text{and} \quad H(t^*) - H(t^* - w) > \delta$$
If no step satisfies these conditions, $\text{MOP} = \infty$ (no meltdown detected).

### B. Treatment of Data Boundaries & Ground-Truth Labels
In strict compliance with our research protocol:
*   **No Fictitious Failure Steps:** As audited in Phase 3.7 (`results/baseline/processed/failure_points_audited.csv`), the exact earliest irrecoverable failure point is **undetermined** because intermediate environment snapshots were ephemeral. We do not treat unknown failure points as known.
*   **Valid Ground-Truth Evaluation Labels:** We evaluate detector performance against:
    1.  **Terminal Task Failure ($\text{Failure} \in \{0, 1\}$):** Testing whether MOP functions as an online predictor of task failure.
    2.  **Audited Qualitative Meltdown Labels ($N=50$):** Testing whether MOP identifies observable repetitive loops and parse error cascades.
*   **Horizon Limits:** All trajectories operate under the 15-step hard horizon cap. Lead time is reported as $T_{\text{term}} - t^*$ relative to actual episode termination.

---

## 3. Primary Evaluation Results: Unseen Phase 4 Dataset ($N=310$)

Evaluated on the 310 unseen Phase 4 trajectories (base rate: 167 Failures [53.9%], 143 Successes [46.1%]):

| Metric | Calibrated Thresholds ($\theta_H=0.5, \delta=0.2$, nats) | Published Global Thresholds ($H^*=1.711, \delta^*=0.0$, bits) |
| :--- | :---: | :---: |
| **Detection Rate** | **95.8%** (297 / 310) | **28.7%** (89 / 310) |
| **True Positives (TP)** | 154 | 36 |
| **False Positives (FP - False Alarms)** | 143 | 53 |
| **True Negatives (TN)** | 0 | 90 |
| **False Negatives (FN - Misses)** | 13 | 131 |
| **Precision** | **51.9%** | **40.4%** |
| **Recall (Sensitivity)** | **92.2%** | **21.6%** |
| **Specificity** | **0.0%** | **62.9%** |
| **False Alarm Rate ($\text{FPR}$)** | **100.0%** | **37.1%** |
| **F1 Score** | **0.664** | **0.281** |
| **Accuracy** | **49.7%** | **40.6%** |
| **Average MOP Step** | 3.35 | 5.63 |
| **Average Lead Time ($T - t^*$)**| 7.97 steps | 4.17 steps |

---

## 4. Evaluation on Audited Qualitative Meltdown Labels ($N=50$)

Evaluated against the frozen manual labels from `results/phase4/mop_pilot_labels.csv` (24 Meltdowns, 26 Non-Meltdowns):

| Metric | Calibrated Thresholds ($\theta_H=0.5, \delta=0.2$, nats) | Published Global Thresholds ($H^*=1.711, \delta^*=0.0$, bits) |
| :--- | :---: | :---: |
| **True Positives (TP)** | 24 | 9 |
| **False Positives (FP)** | 26 | 13 |
| **True Negatives (TN)** | 0 | 13 |
| **False Negatives (FN)** | 0 | 15 |
| **Precision** | **48.0%** | **40.9%** |
| **Recall** | **100.0%** | **37.5%** |
| **False Alarm Rate ($\text{FPR}$)** | **100.0%** | **50.0%** |
| **F1 Score** | **0.649** | **0.391** |

---

## 5. Difficulty Stratification Across Full Phase 4 Dataset ($N=360$)

Stratified performance across the 4 difficulty levels (30 tasks $\times$ 3 reps = 90 episodes per bucket):

### Under Calibrated Thresholds ($\theta_H=0.5, \delta=0.2$, nats)
*   **Level 1 (Short):** DetRate $= 100.0\%$, Recall $= 100.0\%$, Precision $= 32.2\%$, $\text{FPR} = 100.0\%$, Avg Step $= 3.11$
*   **Level 2 (Moderate):** DetRate $= 100.0\%$, Recall $= 100.0\%$, Precision $= 46.7\%$, $\text{FPR} = 100.0\%$, Avg Step $= 3.28$
*   **Level 3 (Long):** DetRate $= 92.2\%$, Recall $= 87.7\%$, Precision $= 60.2\%$, $\text{FPR} = 100.0\%$, Avg Step $= 3.45$
*   **Level 4 (Very Long):** DetRate $= 93.3\%$, Recall $= 90.3\%$, Precision $= 66.7\%$, $\text{FPR} = 100.0\%$, Avg Step $= 3.21$

### Under Published Global Thresholds ($H^*=1.711, \delta^*=0.0$, bits)
*   **Level 1 (Short):** DetRate $= \mathbf{42.2\%}$, Recall $= 48.3\%$, Precision $= 36.8\%$, $\text{FPR} = 39.3\%$, Avg Step $= 5.26$
*   **Level 2 (Moderate):** DetRate $= \mathbf{32.2\%}$, Recall $= 16.7\%$, Precision $= 24.1\%$, $\text{FPR} = 45.8\%$, Avg Step $= 5.69$
*   **Level 3 (Long):** DetRate $= \mathbf{23.3\%}$, Recall $= 14.0\%$, Precision $= 38.1\%$, $\text{FPR} = 39.4\%$, Avg Step $= 5.43$
*   **Level 4 (Very Long):** DetRate $= \mathbf{25.6\%}$, Recall $= 24.2\%$, Precision $= 65.2\%$, $\text{FPR} = 28.6\%$, Avg Step $= 6.48$

---

## 6. Out-of-Distribution Validation: Phase 3 Baseline ($N=120$)

Evaluated on the independent Phase 3 baseline (69 Failures, 51 Successes):
*   **Calibrated Thresholds:** $\text{TP}=66, \text{FP}=49, \text{TN}=2, \text{FN}=3 \implies \text{Precision}=0.574, \text{Recall}=0.957, \text{F1}=0.717, \text{FPR}=96.1\%$.
*   **Published Thresholds:** $\text{TP}=19, \text{FP}=19, \text{TN}=32, \text{FN}=50 \implies \text{Precision}=0.500, \text{Recall}=0.275, \text{F1}=0.355, \text{FPR}=37.3\%$.

---

## 7. Critical Findings & Methodological Limitations

### 1. The "Entropy–Meltdown Inversion" Dilemma
Our empirical evaluation uncovers a fundamental architectural flaw in the sliding-window tool-call entropy formulation of Khanal et al. (2026):
*   **Entropy Equates to Exploration, Not Collapse:** High tool-call entropy occurs when an agent rapidly utilizes diverse tools (e.g., `read_file`, `list_directory`, `fetch_api`, `write_file`). In our OS/bash environment, this pattern represents **healthy, competent multi-tool problem solving**, not a meltdown. Consequently, on Level 1 (Short) tasks, the published detector triggers a 42.2% meltdown rate, 39.3% of which are false alarms on tasks that succeeded.
*   **Meltdowns Exhibit Collapsed Entropy:** In practical LLM agents, catastrophic behavioral collapse predominantly manifests as **repetitive tool loops** (e.g., repeating the same failed command 5+ times) or repetitive syntax errors. In these true failure modes, tool-call diversity collapses, driving $H(t) \to 0$. As a result, the published threshold ($H^* = 1.711$ bits) is completely blind to repetitive meltdowns, causing the meltdown detection rate to paradoxically *drop* from 42.2% on Level 1 to 25.6% on Level 4!

### 2. Failure of Threshold Calibration to Resolve the Dilemma
*   When thresholds are calibrated to capture low-entropy loops ($\theta_H = 0.5$), the threshold drops below normal exploratory tool switching, causing the detector to trigger indiscriminately on **95.8% of all episodes**, yielding a **100% false alarm rate on successful tasks**.
*   When thresholds are raised to the published values ($H^* = 1.711$ bits), precision drops to **40.4%** (worse than the uninformative prior of 53.9%), and recall collapses to **21.6%**.

### 3. Conclusion on Existing Meltdown Detection
As an online failure predictor or early-warning mechanism, **sliding-window tool-call entropy fails to provide a viable detection signal in this agentic environment**. It suffers from an unresolvable trade-off between near-total false alarms and severe false negatives due to the inverse relationship between tool entropy and repetitive failure loops.

---

## 8. Artifacts Created & Preserved

1.  [`scripts/evaluate_phase4_3_meltdown_detection.py`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/scripts/evaluate_phase4_3_meltdown_detection.py): Standalone evaluation script implementing sliding-window entropy in both nats and bits, and evaluating detectors across all subsets.
2.  [`results/phase4/phase4_3_meltdown_evaluation.json`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/results/phase4/phase4_3_meltdown_evaluation.json): Complete machine-readable results including per-trajectory detections, bucket breakdowns, and cross-dataset metrics.
3.  [`results/phase4/phase4_3_meltdown_report.md`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/results/phase4/phase4_3_meltdown_report.md): This report.

All existing raw trajectories, Phase 3 baselines, and Phase 4.1/4.2 artifacts remain completely preserved.

Execution is paused at Phase 4.3. Awaiting review and approval before proceeding to Phase 4.4.
