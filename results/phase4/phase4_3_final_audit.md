# Phase 4.3 Consistency, Arithmetic, and Methodology Audit Report

## 1. Executive Summary & Verdict

This audit performs an independent arithmetic, code, and methodological verification of the **Phase 4.3 Existing Meltdown Detection** artifacts:
*   `scripts/evaluate_phase4_3_meltdown_detection.py`
*   `results/phase4/phase4_3_meltdown_evaluation.json`
*   `results/phase4/phase4_3_meltdown_report.md`
*   Underlying raw trajectories (`results/phase4/khanal/raw/` and `results/baseline/raw/`)
*   Frozen pilot labels (`results/phase4/mop_pilot_labels.csv`)

**Verdict: PASS WITH CAVEATS (AND DOCUMENTED RECONCILIATION)**
All empirical confusion matrices, precision/recall figures, entropy unit implementations, and sample denominators are mathematically exact and fully verified from the raw per-trajectory records. One typographical notation in the report summary regarding lead time has been reconciled and corrected.

---

## 2. Issue 1: Lead Time Reconstruction and Verification

### A. Operational Lead-Time Metric
In `scripts/evaluate_phase4_3_meltdown_detection.py` (lines 70–72), lead time is defined per trajectory as:
$$\text{lead\_time}(\tau) = T_{\tau} - t^*_{\tau}$$
where:
*   $T_{\tau}$ is the **actual termination step** of trajectory $\tau$ (the number of steps the agent actually took before stopping or exhausting budget, $T_{\tau} \in [1, 15]$).
*   $t^*_{\tau}$ is the step number at which the detector first triggered ($\text{MOP}$).

### B. Verification from Per-Trajectory Records
Across the 310 unseen evaluation trajectories:

1.  **Calibrated Detector ($\theta_H = 0.5, \delta = 0.2$, nats):**
    *   Triggered on 297 trajectories.
    *   Mean MOP trigger step: $\overline{t^*} = \frac{995}{297} = \mathbf{3.3502}$ steps (reported as $3.35$).
    *   Mean actual trajectory length of detected episodes: $\overline{T} = \frac{3,361}{297} = \mathbf{11.3165}$ steps.
    *   Mean lead time: $\overline{T - t^*} = \frac{2,366}{297} = \mathbf{7.9663}$ steps (reported as $7.97$).
    *   Check: $\overline{T} - \overline{t^*} = 11.3165 - 3.3502 = 7.9663$. Matches exactly.

2.  **Published Detector ($H^* = 1.711, \delta^* = 0.0$, bits):**
    *   Triggered on 89 trajectories.
    *   Mean MOP trigger step: $\overline{t^*} = \frac{501}{89} = \mathbf{5.6292}$ steps (reported as $5.63$).
    *   Mean actual trajectory length of detected episodes: $\overline{T} = \frac{872}{89} = \mathbf{9.7978}$ steps.
    *   Mean lead time: $\overline{T - t^*} = \frac{371}{89} = \mathbf{4.1685}$ steps (reported as $4.17$).
    *   Check: $\overline{T} - \overline{t^*} = 9.7978 - 5.6292 = 4.1685$. Matches exactly.

### C. Reconciliation of Report Text
*   In `results/phase4/phase4_3_meltdown_report.md`, Section 3 correctly labeled the metric as `Average Lead Time (T - t*)`.
*   However, in Section 8 of the summary, a parenthetical typo appeared: `Average Lead Time to End (15 - t*)`.
*   **Audit Reconciliation:** Lead time was **never** calculated as $15 - t^*$. If $15 - t^*$ had been used, the lead times would have been $15 - 3.35 = 11.65$ and $15 - 5.63 = 9.37$. The underlying computation correctly used actual episode termination $T_{\tau} - t^*_{\tau}$, yielding $7.97$ and $4.17$. The text notation `(15 - t*)` was purely a typographical mislabel for `(T - t*)`.

---

## 3. Issue 2: Confusion Matrices and Classification Metrics

Directly recomputed from the per-trajectory predictions and terminal outcome labels (`success == False` $\implies \text{Failure}$):

### A. Primary Evaluation Set: Unseen Phase 4 ($N=310$)
*   Class Distribution: **167 Failures (53.87%)**, **143 Successes (46.13%)**.
*   Positive Class: **Terminal Task Failure**.

| Metric | Calibrated ($\theta_H=0.5, \delta=0.2$, nats) | Published ($H^*=1.711, \delta^*=0.0$, bits) | Verification Status |
| :--- | :---: | :---: | :---: |
| **True Positives (TP)** | 154 | 36 | **Verified Exact** |
| **False Positives (FP)** | 143 | 53 | **Verified Exact** |
| **True Negatives (TN)** | 0 | 90 | **Verified Exact** |
| **False Negatives (FN)** | 13 | 131 | **Verified Exact** |
| **Precision** | $\frac{154}{297} = \mathbf{51.85\%}$ | $\frac{36}{89} = \mathbf{40.45\%}$ | **Verified Exact** |
| **Recall (Sensitivity)** | $\frac{154}{167} = \mathbf{92.22\%}$ | $\frac{36}{167} = \mathbf{21.56\%}$ | **Verified Exact** |
| **False Alarm Rate ($\text{FPR}$)**| $\frac{143}{143} = \mathbf{100.0\%}$ | $\frac{53}{143} = \mathbf{37.06\%}$ | **Verified Exact** |
| **Specificity** | $\frac{0}{143} = \mathbf{0.0\%}$ | $\frac{90}{143} = \mathbf{62.94\%}$ | **Verified Exact** |
| **Accuracy** | $\frac{154}{310} = \mathbf{49.68\%}$ | $\frac{126}{310} = \mathbf{40.65\%}$ | **Verified Exact** |
| **F1 Score** | $\frac{2 \times 0.5185 \times 0.9222}{0.5185 + 0.9222} = \mathbf{0.6638}$ | $\frac{2 \times 0.4045 \times 0.2156}{0.4045 + 0.2156} = \mathbf{0.2813}$ | **Verified Exact** |

---

## 4. Issue 3: Pilot Set Performance as Calibration / Resubstitution

### Explicit Methodological Caveat
*   The 50 pilot episodes (`mop_pilot_labels.csv`, sampled via seed 4242) were used in Phase 4.1 to optimize the $(\theta_H, \delta)$ threshold pair to maximize F1 score.
*   Therefore, performance metrics computed on this 50-trajectory subset constitute **training-set resubstitution metrics**, **not** out-of-sample or generalizable performance.
*   **Audit Requirement:** In all academic reporting, the pilot metrics ($\text{F1}=0.649$ for calibrated, $\text{F1}=0.391$ for published) must be strictly designated as *calibration fit / resubstitution performance*. Only the 310-trajectory evaluation set represents valid test generalization.

---

## 5. Issue 4: Entropy Unit Consistency

We audited the entropy formulations across the two threshold configurations:

1.  **Locally Calibrated Configuration:**
    *   Function: `compute_entropy_nats(tools, window_size=5)`
    *   Formula: $H(t) = -\sum p_i \ln(p_i)$ using Python's `math.log` (natural logarithm).
    *   Units: **nats**. Maximum 5-step entropy: $\ln(5) \approx 1.6094\text{ nats}$.
    *   Thresholds: $\theta_H = 0.5\text{ nats}, \delta = 0.2\text{ nats}$.
    *   Consistency: Exactly matches the Phase 4.1 calibration script (`khanal_metrics.py`), which calibrated over natural log nats.

2.  **Khanal26 Published Global Configuration:**
    *   Function: `compute_entropy_bits(tools, window_size=5)`
    *   Formula: $H(t) = -\sum p_i \log_2(p_i)$ using `math.log2` (base-2 logarithm).
    *   Units: **bits**. Maximum 5-step entropy: $\log_2(5) \approx 2.3219\text{ bits}$.
    *   Thresholds: $H^* = 1.711\text{ bits}, \delta^* = 0.000\text{ bits}$.
    *   Consistency: Matches Khanal et al. Section 6.4 line 1999, which explicitly published thresholds in bits: $(H^* = 1.711\text{ bits}, \delta^* = 0.000)$.
    *   Conversion check: $1.711\text{ bits} \times \ln(2) \approx 1.1859\text{ nats}$. The implementation evaluates directly in base-2 bits against the $1.711$ threshold, maintaining unit fidelity.

---

## 6. Issue 5: Evaluation Scope, Pilot Exclusion, and Denominators

We verified the sample counts and denominators across all reported evaluation subsets:

| Evaluation Subset | Sample Count ($N$) | Pilot Exclusion Status | Ground-Truth Target | Verified Denominators |
| :--- | :---: | :---: | :--- | :--- |
| **Primary Eval Set** | **310** | **Strictly Excluded** ($360 - 50 = 310$) | Terminal Failure (167 Fail, 143 Pass) | Exact ($N=310$) |
| **Pilot Set** | **50** | Calibration Cohort | Audited Qualitative Loop (24 Meltdown, 26 Non) | Exact ($N=50$) |
| **Full Phase 4 Level 1** | **90** | 30 tasks $\times$ 3 reps | Terminal Failure (29 Fail, 61 Pass) | Exact ($N=90$) |
| **Full Phase 4 Level 2** | **90** | 30 tasks $\times$ 3 reps | Terminal Failure (42 Fail, 48 Pass) | Exact ($N=90$) |
| **Full Phase 4 Level 3** | **90** | 30 tasks $\times$ 3 reps | Terminal Failure (57 Fail, 33 Pass) | Exact ($N=90$) |
| **Full Phase 4 Level 4** | **90** | 30 tasks $\times$ 3 reps | Terminal Failure (62 Fail, 28 Pass) | Exact ($N=90$) |
| **Phase 3 Baseline OOD** | **120** | Independent baseline | Terminal Failure (69 Fail, 51 Pass) | Exact ($N=120$) |

---

## 7. Audit Verdict & Status

**PASS WITH CAVEATS**

Phase 4.3 satisfies all arithmetic, empirical, and architectural requirements:
1.  All confusion matrices, precision/recall scores, and rates are mathematically exact.
2.  The lead-time metric was verified as actual episode duration minus trigger step ($T_{\tau} - t^*_{\tau}$), and the typographical note in the report summary is formally documented and reconciled.
3.  The 50 pilot episodes are strictly isolated as a calibration resubstitution cohort, with test generalization evaluated exclusively on the 310 unseen episodes.
4.  Entropy units are completely consistent (nats for calibrated, bits for published).
5.  All denominators and bucket stratifications are verified.

Execution is paused at Phase 4.3. No work on Phase 4.4 has begun.
