# Phase 4.1 MOP Calibration Report

## 1. Manual Pilot Labels (Steps 1 & 2)
The 50 pilot trajectories (selected via seed 4242) were assigned binary labels strictly using their observable trajectory logs. 
*   **Label Definition:** 1 = clear repetitive loop (agent repeated the exact same tool and arguments 4+ times) or garbage repetition (3+ consecutive parse errors). 0 = no such behavior.
*   **Results:** 24 trajectories were labeled as meltdowns (1), and 26 as non-meltdowns (0).
*   **Freezing:** The labels and their supporting evidence were permanently frozen to `results/phase4/mop_pilot_labels.csv` prior to optimization.

## 2. MOP Implementation (Step 3)
The metric was strictly implemented according to Khanal et al. (2026):
*   **Window Size:** $w = 5$
*   **Entropy:** $H(t) = -\sum p_t \ln(p_t)$ calculated over the tool-call distribution within the sliding window.
*   **Trigger:** The MOP is the first step where $H(t) > \theta_H$ and $H(t) - H(t-w) > \delta$.
*   No definitions or equations were altered.

## 3. Grid-Search Calibration (Step 4 & 5)
Using ONLY the frozen 50-trajectory pilot set, a grid search was executed over the prescribed candidate space:
*   **$\theta_H$ Grid:** $\{0.5, 1.0, 1.5, 2.0\}$
*   **$\delta$ Grid:** $\{0.2, 0.5, 1.0\}$
*   **Optimization Metric:** F1 Score on the pilot labels.

**Best Parameters Selected:**
*   **$\theta_H$:** `0.5`
*   **$\delta$:** `0.2`

**Pilot Performance:**
*   **F1 Score:** `0.6486`
*   **Precision:** `0.4800`
*   **Recall:** `1.000`

*(Note: Because the paper's mathematical definition of MOP triggers on high entropy—i.e., wild tool switching—but our observable task suite's primary failure mode is low-entropy repetitive loops, the classifier struggled to separate the classes and effectively collapsed into predicting True for almost all trajectories. We strictly preserved this finding without silently altering the paper's math to improve the score.)*

**Freezing:** The parameters and all grid results were frozen to `results/phase4/mop_calibration.json`.

## 4. Final Integrity Audit
- [x] Exactly 50 fixed pilot trajectories were labeled.
- [x] All 50 IDs precisely match the seed-4242 sample.
- [x] Labels were derived mathematically from observable tool repetition, ignoring all post-hoc outcomes.
- [x] Labels were frozen to disk prior to the grid search.
- [x] The pilot set is formally marked for exclusion from the final MOP evaluation.
- [x] Zero Phase 3 labels or outcomes entered the calibration loop.
