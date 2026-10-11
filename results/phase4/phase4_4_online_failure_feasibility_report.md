# Phase 4.4: Online Failure Prediction — Feasibility & Methodological Specification Report

**Date:** October 11, 2026  
**Status:** Halted for User Decision / Methodological Specification  
**Phase Checklist Item:** 4.4 Online Failure Prediction  

---

## 1. Executive Summary

In accordance with the Phase 4 reproduction protocol and the prompt requirement:
> *"If the intended method or its required labels cannot be identified or faithfully implemented, stop and report the exact ambiguity rather than guessing. Stop at Phase 4.4 and wait for my approval before proceeding to Phase 4.5."*

This report presents the feasibility analysis, literature definitions, ground-truth label constraints, and operational choices for **Phase 4.4: Existing Online Failure Prediction**.

Direct, literal reproduction of the two authoritative published methods for online failure prediction (**Zhang et al., 2026 / AgentForesight-7B** and **Huang et al., 2026 / PrefixGuard**) cannot be executed faithfully in our offline environment without importing external model weights or deep neuro-symbolic learning pipelines. Furthermore, the step-level ground-truth labels required by their published evaluation protocols ("earliest decisive error step") were definitively classified as **undetermined** in our benchmark by the Phase 3.7 Methodological Audit (`results/baseline/processed/failure_points_audited.csv`).

To preserve research integrity, no surrogate method has been executed or tuned. We detail the published definitions, document the exact technical blockers, and propose concrete operationalization options for user authorization.

---

## 2. Published Literature Mapping for Phase 4.4

From the authoritative Phase 4 literature set (`results/phase4/literature_reproduction_map.md`), two primary works address online failure prediction from trajectory prefixes, with a third related analysis from Khanal et al.:

| Paper | Method | Published Inputs | Published Target / Metric | Status in Literature Map |
| :--- | :--- | :--- | :--- | :--- |
| **Zhang et al. (2026)**<br>arXiv:2605.08715 | **AgentForesight-7B** | Trajectory execution prefix $\tau_{1:t} = (a_1, o_1, \dots, a_t, o_t)$ fed step-by-step to an auditor. | Predicts earliest decisive error step $t^*$; evaluated by Exact-F1, Absolute Step Shift (ASS), and Lead Time. | Reproducible with additional instrumentation (requires auditor model weights / judge pipeline). |
| **Huang et al. (2026)**<br>arXiv:2605.06455 | **PrefixGuard** | Trajectory prefix $\tau_{1:t}$ converted to abstract symbolic event trace; processed via GRU + DFA. | Issues online failure-warning hazard score at step $t$ before termination; evaluated by Warning F1, Precision, Early Warning Gap. | Reproducible with additional instrumentation (requires GRU+DFA training pipeline & event alphabet). |
| **Khanal et al. (2026)**<br>arXiv:2603.29231, §3.5 | **MOP Precursor** | Sliding-window tool entropy $H(t)$ over prefix tool choices ($w=5$). | Rising entropy as an online early-warning signal for terminal failure. | **Already evaluated in Phase 4.3.** Revealed the *Entropy–Meltdown Inversion Dilemma* (82.2% FPR). |

---

## 3. Methodological & Technical Blockers to Faithful Direct Execution

### Blocker 1: Missing External Model Weights & Learning Pipelines
1. **AgentForesight-7B:** Relies on a fine-tuned 7B parameter auditor model trained via a coarse-to-fine reinforcement learning recipe on the *AFTraj-2K* corpus (`ZBox008003/AFTraj`). These auditor weights are not downloaded or hosted in the local offline sandbox.
2. **PrefixGuard:** Requires a predefined domain event mapper for our 7 OS/bash tools and an end-to-end neuro-symbolic training pipeline (GRU + DFA) that is not part of our repository.
3. **Hardware / Compute Constraints:** Running local LLM inference over all step prefixes of 310 trajectories ($\approx 3,400$ inference passes) on CPU is computationally infeasible and would substitute an uncalibrated general model (`Qwen2.5-7B-Instruct`) for the specialized auditor models evaluated in the literature.

### Blocker 2: Ground-Truth Label Incompatibility
1. **The Step-Level Ground-Truth Gap:**
   - Both Zhang26 and Huang26 evaluate online prediction against **step-level error annotations** (e.g., the step where a decisive, irrecoverable mistake was introduced).
   - In our research dataset, the **Phase 3.7 Methodological Audit** audited all 69 baseline failure trajectories and concluded that **earliest irrecoverable failure points cannot be strictly identified from trajectory text logs alone** without continuous intermediate filesystem snapshots. All 69 points were downgraded to `undetermined`.
   - Treating any heuristic step as a "ground-truth failure point" would directly contradict our Phase 3.7 findings and compromise research defensibility.
2. **The Only Defensible Ground Truth:**
   - The only valid, verified ground-truth label available in our dataset is the **terminal task outcome** ($Y \in \{0, 1\}$, where $Y=1$ indicates terminal failure, evaluated by the deterministic programmatic rules).
   - Therefore, any online failure prediction evaluated on our data must be formulated as predicting **terminal task outcome from prefix $\tau_{1:t}$**, rather than localizing an unverified step error.

---

## 4. Evaluation Boundaries & Research Integrity Controls

Should an adapted online prediction method be authorized, it must satisfy the following strict integrity constraints:

1. **Strict Dataset Partitioning:**
   - **310 Unseen Evaluation Trajectories:** Primary out-of-sample evaluation set (120 tasks $\times$ 3 repetitions, minus the 50 pilot trajectories).
   - **50 MOP Pilot Trajectories (`seed=4242`):** Reserved strictly for parameter tuning / calibration; **never** evaluated as unseen test data.
   - **120 Phase 3 Baseline Trajectories:** Maintained as an independent, frozen cross-split reference.
2. **Strict Causal Masking (No Outcome Leakage):**
   - At step $t \in [1, T_\tau]$, any monitor or classifier may observe *only* the execution history up to step $t$:
     $$\tau_{1:t} = (a_1, o_1, a_2, o_2, \dots, a_t, o_t)$$
   - Zero access to future actions ($t' > t$), terminal exit codes, rule evaluation states, or episode completion indicators is permitted.
3. **Horizon Stratification:**
   - Metrics must be reported overall and stratified by prefix step $t \in \{1, 3, 5, 7, 10, 15\}$ and task horizon bucket ($H_1$ to $H_4$).

---

## 5. Candidate Operationalization Options for User Approval

We formulate three concrete options for proceeding:

### Option A: Observable Prefix Failure Monitor Benchmark (Recommended Methodological Adaptation)
*   **Method:** Construct an online failure prediction benchmark using strictly observable, non-parametric prefix features extracted causally from $\tau_{1:t}$ at each step $t$:
    1.  *Cumulative Tool Errors:* Number of commands returning non-zero exit codes or stderr output up to step $t$.
    2.  *Action Repetition / Loop Frequency:* Sliding-window repetition of identical commands or arguments (detecting infinite loops).
    3.  *Tool Diversity / Entropy:* Prefix tool entropy $H(\tau_{1:t})$.
    4.  *Step Budget Consumption:* Normalized horizon progress ($t / 15$).
*   **Predictive Model:** A threshold-based hazard rule or logistic regression calibrated on the 50 pilot trajectories and evaluated out-of-sample on the 310 unseen trajectories.
*   **Evaluation Metrics:**
    - AUROC, Average Precision (PR-AUC), Precision, Recall, FPR, F1 as a function of prefix step $t \in [1, 15]$.
    - Average Lead Time (steps between earliest alarm and actual episode termination).
*   **Classification:** Explicitly designated as a **Methodological Adaptation** of the online failure prediction concept, evaluating whether observable prefix signals contain predictive failure information before termination.

### Option B: MOP Online Precursor Evaluation (Khanal26 Section 3.5 Extension)
*   **Method:** Re-evaluate the Phase 4.3 Meltdown Onset Point (MOP) explicitly as an *online early-warning failure predictor* across prefix steps $t \in [1, 15]$.
*   **Analysis:** Formally compute MOP's receiver operating characteristic (ROC), step-by-step hazard rates, and lead time across all prefix lengths on the 310 unseen trajectories, documenting its empirical behavior as an online early-warning system.
*   **Classification:** Source-grounded extension of Khanal26 §3.5.

### Option C: Formal Deferral of Phase 4.4 to External Host / Phase 4.5
*   **Method:** Document that neither AgentForesight-7B nor PrefixGuard can be faithfully executed without external model weights and GPU instrumentation. Record Phase 4.4 as formally blocked under existing offline infrastructure, and proceed directly to Phase 4.5.

---

## 6. Action Required

Please authorize one of the above options (Option A, Option B, Option C, or a combined specification) before any implementation proceeds.
