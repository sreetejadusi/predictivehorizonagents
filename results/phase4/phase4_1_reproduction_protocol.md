# Phase 4.1 Reproduction Data Protocol: Khanal26 Metrics

This protocol defines the explicit requirements for reproducing the reliability metrics from Khanal et al. (2026), ensuring strict separation from the immutable Phase 3 baseline data.

## A. RDC and VAF (Reliability Decay & Variance Amplification)

*   **Exact Number of Repetitions:** The published method strictly specifies $k=3$ repeats.
*   **Repetition Scope:** Repetitions are per task (3 independent rollouts for each of the 120 tasks).
*   **Randomization/Seed Requirements:** The paper specifies `temperature: 0.7`. This ensures non-deterministic generation to capture true inter-task variance for VAF.
*   **Tasks Reused:** The entire frozen 120-task Phase 3 suite will be reused.
*   **Independent Trial Definition:** An independent trial consists of running the task with an identical initial environment state and prompt, relying solely on LLM sampling temperature to induce variance.
*   **Outputs Recorded:** Binary success/fail (pass@1), termination reason, total steps, and the full raw trajectory (actions and tool outputs) for each of the $k=3$ trials.
*   **Separation from Phase 3:** The frozen Phase 3 trajectories ($n=1$, temperature unspecified/default) will NOT be used for RDC/VAF. A new set of $3 \times 120 = 360$ trajectories will be collected and strictly stored in a new namespace (e.g., `results/phase4/khanal/raw/`).

## B. GDS and RDS (Graceful Degradation Score & Slope)

*   **Subtask Definition in Source:** The paper decomposes every task into 3–6 subtasks ordered from simplest to hardest (reflecting likely agent progress).
*   **Subtask Weight Definition in Source:** Subtasks are assigned manual criticality weights $w_i$ (e.g., +0.25, +0.35) summing to 1.0.
*   **Subtask Completion Evaluation:** Subtasks are evaluated programmatically (e.g., did the agent identify the root cause? Did it reduce queries? Did it pass tests?).
*   **Transferability to Frozen 120-Task Suite:** Our Phase 3 suite is defined strictly by binary final-state assertions. It lacks any subtask decomposition or intermediate partial-credit assertions.
*   **Additional Instrumentation Required:** To reproduce GDS, we must author 3–6 subtask definitions, criticality weights, and programmatic partial-credit evaluators for all 120 tasks.
*   **Reproduction vs. Adaptation:** Because we must invent the subtask definitions and weights for our specific benchmark suite (which differ from the authors' proprietary suite), this constitutes a **Methodological Adaptation**. The mathematical function is faithful, but the benchmark engineering is novel.

## C. MOP (Meltdown Onset Point)

*   **Exact Observable Inputs:** The sequential trajectory of tool calls $a_1, \dots, a_T$.
*   **Exact Entropy Calculation:** 
    *   Window tool-call distribution: $p_t(\text{tool}_i) = \frac{|\{j \in [t-w, t]: a_j = \text{tool}_i\}|}{w}$ (where $w=5$).
    *   Entropy: $H(t) = -\sum_i p_t(\text{tool}_i) \log p_t(\text{tool}_i)$.
*   **Exact Pilot-Labeling Procedure:** Manually label a random sample of 50 pilot episodes as "meltdown" or "no meltdown" based on qualitative inspection of tool-call sequences.
*   **Required Pilot Size:** 50 episodes.
*   **Calibration/Grid-Search Procedure:** Compute the F1 score for meltdown detection across the grid $(\theta_H, \delta) \in \{0.5, 1.0, 1.5, 2.0\} \times \{0.2, 0.5, 1.0\}$. Select the pair maximizing F1.
*   **Freezing Thresholds:** The single $(\theta_H, \delta)$ pair that maximizes F1 on the pilot set is hardcoded as the constant threshold for the evaluation set.
*   **Evaluation Independence:** The 50 labeled pilot episodes must be strictly excluded from the final MOP evaluation set. We will sample 50 trajectories from the new Phase 4 data (or the frozen Phase 3 data) exclusively for calibration, and evaluate MOP on the remaining uncalibrated trajectory pool.

---

### Global Enforcement
*   **Phase 3 Immutability:** No data in `results/baseline/raw/` or `processed/` will be modified.
*   **Data Separation:** Phase 4 data will be isolated.
*   **No Contamination:** The MOP calibration subset will not be used in the final MOP metric reporting. GDS weights will not be adjusted based on evaluation results.
