# Phase 4.1 Specification Update: Khanal26 Metrics

Following the retrieval of the full mathematical definitions from the HTML source of Khanal et al. (2026), this report separates the theoretical implementability of the metrics from their empirical reproducibility within our frozen Phase 3 baseline.

---

## 1. Reliability Decay Curve (RDC)
*   **Exact Definition:** $\text{RDC}(\mathcal{M}, k): d \mapsto \text{pass}^k(\mathcal{M}, d)$, where $\text{pass}^k$ is averaged over tasks in duration bucket $d$.
*   **Required Inputs:** Task outcomes bucketed by duration/difficulty, over $k$ trials.
*   **A. Implementable Exactly?** Yes, the mathematical mapping is fully specified.
*   **B. Computable from Phase 3?** Partially. We can map our `difficulty` levels (L1–L4) to duration buckets, but Phase 3 only contains $k=1$. We can compute $\text{pass}^1$ (RDC for $k=1$) using existing data.
*   **C. Reproduce Empirical Results?** No. The paper evaluates $k=3$ across 23,392 episodes. To genuinely reproduce the curve's multi-trial characteristics, **additional Phase 4 data collection ($n \ge 3$) is required.**

## 2. Reliability Decay Slope (RDS)
*   **Exact Definition:** The slope of a linear regression of **GDS** on bucket index $b \in \{0,1,2,3\}$.
*   **Required Inputs:** Graceful Degradation Score (GDS) for every task episode.
*   **A. Implementable Exactly?** Yes, standard linear regression is fully specified.
*   **B. Computable from Phase 3?** **No.** GDS cannot be computed from Phase 3 data (see below).
*   **C. Reproduce Empirical Results?** No. Blocked by GDS instrumentation.

## 3. Variance Amplification Factor (VAF)
*   **Exact Definition:** $\text{VAF}(\mathcal{M}) = \frac{\sigma^2 [\text{pass@1}(\mathcal{M}, \mathcal{T}) \mid d=\text{long}]}{\sigma^2 [\text{pass@1}(\mathcal{M}, \mathcal{T}) \mid d=\text{short}]}$, where variance is taken across tasks $\mathcal{T}$ within the buckets.
*   **Required Inputs:** A per-task estimate of $\text{pass@1}$ probability. 
*   **A. Implementable Exactly?** Yes, the variance ratio is fully specified.
*   **B. Computable from Phase 3?** **No.** In our $n=1$ Phase 3 data, a task's $\text{pass@1}$ estimate is strictly binary (0 or 1). The variance of these binary outcomes across a bucket trivially equals $p(1-p)$ (where $p$ is the bucket average). This collapses VAF into a mere function of the mean success rate, completely failing to measure the "variance amplification" of model capability described in the paper.
*   **C. Reproduce Empirical Results?** No. To measure true inter-task variance, we must empirically estimate the success probability for *each task* by running it multiple times. **Additional Phase 4 data collection ($n \ge 3$) is strictly required.**

## 4. Graceful Degradation Score (GDS)
*   **Exact Definition:** $\text{GDS}(\tau, \mathcal{T}) = \sum_i w_i \cdot \mathbf{1}[\text{subtask } s_i \text{ completed correctly}]$, where $\sum w_i = 1$.
*   **Required Inputs:** Task decomposition into subtasks $s_i$, criticality weights $w_i$, and subtask-level evaluation.
*   **A. Implementable Exactly?** Yes, the weighted sum is fully specified.
*   **B. Computable from Phase 3?** **No.** The frozen Phase 3 evaluator yields only binary task-level success. It does not evaluate subtasks.
*   **C. Reproduce Empirical Results?** No. **Additional Phase 4 instrumentation is required.** We would need to manually define subtasks, assign weights $w_i$, and write partial-credit evaluator functions for the 120-task corpus.

## 5. Meltdown Onset Point (MOP)
*   **Exact Definition:** Sliding-window ($w=5$) tool-call entropy $H(t) = -\sum p_t(\text{tool}_i) \log p_t(\text{tool}_i)$. The MOP is the first step $t^*$ where $H(t^*) > \theta_H$ and $H(t^*) - H(t^*-w) > \delta$.
*   **Required Inputs:** Tool-call sequences, window size $w=5$, and calibrated thresholds $\theta_H, \delta$.
*   **A. Implementable Exactly?** **No.** The paper explicitly states: *"We calibrate $\theta_H$ and $\delta$ on the pilot dataset to maximize the F1 score... "* but **the paper does not publish the final calibrated values**. The grid search space is provided ($\{0.5, 1.0, 1.5, 2.0\} \times \{0.2, 0.5, 1.0\}$), but the winning values are omitted.
*   **B. Computable from Phase 3?** **No**, because the thresholds are missing.
*   **C. Reproduce Empirical Results?** No. **Additional Phase 4 instrumentation is required.** To strictly follow the published procedure without inventing thresholds, we must manually label 50 trajectories for "meltdown", run the grid-search calibration ourselves to find $\theta_H$ and $\delta$, and only then compute MOP.

---

### Conclusion

While the mathematical framework is rigorous, **zero of the five Khanal26 metrics can be meaningfully computed or empirically reproduced using solely the frozen $n=1$ Phase 3 baseline data.** 

To proceed with this reproduction, we must formally authorize:
1. **Data Collection:** Running the agent multiple times per task ($n=3$) to unlock VAF and multi-trial RDC.
2. **Instrumentation:** Engineering subtask evaluators and weights for the 120 tasks to unlock GDS and RDS.
3. **Calibration:** Manually labeling 50 trajectories to calibrate the MOP thresholds.

I await your authorization before implementing these methodological additions. Phase 4.1 remains paused.
