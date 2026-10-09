# Phase 4.1 Final Pre-Execution Methodological Audit

This report validates the scientific and infrastructural justification for launching the 360-trajectory Phase 4 reproduction of Khanal et al. (2026).

## Audit A: Published Protocol Fidelity

| Parameter | Published Value | Our Value | Status |
| :--- | :--- | :--- | :--- |
| **Repetitions (k)** | 3 | 3 | **Exact Match** |
| **Temperature** | 0.7 | 0.7 | **Exact Match** |
| **Sampling Procedure** | Stochastic (implied by temp) | `do_sample=True` | **Exact Match** |
| **Task Selection** | 396 proprietary tasks | 120 Phase 3 tasks | **Documented Adaptation** |
| **Duration Buckets** | {Short, Medium, Long, Very Long} | {L1, L2, L3, L4} | **Documented Adaptation** |
| **Success Definition** | Evaluator pass@1 | Binary evaluator success | **Exact Match** |
| **Variance Calc (VAF)**| Variance over tasks within bucket| Variance over tasks within bucket| **Exact Match** |
| **RDC Calculation** | $pass^k(\mathcal{M}, d)$ over tasks | $pass^3$ over tasks per L-level | **Exact Match** |
| **RDS/GDS Calc** | Linear regression on subtask weights| Not implemented | **Documented Adaptation** (Omitted) |
| **MOP Window Size** | $w=5$ | 5 | **Exact Match** |
| **MOP Calibration** | 50 labeled pilot episodes, grid search| 50 labeled pilot episodes, grid search| **Exact Match** |
| **Pilot Separation** | Independent from evaluation | Strictly isolated | **Exact Match** |

## Audit B: 360-Run Design Verification

*   **Quantity:** 120 tasks $\times$ 3 independent repetitions strictly equals 360 trajectories.
*   **Stochasticity:** Repetitions are genuinely independent. The `AgentModel` sets `do_sample=True, temperature=0.7` without enforcing a fixed random seed per repetition.
*   **Immutability:** Phase 3 trajectories are completely ignored and untouched. The script writes exclusively to `results/phase4/khanal/raw/`.
*   **Identification:** Task and repetition IDs are unambiguous (`traj_{tid}_rep{k}_{uuid}`).
*   **Resilience:** The script counts completed `rep` iterations per task on disk. If interrupted, it automatically skips already-saved completions without duplicating runs.
*   **Failure Preservation:** Evaluator crashes, tool parse errors, and context limits are gracefully trapped by `run_agent_loop` and `AgentModel`. The trajectory is saved regardless of failure.
*   **Provenance:** All model metadata, execution parameters, and hashes are recorded in `metadata.json` and mirrored inside each trajectory file.

## Audit C: Statistical Usefulness & Limitations

*   **Statistical Value of n=3:** In the Phase 3 $n=1$ dataset, a model's task-level success probability estimate is strictly binary $\{0, 1\}$. Its variance across tasks in a bucket is mathematically constrained to $p(1-p)$. Running $n=3$ unlocks intermediate probability estimates $\{0, 0.33, 0.67, 1.0\}$, enabling the calculation of genuine inter-task capability variance necessary to compute the Variance Amplification Factor (VAF). It also allows us to plot the empirical Reliability Decay Curve (RDC) over repeated invocations.
*   **Honest Limitations:** $n=3$ provides extremely low statistical precision per task. The confidence interval for any single task's reliability is vast. However, because VAF aggregates variance across all 30 tasks in a bucket, the population-level variance shift remains statistically measurable and serves as a legitimate, faithful reproduction of the published paper's methodology.

## Audit D: MOP Calibration Separation

*   **Independence:** 50 trajectories will be randomly sampled specifically for calibration. These will be strictly excluded from the final empirical MOP reporting pool.
*   **Pre-labeling:** The 50 trajectories will be manually labeled as `meltdown = True/False` by a human before any threshold optimization occurs.
*   **Blind Optimization:** The calibration grid search for $(\theta_H, \delta)$ uses only the 50 pilot labels. The script is mathematically incapable of observing or tuning on the final evaluation set outcomes.
*   **Freezing:** The selected thresholds will be hardcoded as constants prior to executing the final MOP evaluation pass.

## Audit E: Research Contamination

*   **Immutability:** Phase 3 files remain frozen.
*   **No Backward Tuning:** Phase 3 successes/failures have zero influence over the Phase 4.1 script logic, temperatures, or metric parameters.
*   **No Qwen-Tuning:** The protocol implements the published Khanal26 equations precisely; no hyperparameters were altered to artificially improve Qwen2.5's scores.
*   **Data Siloing:** Phase 4 metrics and datasets are generated into an isolated namespace, preserving the exact comparison structure needed for future reliability evaluations.

---

### Final Decision

**GO — safe to launch 360-run reproduction.**

The methodology is mathematically sound, protects the Phase 3 baseline, implements the source equations flawlessly, and explicitly acknowledges necessary adaptations (benchmark swapping and GDS omission) while guaranteeing genuine statistical utility.
