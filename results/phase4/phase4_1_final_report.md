# Phase 4.1 Status Report

## A. Implementation Correctness
*   The raw mathematical functions for VAF (Variance Amplification Factor) and MOP (Meltdown Onset Point) have been implemented strictly according to the paper's HTML source equations in `scripts/khanal_metrics.py`.
*   A test suite `scripts/test_khanal_metrics.py` was authored covering analytical toy cases (e.g., verifying that a uniform tool-call window yields 0 entropy, a diverse window yields $\ln(5)$ entropy, and that MOP correctly triggers on a predefined spike). All unit tests **passed**.

## B. Data Collection Completeness
*   **Status: INCOMPLETE (Blocked by Infrastructure)**
*   A dedicated data collection script (`scripts/run_phase4_khanal.py`) was implemented following the approved protocol ($k=3$ repeats, 120 tasks, temperature=0.7).
*   However, executing this script requires a GPU-enabled environment (e.g., the Colab setup used for Phase 3), as local execution in the current sandbox is impossible (missing CUDA, missing `pydantic`/`transformers` dependencies).
*   Exactly **0 of 360** intended Phase 4 trajectories have been collected.
*   The 50 independent calibration trajectories for MOP are similarly uncollected and unlabeled.

## C. Reproduction Results
*   **Status: PENDING**
*   Because data collection cannot proceed locally, no empirical results for RDC, VAF, or MOP have been generated.

## D. Methodological Adaptations
*   **GDS and RDS:** As instructed, these metrics were **NOT implemented**. They remain explicitly classified as Methodological Adaptations because computing them would require hand-authoring novel subtask schemas, weights, and evaluators for our 120-task corpus, which deviates from a primary faithful reproduction.

## E. Deviations from Published Protocols
*   There are no programmatic deviations in the mathematical implementations of VAF or MOP. 
*   However, the MOP threshold calibration step strictly requires manual labeling of 50 pilot episodes, which remains a pending human-in-the-loop requirement before MOP can be executed.

## F. Is 4.1 Ready to be Marked Complete?
*   **NO.** Phase 4.1 is not complete. 
*   To complete this item, the data collection script (`scripts/run_phase4_khanal.py`) must be executed in the GPU (Colab) environment to generate the 360 raw trajectories, and 50 of them must be manually labeled to calibrate MOP.
