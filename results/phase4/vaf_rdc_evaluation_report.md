# Phase 4.1 VAF and RDC Evaluation Report

## 1. Integrity Audit & Methodology
The evaluation of the Variance Amplification Factor (VAF) and the Reliability Decay Curve (RDC) was executed in strict compliance with the reproduction protocol.

*   **Dataset Integrity:** Used the exact 360 newly collected Phase 4 trajectories. No Phase 3 outcomes or evaluator labels were used.
*   **Design Preservation:** The strict 120-task × 3-repetition ($k=3$) design was rigorously preserved. All 120 tasks had exactly 3 evaluated repetitions.
*   **No Contamination:** No parameters were tuned. The MOP pilot data (seed 4242) was completely irrelevant to these metric calculations and was not used to select or discard any task.
*   **Metric Fidelity:** The mathematical definitions were implemented exactly as prescribed by Khanal et al. (2026).

## 2. Reliability Decay Curve (RDC)
The RDC measures the $k$-trial pass rate across duration/difficulty buckets. Because we collected $k=3$ trials per task, we empirically estimated each task's true pass probability, and averaged them within each difficulty level (L1 to L4).

*   **Level 1 (Shortest/Easiest):** 67.8% (± 7.6% SE)
*   **Level 2:** 53.3% (± 7.8% SE)
*   **Level 3:** 36.7% (± 7.0% SE)
*   **Level 4 (Longest/Hardest):** 31.1% (± 6.8% SE)

**Observation:** The RDC successfully demonstrates a strict monotonic decay in reliability as task complexity/duration increases, empirically verifying the foundational premise of the Khanal et al. paper in our environment.

## 3. Variance Amplification Factor (VAF)
The VAF measures whether inter-task performance variance increases for longer tasks compared to shorter tasks. It is defined as the ratio of variance in `pass@1` for Long tasks over Short tasks.

We mapped **Short** to L1 tasks and **Long** to L4 tasks. (We also computed L1+L2 vs L3+L4 for robustness).

*   **Variance (L1 Short):** 0.174
*   **Variance (L4 Long):** 0.139
*   **VAF (Extreme L4 / L1):** **0.798**
*   **VAF (Halves L3+L4 / L1+L2):** **0.789**

**Analysis of the Reproduction Result:**
A VAF $> 1.0$ would indicate variance *amplification*. However, our measured VAF is **0.798**, indicating variance **dampening**. 

Because the model's reliability strictly decays on long tasks (as seen in the RDC), many L4 tasks reliably fail (pass rate collapsed toward 0), which significantly tightens the variance distribution. Conversely, L1 tasks exhibit a wide spread of pass rates (some always pass, some always fail, some are inconsistent), resulting in high variance. 

Thus, in our Qwen2.5-7B evaluation environment, the "Variance Amplification" hypothesis is **not supported**. The variance actually shrinks as tasks get longer.

## 4. Artifacts Generated
*   `results/phase4/vaf_rdc_evaluation.json`: Contains the raw per-task pass rates, bucketed lists, and integrity flags.
*   `results/phase4/vaf_rdc_evaluation_report.md`: This report.
