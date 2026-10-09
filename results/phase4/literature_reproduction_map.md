# Phase 4 Literature Reproduction Feasibility Map

This updated report re-evaluates the 10 authoritative Phase 4 papers to distinguish between what cannot be reproduced using *only the existing files on disk* versus what cannot be *meaningfully reproduced within the bounds of our research environment*.

## Reclassification Table

| Paper | Method | Reclassification | Minimum Additional Requirement |
| :--- | :--- | :--- | :--- |
| **Khanal26** | RDC, VAF, GDS, MOP | **Reproducible with additional Phase 4 instrumentation** | Requires gathering repeated trajectories ($n>1$) to calculate variance and decay matrices. |
| **Zhang26** | AgentForesight-7B | **Reproducible with additional Phase 4 instrumentation** | Requires importing/hosting their external auditor model (or an LLM judge) and a step-simulator script. |
| **Huang26** | PrefixGuard | **Reproducible with additional Phase 4 instrumentation** | Requires implementing and training their GRU+DFA architecture on our trajectory data. |
| **Lin26** | DreamGuard | **Not meaningfully reproducible in our research environment** | Requires building a domain-specific "risk-aware world model", which contradicts our open-ended OS/bash environment. |
| **Li26** | Early Uncertainty | **Background/reference only** | N/A (Analytical reference). |
| **Barke26** | AgentRx | **Reproducible with additional Phase 4 instrumentation** | Requires building a post-hoc LLM diagnostic script to evaluate trajectories. |
| **Zhuang26** | AgentRewind | **Not meaningfully reproducible in our research environment** | Requires deep environment checkpoint/rollback APIs, fundamentally altering the environment boundaries. |
| **Zhao26** | AgentTether | **Not meaningfully reproducible in our research environment** | Requires parsing our flat terminal outputs into a structured diagnostic graph. |
| **Dubey26** | Real-Time Repair | **Reproducible with additional Phase 4 instrumentation** | Requires a concurrent diagnostic monitor loop (would require generating new trajectories under monitoring). |
| **Wang26** | Subgoal Framework | **Background/reference only** | N/A (Analytical reference on planning). |

---

## Detailed Requirement Breakdown for Blocked Methods

### 1. Khanal26 (Beyond pass@1)
*   **Published method requires:** Variance and reliability decay calculations across repeated attempts.
*   **Current system lacks:** $n>1$ trajectories (Phase 3 is $n=1$).
*   **Added without modifying Phase 3?** Yes. We can run new trajectories and store them separately.
*   **Change experimental question?** No.
*   **Require new trajectories?** Yes.
*   **Require repeated trials?** Yes.
*   **Require model/environment changes?** No.
*   **Legitimate reproduction?** Yes.

### 2. Zhang26 (AgentForesight)
*   **Published method requires:** Step-by-step prefix evaluation by an external auditor model to alarm early.
*   **Current system lacks:** An auditor model and a script to feed prefixes sequentially.
*   **Added without modifying Phase 3?** Yes. Can be run entirely offline over the frozen Phase 3 trajectories by simulating the step-by-step unfolding.
*   **Change experimental question?** No.
*   **Require new trajectories?** No.
*   **Require repeated trials?** No.
*   **Require model/environment changes?** No (uses frozen agent, just adds a frozen auditor).
*   **Legitimate reproduction?** Yes.

### 3. Huang26 (PrefixGuard)
*   **Published method requires:** Training a GRU and DFA on trajectory execution prefixes to predict failure.
*   **Current system lacks:** The neuro-symbolic training pipeline.
*   **Added without modifying Phase 3?** Yes. The frozen Phase 3 trajectories serve as the training/test dataset.
*   **Change experimental question?** No.
*   **Require new trajectories?** No.
*   **Require repeated trials?** No.
*   **Require model/environment changes?** No.
*   **Legitimate reproduction?** Yes.

### 4. Barke26 (AgentRx)
*   **Published method requires:** Post-hoc diagnosis of failure reasons using an LLM.
*   **Current system lacks:** A diagnostic prompt/script pipeline.
*   **Added without modifying Phase 3?** Yes. Evaluates existing frozen trajectories.
*   **Change experimental question?** No.
*   **Require new trajectories?** No.
*   **Require repeated trials?** No.
*   **Require model/environment changes?** No.
*   **Legitimate reproduction?** Yes.

### 5. Dubey26 (Real-Time Detection and Repair)
*   **Published method requires:** A runtime loop that halts the agent, detects errors, and forces a repair action.
*   **Current system lacks:** An active monitoring loop that can inject repair instructions into the agent's context.
*   **Added without modifying Phase 3?** Yes. Phase 3 remains a baseline; this is an intervention experiment.
*   **Change experimental question?** Yes, shifts from "prediction" to "active intervention".
*   **Require new trajectories?** Yes (requires actively running the agent).
*   **Require repeated trials?** No.
*   **Require model/environment changes?** Modifies agent execution harness, not the environment or weights.
*   **Legitimate reproduction?** Yes.

### Conclusion on Unreproducible Methods (Lin26, Zhuang26, Zhao26)
These methods fundamentally demand modifications to the underlying environment (e.g., adding state rollbacks, converting bash outputs to knowledge graphs, or building predictive world models). Injecting these into our open-ended filesystem/bash environment would completely change the experimental paradigm rather than just instrumenting the agent, thus they are marked "Not meaningfully reproducible".
