# Phase 4.2 Feasibility and Methodological Audit Report: Khanal26 GDS & RDS

## 1. Executive Summary

As instructed for **Phase 4.2 (Candidate A: Khanal et al., 2026)**, we conducted a rigorous methodological inspection of the published definitions for the **Graceful Degradation Score (GDS)** and **Reliability Decay Slope (RDS)** against our existing 120-task suite and 360 Phase 4 trajectory records (`results/phase4/khanal/raw/`).

Per the user's explicit research-integrity directive:
> *"Do not invent subtask decompositions, weights, or formulas. If the published definitions require information our current dataset does not contain, report the exact missing requirements and stop for my approval."*

This report documents the exact published mathematical definitions, the specific missing requirements that prevent a primary faithful reproduction without methodological adaptation, and three candidate adaptation pathways for user consideration and authorization.

---

## 2. Published Definitions (Khanal et al., 2026)

From the full HTML text of *Khanal et al. (2026), "Beyond pass@1: A Reliability Science Framework for Long-Horizon LLM Agents"*, arXiv:2603.29231:

### A. Graceful Degradation Score (GDS) — Definition 5, Section 3.4
$$\text{GDS}(\tau, \mathcal{T}) = \sum_{i} w_i \cdot \mathbf{1}[\text{subtask } s_i \text{ completed correctly}]$$
*   **Mathematical Constraints:**
    *   Each task $\mathcal{T}$ possesses a discrete set of subtasks $\{s_i\}_{i=1}^m$.
    *   Each subtask $s_i$ has a criticality weight $w_i \ge 0$ such that $\sum_{i=1}^m w_i = 1$.
    *   $\text{GDS}(\tau, \mathcal{T}) \in [0, 1]$, where $\text{GDS} = 1$ denotes full task completion and $\text{GDS} = 0$ denotes no progress.
*   **Operational Requirements in Source Paper:**
    *   In Khanal26's 396-task benchmark, tasks were explicitly engineered with 3 to 10 milestone subtasks.
    *   Programmatic verification hooks were embedded into each subtask to output a boolean vector of subtask successes $[\mathbf{1}[s_1], \dots, \mathbf{1}[s_m]]$ upon trajectory completion.

### B. Reliability Decay Slope (RDS) — Section 3.2 (Equation 4) & Section 5.2 (Table 5/8)
$$\text{RDS}(\mathcal{M}) = \frac{\sum_b (b - \bar{b})(\text{Metric}(\mathcal{M}, b) - \overline{\text{Metric}})}{\sum_b (b - \bar{b})^2}$$
*   **Mathematical Formulation:**
    *   Linear regression coefficient of model performance across integer bucket indices $b \in \{1, 2, 3, 4\}$ (corresponding to Short, Medium, Long, Very Long / Levels 1–4).
    *   $\bar{b} = 2.5$; $\sum_b (b - \bar{b})^2 = (1-2.5)^2 + (2-2.5)^2 + (3-2.5)^2 + (4-2.5)^2 = 2.25 + 0.25 + 0.25 + 2.25 = 5.0$.
*   **Published Metric Variants:**
    1.  **GDS-based RDS (Theoretical Formulation, Eq. 4):** Regresses bucket-average $\text{GDS}(\mathcal{M}, b)$ against $b$.
    2.  **Pass@1-based RDS (Empirical Benchmark Tables 5 & 8):** Regresses bucket-average $\text{pass@1}(\mathcal{M}, b)$ against $b$. The authors report this directly as a summary of the Reliability Decay Curve when partial credit is omitted.

---

## 3. Audit of Existing Dataset and Task Corpus

We audited the 120 task definitions (`configs/task_schema.py`, `tasks/`) and the 360 raw Phase 4 trajectory records (`results/phase4/khanal/raw/`):

| Component | What Our Existing System Contains | What Khanal26 GDS/RDS Requires | Gap Status |
| :--- | :--- | :--- | :--- |
| **Subtask Decompositions** | Conceptual node labels in `dependency_structure.nodes` (e.g. `['Read YAML', 'Extract repo name', 'Write file']`). | Formally verifiable subtask targets $\{s_i\}$. | **Incomplete / Descriptive Only** |
| **Criticality Weights** | None. No weights exist in the task JSONs. | Explicit weights $\{w_i\}$ with $\sum w_i = 1$. | **MISSING** |
| **Subtask Evaluators** | `evaluation_procedure.rules` evaluates only terminal workspace state. | Programmatic evaluators for each subtask $s_i$. | **MISSING** |
| **Rule Distribution** | 48 out of 120 tasks have only $M=1$ rule (e.g. `.eval.py` passing). 72 tasks have $M \ge 2$ rules. | Multi-component subtasks on all tasks. | **Partially Bounded** |
| **Trajectory Logs** | Terminal boolean `success`, coarse unweighted `partial_completion`, and failure messages. | Boolean completion vector $[\mathbf{1}[s_1], \dots, \mathbf{1}[s_m]]$. | **MISSING** |
| **Workspace State** | Workspaces were ephemeral and cleaned up after execution (`workspace.cleanup()`). | Persistent or replayable intermediate states. | **Unavailable Retrospectively** |

---

## 4. Minimum Additional Requirements Identified

The minimum requirements preventing an exact, non-adaptive computation of Khanal26 GDS on the 360 Phase 4 trajectories are:
1.  **Missing Subtask Criticality Weights:** Our task corpus lacks ground-truth weights $w_i$. Defining them post-hoc would constitute newly authored benchmark design.
2.  **Missing Subtask-Level Evaluator Outputs:** The frozen trajectories do not record individual subtask success vectors; 40% of the tasks possess only an all-or-nothing single rule.

---

## 5. Candidate Methodological Adaptations for User Approval

To compute GDS and RDS without arbitrarily inventing unvetted metrics, we present three concrete options:

### Option 1: Rule-Fraction Proxy GDS (Heuristic Structural Adaptation)
*   **Operationalization:** For each task, treat each rule in `evaluation_procedure.rules` as an equally weighted subtask ($w_i = 1/M$).
    $$\text{GDS}_{\text{rules}}(\tau) = \frac{\text{Number of Passing Rules}}{\text{Total Rules } M}$$
    For the 48 single-rule tasks ($M=1$), $\text{GDS}_{\text{rules}} \in \{0, 1\}$. For multi-rule tasks ($M \in [2, 6]$), it provides fractional credit.
*   **Pros:** Requires zero subjective labeling; computable directly from recorded `failure_information`.
*   **Cons:** 40% of tasks collapse to binary pass@1; treats disparate final assertions as "subtasks".

### Option 2: Observable Dependency-Node Trace Matching (Semantic Adaptation)
*   **Operationalization:** Match the agent's observable tool actions and observations against the strings in `dependency_structure.nodes` with uniform weights $w_i = 1/N$.
*   **Pros:** Uses the task's stated dependency graph.
*   **Cons:** Requires authoring heuristic action-matching rules or an LLM judge, which introduces subjective noise and potential contamination.

### Option 3: Published Pass@1-based RDS (Faithful Empirical Formulation)
*   **Operationalization:** Follow Khanal et al.'s empirical Table 5/8 definition directly by computing the Reliability Decay Slope on the verified $k=3$ pass rates ($L1=0.678, L2=0.533, L3=0.367, L4=0.311$):
    $$\text{RDS}_{\text{pass@1}} = \frac{\sum_{b=1}^4 (b - 2.5)(\text{pass@1}(b) - \overline{\text{pass@1}})}{5.0}$$
*   **Pros:** 100% faithful to the published paper's empirical methodology; requires zero invented weights or proxy evaluators; uses our audited Phase 4.1 data directly.
*   **Cons:** Does not evaluate subtask-level GDS.

---

## 6. Current Status and Recommendation

Execution is paused. In accordance with the Phase 4.1 audit and user instructions, **no subtask decompositions or weights have been fabricated**.

We recommend:
1.  Computing **Option 3 ($\text{RDS}_{\text{pass@1}}$)** as a primary faithful reproduction of the paper's decay slope table.
2.  Optionally pairing it with **Option 1 ($\text{GDS}_{\text{rules}}$ and $\text{RDS}_{\text{GDS-rules}}$)** explicitly documented as a *Methodological Adaptation*.
