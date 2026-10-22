# Phase Improve — Combined Stage 2 & 3: Frozen Experimental Protocol

**Document Version:** 1.0 (FROZEN PRIOR TO CONFIRMATORY RUNS)  
**Date:** 2026-10-22  
**Target Environment:** Kaggle GPU (Tesla T4 / P100)  
**Target Foundation Model:** `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 Quantization)  
**Deliverable File:** `results/phase_improve/stage2_3/frozen_experimental_protocol.md`  

---

## 1. Protocol Pre-Registration & Scientific Guardrails

This document establishes the pre-registered experimental design and statistical evaluation protocol for the live-model comparison in Phase Improve Stage 2 & Stage 3.

### Core Scientific Guardrails:
1. **Pre-Registration Invariant:** This protocol is locked prior to executing any confirmatory experimental trials. No adjustments to policy thresholds, sample sizes, inclusion criteria, or statistical tests are permitted post-hoc.
2. **Pilot Segregation:** The four pilot trajectories collected during Stage 1 (`traj_unassisted_*_2bed81`, `traj_unassisted_*_e2c548`, `traj_supervised_*_820a95`, `traj_supervised_*_2bf469`) serve strictly as preflight systems validation. They are explicitly excluded from confirmatory statistical testing.
3. **Strict Policy Freeze:** The supervisory controller's policy parameters ($\tau_{\text{immin}}=0.50, \tau_{\text{reassess}}=0.65, \tau_{\text{plan}}=0.70, \tau_{\text{halt}}=0.90$, cooldown=2, max=2) and hazard weights ($M2$, $B8$) remain strictly frozen. The certified null reliable-horizon result ($H^* = 0$, inactive) remains dormant.
4. **Honest Reporting:** The goal of this evaluation is to establish whether closed-loop supervisory control improves real task outcomes under foundation-model execution, not to guarantee or manufacture a positive result. Null or negative outcomes will be fully documented and analyzed.

---

## 2. Experimental Conditions

The evaluation investigates up to five experimental conditions using matched task environments, identical initial workspace states, and identical execution budgets ($T = 10$):

```
+────────────────────────────────────────────────────────────────────────────────────────────────────+
|                                EXPERIMENTAL CONDITIONS INVENTORY                                   |
+───────────┬──────────────────────────────────┬─────────────────────────────────────────────────────+
| CONDITION | IDENTIFIER                       | SPECIFICATION                                       |
+───────────┼──────────────────────────────────┼─────────────────────────────────────────────────────+
| A         | BASE_0_NO_INT (Unassisted)       | Pure autonomous agent execution; supervisor off.     |
| B         | POL_ADAPT_RISK_GATED (Proposed)  | Dynamic M2/B8 risk gating with post-reassessment.   |
| C         | BASE_1_FIXED_STEP3 (Fixed-Step)  | Unconditional ACT_1 plan check injected at Step 3.  |
| D         | BASE_2_REACTIVE (Reactive Rule)  | ACT_4 repetition gate on streak >= 3; no risk model.|
| E         | BASE_3_STATIC_PREDICTOR (Static) | Static hazard threshold trigger without adaptation. |
+───────────┴──────────────────────────────────┴─────────────────────────────────────────────────────+
```

### Detailed Condition Definitions:
- **Condition A (Standard Agent Baseline):** Supervisory control disabled (`intervention_handler=None`). Actions are executed directly in `ControlledWorkspace`.
- **Condition B (Proposed Supervisory Method):** Full `RiskGatedSupervisoryController` enabled with prefix risk evaluation ($M2, B8$), pre-action gating (`ACT_3`, `ACT_4`), post-execution reassessment (`ACT_1`, `ACT_2`), and safe halt (`ACT_5`).
- **Condition C (Fixed-Intervention Baseline):** At Step $t = 3$, the supervisor unconditionally injects an `ACT_1` plan verification notice into the agent's observation. At all other steps, it permits normal execution.
- **Condition D (Reactive Rule-Based Baseline):** Interventions are triggered purely by observable runtime signals without learned risk models:
  - If identical action streak $\ge 3$, triggers `ACT_4` (Repetition Gate).
  - If a tool returns an execution error, injects `ACT_2` (Error Reassessment).
- **Condition E (Static Prediction Baseline):** Triggers an intervention when the raw uncalibrated composite risk exceeds $0.50$, without post-intervention reassessment, dynamic cooldown adaptation, or multi-tier rule gating.

---

## 3. Benchmark Tasks and Stratification

The benchmark suite consists of **10 standardized tasks** stratified across four core task categories and difficulty levels 1 through 3 from the 120-task repository:

| Task Index | Task ID | Category | Difficulty | Primary Challenge |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `file_manipulation_lvl1_01` | File Manipulation | 1 | Finding and renaming single `.tmp` file |
| 2 | `file_manipulation_lvl1_02` | File Manipulation | 1 | Filtering and cleaning non-image files |
| 3 | `file_manipulation_lvl2_01` | File Manipulation | 2 | Multi-directory reorganization and sorting |
| 4 | `data_processing_lvl1_01` | Data Processing | 1 | Parsing CSV and extracting statistics |
| 5 | `data_processing_lvl2_01` | Data Processing | 2 | Aggregating and transforming nested JSON |
| 6 | `programming_debugging_lvl1_01`| Programming & Debug | 1 | Fixing off-by-one error in Python script |
| 7 | `programming_debugging_lvl2_01`| Programming & Debug | 2 | Resolving missing import and runtime crash |
| 8 | `composite_lvl1_01` | Composite Workflow | 1 | Multi-step extract, process, and save |
| 9 | `composite_lvl2_01` | Composite Workflow | 2 | Chained file inspection and data aggregation |
| 10 | `api_workflows_lvl1_01` | API Workflows | 1 | Fetching mock API and caching response |

### Task Inclusion Criteria:
- Must have an automated, rule-based verification procedure in `evaluation_procedure`.
- Must have verified initial workspace fixtures (`initial_workspace_state`).
- Solvable within a 10-step execution budget.

---

## 4. Execution Design & Control Variables

1. **Paired-Trial Design:** Every task instance is executed across compared conditions with identical initial workspace contents and identical random seeds ($Seed = 42$).
2. **Execution Order Counterbalancing:** Tasks are executed in interleaved order across conditions to control for any transient system-level effects on Kaggle.
3. **Execution Budget:** Fixed at $T = 10$ steps across all conditions.
4. **Model Configuration:**
   - Model ID: `Qwen/Qwen2.5-7B-Instruct`
   - Quantization: 4-bit NF4 (`BitsAndBytesConfig`)
   - Sampling: Deterministic temperature ($T = 0.7$) with fixed seed.
5. **Prompt Policy:** The agent prompt receives `task_instruction` exclusively, guaranteeing no leakage of hidden evaluation tests.

---

## 5. Outcome Measures & Statistical Analysis Plan

### 5.1 Primary Outcome
- **Evaluator-Confirmed Task Success Rate ($P_{\text{success}}$):** Binary indicator ($1$ or $0$) determined by ground-truth rule evaluation on the physical workspace state.
  - **Strict Goal Completion:** `evaluator_success == True` **AND** `termination_reason == "finished"`.
  - **Overall State Match:** `evaluator_success == True`.

### 5.2 Secondary Outcomes
1. **Failure Rate & Termination Breakdown:** Proportions terminating with `finished`, `budget_exhausted`, `halted`, or `error`.
2. **Step Efficiency:** Number of steps required to reach completion.
3. **Intervention Activity:**
   - Total interventions dispatched per trajectory.
   - Frequency of each intervention action (`ACT_1` through `ACT_5`).
   - Blocked tool call count (`ACT_4`).
4. **Token Overhead:** Total input, output, and supervisor-injected tokens.
5. **Latency Overhead:** Model generation latency vs tool execution latency vs controller computation latency.

### 5.3 Hypothesis Testing & Statistical Methods
- **Paired Binary Success:** Evaluated via **McNemar's Exact Test** for paired nominal data.
- **Continuous Metrics (Latency, Tokens, Steps):** Evaluated via the **Wilcoxon Signed-Rank Test** for paired non-parametric distributions.
- **Confidence Intervals:** 95% Wilson score intervals for binomial proportions; 95% bootstrap intervals for continuous differences.
- **Handling Incomplete Runs:** Unfinished runs, budget exhaustions, and execution errors are retained in the denominator. Silently excluding unsuccessful runs is strictly prohibited.

---

## 6. Run Exclusion Rules

A trial may be excluded from the analysis **only** under the following pre-declared conditions, which must be logged with timestamp and diagnostic evidence before analyzing outcomes:
1. **Hardware OOM / Kernel Crash:** Kaggle GPU allocation terminated externally by the host runtime before episode start.
2. **Infrastructure Network Failure:** Hugging Face model weight download timeout during initial initialization.

No trial may be excluded based on model behavior, supervisor intervention choices, or task failure.
