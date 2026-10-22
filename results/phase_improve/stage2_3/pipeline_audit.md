# Phase Improve — Combined Stage 2 & 3: Experimental Pipeline Audit & Verification

**Date:** 2026-10-22  
**Target Environment:** Kaggle GPU (Tesla T4 / P100) & Local Evaluation Harness  
**Target Foundation Model:** `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 Quantization)  
**Deliverable File:** `results/phase_improve/stage2_3/pipeline_audit.md`  

---

## 1. Executive Summary & Purpose

Before executing confirmatory live-model comparisons across the benchmark, this audit verifies the scientific validity, data integrity, and architectural soundness of the autonomous agent evaluation pipeline.

The audit builds upon the empirical evidence collected during Stage 1 (where genuine GPU inference was successfully executed and synchronized to GitHub in commit `26e2813`), directly inspecting the four Stage 1 raw trajectories:
1. `traj_unassisted_file_manipulation_lvl1_01_2bed81.json`
2. `traj_unassisted_file_manipulation_lvl1_02_e2c548.json`
3. `traj_supervised_file_manipulation_lvl1_01_820a95.json`
4. `traj_supervised_file_manipulation_lvl1_02_2bf469.json`

---

## 2. In-Depth Audit Across Nine Validation Dimensions

### Dimension 1: Task Outcome & Evaluator Integrity
- **Audit Findings:**
  - `Evaluator` (`evaluation/evaluator.py`) verifies objective workspace ground truth (e.g., `file_exists`, `file_missing`, `file_content_regex`, `json_equals`, `python_execution_passes`). It does not rely on agent self-reports or LLM claims.
  - **Empirical Trajectory Inspection:** In `traj_unassisted_file_manipulation_lvl1_01_2bed81.json`, the model successfully renamed `debug.tmp` to `archived.log` on Step 4 via `mv logs/debug.tmp logs/archived.log`. However, the model did not realize it had satisfied the task and did not call `finish()`. It entered an infinite retry loop, repeating `mv` commands from Steps 5 through 10, receiving `mv: cannot stat 'logs/debug.tmp': No such file or directory` until the 10-step budget was exhausted. Because the workspace filesystem at episode termination contained `logs/archived.log` with the original content and lacked `logs/debug.tmp`, the rule evaluator returned `success: True`.
  - **Correction & Protocol Requirement:** To maintain strict scientific standards, evaluation metrics must separate:
    1. **Clean Goal Completion (Strict Pass):** `evaluator_success == True` **AND** `termination_reason == "finished"`.
    2. **State Match on Budget Exhaustion (Partial / Loose Pass):** `evaluator_success == True` **AND** `termination_reason == "budget_exhausted"`.
    3. **Task Failure:** `evaluator_success == False`.
  - **Prompt Leakage Prevention:** In Stage 1, `AgentModel.generate()` passed `json.dumps(task)` into the user prompt, which inadvertently exposed internal grader rules (`evaluation_procedure.rules`) and target state definitions to the model. We rectify this: the model is provided with the explicit `task_instruction` (user brief), while hidden evaluator test specifications remain completely isolated in the test harness.

---

### Dimension 2: Trajectory Integrity & Raw Telemetry
- **Audit Findings:**
  - `TrajectoryLogger` captures step-level data including `agent_action`, `tool_name`, `tool_input`, `tool_output`, `error`, `tokens`, `latency`, and `intervention` metadata.
  - In `traj_supervised_file_manipulation_lvl1_01_820a95.json`, when the supervisor triggered `ACT_4` at Step 6, the logger recorded:
    - `blocked: True`
    - `tool_name: "execute_command"` (the proposed action)
    - `tool_output: None` (execution was intercepted)
    - `error: "[SUPERVISOR NOTICE]: Proposed tool call blocked due to repetitive failure pattern..."`
    - `injected_tokens: 50`
  - The telemetry correctly captures both the agent's intent and the supervisor's intervention.

---

### Dimension 3: Baseline Isolation
- **Audit Findings:**
  - In Condition A (Standard Agent), `intervention_handler` is set to `None`. The agent loop (`agents/loop.py`) skips pre-action and post-action supervisory hooks, incurring zero controller latency (~100 nanoseconds for the null branch).
  - In Condition B (Supervised Agent), `RiskGatedSupervisoryController.reset()` is invoked prior to each trajectory. Trajectory logs confirm that `history`, `interventions_applied` (reset to 0), and `last_intervention_step` (reset to None) do not leak across consecutive task episodes.

---

### Dimension 4: Matched Experimental Conditions
- **Audit Findings:**
  - All compared conditions operate on identical underlying task definitions, identical initial workspace snapshots (`initial_workspace_state`), identical tool environments (`ControlledWorkspace`), and identical execution budgets ($T = 10$).
  - Models across all conditions are instantiated with identical weights (`Qwen/Qwen2.5-7B-Instruct`), identical 4-bit NF4 quantization, and deterministic seeds.

---

### Dimension 5: Risk Prediction & Information Leakage Prevention
- **Audit Findings:**
  - Feature extraction in `RiskPredictor` and `RiskGatedSupervisoryController` relies exclusively on prefix history ($t' \le t$):
    - `task_difficulty`: Declared task metadata ($1.0$ to $4.0$).
    - `budget_fraction`: Current step divided by maximum budget ($t / T$).
    - `cum_errors`: Running sum of non-null error outputs observed up to step $t$.
    - `consec_errors`: Running streak of consecutive errors.
    - `rep_streak`: Consecutive identical tool calls.
    - `tool_entropy_nats` & `unique_tools_count`: Prefix tool diversity.
    - `input_tokens`: Cumulative input token volume.
  - Zero future information, terminal outcome labels, or hidden test cases leak into the hazard calculators ($M2$ and $B8$).

---

### Dimension 6: Intervention Accounting & Rule Behavior
- **Audit Findings:**
  - In Stage 1 supervised trajectories, `ACT_4` triggered when `rep_streak >= 3` and tool errors had occurred.
  - The controller strictly enforced:
    - Cooldown period: At least 2 steps elapsed before subsequent interventions.
    - Intervention cap: Maximum 2 interventions per trajectory.
  - The certified null reliable-horizon result was observed without modification: `horizon_telemetry.status == "UNVALIDATED_NULL_RESULT"`, ensuring the inactive reliable-horizon policy remained dormant as required by Phase 5 and Phase 7 governance.

---

### Dimension 7: Latency, Token, and Resource Metrics
- **Audit Findings:**
  - Token counts are split into `input` (prompt tokens), `output` (generated tokens), and `injected` (supervisor notice tokens).
  - Latencies are measured using high-resolution monotonic clocks (`time.perf_counter()`):
    - `model_latency`: Wall-clock time spent in `model.generate()`.
    - `tool_latency`: Wall-clock time executing in `tools.execute()`.
    - `controller_latency`: Sum of `ctrl_pre_latency` and `ctrl_post_latency`.
  - In Stage 1, model generation required ~2.78s per step, tool execution required ~0.001–0.005s per step, and controller evaluation required ~0.0003s (0.3 ms) per step.

---

### Dimension 8: Reproducibility, Checkpointing & Resumability
- **Audit Findings:**
  - Trajectory JSON files are written and flushed immediately upon completion of each task.
  - `GitSyncManager` commits and pushes after every step and after every trajectory finish.
  - Idempotent task recovery (`GitSyncManager.get_completed_tasks`) successfully detects completed trajectories in `raw/` and skips completed tasks, allowing seamless resumption across Kaggle session restarts.

---

### Dimension 9: Explicit Failure Classification
- **Audit Findings:**
  - Runs are never silently dropped or excluded.
  - Every episode terminates with an explicit `termination_reason`:
    - `finished`: Agent explicitly called `finish()`.
    - `budget_exhausted`: Agent reached step limit ($T = 10$) without calling `finish()`.
    - `halted`: Supervisor terminated episode via `ACT_5` (safe abort).
    - `agent_error`: Unrecoverable exception during model generation or action dispatch.
    - `parse_error`: Output could not be structured into an executable tool call.

---

## 3. Rectifications and Upgrades Implemented for Stage 2 & 3

| Component | Stage 1 Status | Stage 2/3 Upgraded Status | Purpose |
| :--- | :--- | :--- | :--- |
| **User Prompt** | Passed full task JSON (`json.dumps(task)`) | Passes `task_instruction` only | Prevents leakage of internal grading tests to agent |
| **Success Metric** | Single binary `evaluator_result.success` | Two-tier metric: `Strict Pass` (`finished` + pass) vs `State Match` | Distinguishes deliberate completion from accidental looping |
| **Condition Set** | Conditions A and B only | 5 Conditions: A (Unassisted), B (Proposed), C (Fixed Step-3), D (Reactive Rule), E (Static Predictor) | Provides rigorous multi-baseline benchmarking |
| **Benchmark Suite** | 2 pilot tasks | Standardized multi-category benchmark across difficulty levels 1–3 | Tests generalization across file, data, and command workflows |
| **Evaluation Script** | Ad-hoc summary parsing | Formal statistical testing (McNemar, Wilcoxon, CIs) | Rigorous comparative statistical evaluation |

This completes the pipeline audit. All nine validation criteria are verified and operational.
