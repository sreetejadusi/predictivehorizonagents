# Objective 2: Intervention Policy Refinement and Gating Enhancements

**Date:** 2026-10-22  
**Deliverable Path:** `results/phase_improve/stage4_6/objective2/intervention_policy_refinement.md`  

---

## 1. Executive Summary

This report establishes the refined intervention policy and gating mechanisms designed to eliminate the false-negative failure modes uncovered during the Stage 2/3 diagnostic audit.

The improved policy retains the approved action taxonomy (`ACT_0` to `ACT_5`), budget constraints ($K_{\text{max}} = 2$), cooldown requirements ($\Delta t \ge 2$), and operational headroom floors ($b_t \ge 2$), while resolving three specific structural blind spots:

1. **Deliverable Gate File Discovery Expansion:**
   Expanded `check_task_deliverables()` beyond the narrow `rule.type == "file_exists"` filter to audit **all** evaluation rules requiring file artifacts (e.g., `json_equals`, `file_contains`, `file_not_empty`, `python_execution_output_matches`, and `expected_final_state`).
2. **Target File Modification Verification:**
   When the agent calls `finish()` on tasks involving script debugging or file editing, the gate verifies whether editable workspace files (e.g., `counter.py`) were actually updated or remain identical to their initial broken state. If untouched, `ACT_3` blocks finish and demands saving the fix to disk.
3. **Parse Error & Consecutive Error Circuit Breaker:**
   Added a dedicated post-execution circuit breaker for consecutive tool failures (`consec_errors >= 2`) or repeated JSON quoting failures (`tool_name == "parse_error"`). This triggers actionable guidance before budget exhaustion.
4. **Empirically Calibrated Risk Thresholds:**
   Integrated the data-driven operating thresholds established in Objective 1 ($\tau_{\text{immin}} = 0.08$, $\tau_{\text{reassess}} = 0.45$, $\tau_{\text{plan}} = 0.30$, $\tau_{\text{halt}} = 0.75$).

---

## 2. Refined Decision Logic Architecture

```mermaid
flowchart TD
    PreAction[Pre-Action Evaluation Hook] --> CheckDeliverable{tool == 'finish'?}
    CheckDeliverable -- Yes --> CheckMissing{Missing deliverables or unmodified target file?}
    CheckMissing -- Yes --> ACT3[ACT_3: Deliverable Gate Block]
    CheckMissing -- No --> CheckHalt
    
    CheckDeliverable -- No --> CheckStreak{Consecutive Repetition streak >= 3?}
    CheckStreak -- Yes --> CheckRiskRep{P_immin >= 0.08 OR cum_errors >= 1?}
    CheckRiskRep -- Yes --> ACT4[ACT_4: Repetition Gate Block]
    CheckRiskRep -- No --> CheckHalt
    
    CheckStreak -- No --> CheckHalt{P_term >= 0.75 AND P_immin >= 0.15?}
    CheckHalt -- Yes --> ACT5[ACT_5: Safe Episode Halt]
    CheckHalt -- No --> ACT0_Pre[ACT_0: Permit Action]

    PostExec[Post-Execution Evaluation Hook] --> CheckErr{Tool Error OR consec_errors >= 2?}
    CheckErr -- Yes --> CheckReassessRisk{P_term >= 0.45 OR consec_errors >= 2?}
    CheckReassessRisk -- Yes --> ACT2[ACT_2: Approach Reassessment Notice]
    CheckReassessRisk -- No --> ACT0_Post
    
    CheckErr -- No --> CheckCleanMilestone{Step in 4..7 AND cum_errors == 0 AND P_term >= 0.30?}
    CheckCleanMilestone -- Yes --> ACT1[ACT_1: Plan Self-Check Notice]
    CheckCleanMilestone -- No --> ACT0_Post[ACT_0: Continue Observation]
```

---

## 3. Detailed Policy Rules and Calibrated Thresholds

### Rule 1: ACT_5 Execution Budget Halt (Safe Truncation)
- **Preconditions:**
  - $P_{\text{term}} \ge 0.75$ (lowered from $0.90$)
  - $P_{\text{immin}} \ge 0.15$ (lowered from $0.50$)
  - $\text{repetition\_streak} \ge 4$
  - Step index $t \ge 5$
  - Remaining headroom $b_t \ge 3$
- **Effect:** Immediately terminates the trajectory to prevent fruitless token expenditure when terminal failure is mathematically certain and the model is looping uncontrollably.

### Rule 2: ACT_4 Repetition Gate (Pre-Action Tool Suppression)
- **Preconditions:**
  - $\text{repetition\_streak} \ge 3$
  - $P_{\text{immin}} \ge 0.08$ OR $\text{cum\_errors} \ge 1.0$
  - Remaining headroom $b_t \ge 2$
- **Effect:** Blocks tool execution, returns synthetic guidance observation redirecting the model to switch tools or alter arguments.

### Rule 3: ACT_3 Deliverable Gate (Premature Finish Interception)
- **Preconditions:**
  - Agent proposes `finish()` tool call.
  - EITHER of the following conditions is met:
    1. **Missing Deliverable:** Any file specified in `task.target_file`, `task.deliverables`, `task.expected_files`, `task.expected_final_state.files`, or required by evaluation rules (`file_exists`, `json_equals`, `file_contains`, `file_not_empty`, `python_execution_output_matches`) does not exist on disk.
    2. **Unmodified Target File:** An editable script present in initial workspace state (e.g., `counter.py`) has identical file content to its initial broken state, or was never modified by a file editing tool.
- **Effect:** Blocks `finish()`, returns detailed synthetic observation naming the specific missing files or reminding the agent to save its modifications to disk.

### Rule 4: ACT_2 Approach Reassessment (Post-Error Diagnostic Guidance)
- **Preconditions:**
  - Prior action produced an error (or `consec_errors >= 1.0`).
  - EITHER of the following triggers is met:
    1. $P_{\text{term}} \ge 0.45$ (lowered from $0.65$).
    2. `consec_errors >= 2.0` (catastrophic multi-step error loop, including JSON `parse_error`).
  - Remaining headroom $b_t \ge 2$, cooldown elapsed $\ge 2$, budget remaining.
- **Effect:** Appends diagnostic guidance to tool observation. If caused by JSON quoting/syntax, injects specific formatting advice.

### Rule 5: ACT_1 Plan Self-Check (Reflective Mid-Trajectory Checkpoint)
- **Preconditions:**
  - Step index $t \in [4, 7]$
  - $\text{cum\_errors} == 0$ (clean execution so far)
  - No prior interventions applied ($k_t == 0$)
  - $P_{\text{term}} \ge 0.30$ (lowered from unattainable $0.70$)
  - Remaining headroom $b_t \ge 2$
- **Effect:** Appends reflective checkpoint guidance reminding the agent to verify its progress against task criteria before concluding.

---

## 4. Refined Prompt Templates

### Refined ACT_2 (JSON Quoting and Syntax Clarification)
```
[SUPERVISOR NOTICE]: The previous tool call failed with an error. If this was a JSON parse error, avoid nesting single and double quotes inside JSON string values. Inspect existing workspace files and use standard tools (such as write_file) rather than complex shell quoting.
```

### Refined ACT_3 (Deliverable and Target File Protection)
```
[SUPERVISOR NOTICE]: Task completion rejected. The required deliverable file(s) are missing from the workspace: {missing_files}. You must generate the required output files before calling finish.
```
And for unmodified scripts:
```
[SUPERVISOR NOTICE]: Task completion rejected. The target file '{target_file}' has not been modified on disk. If you tested a fix in the python REPL, you must use 'write_file' to write the updated code to disk before finishing.
```
