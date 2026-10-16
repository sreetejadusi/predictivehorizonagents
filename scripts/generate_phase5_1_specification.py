#!/usr/bin/env python3
"""
Phase 5.1: Future-Failure Label Specification Generator
Compiles rigorous future-failure label definitions, temporal leakage controls,
termination handling rules, and empirical prefix statistics from Phase 3 & 4 data.
"""

import os
import sys
import json
import glob
from collections import Counter, defaultdict

def main():
    print("=== Phase 5.1: Compiling Future-Failure Label Specifications ===")
    
    # 1. Load Phase 4 datasets (310 eval, 50 pilot)
    raw_files = sorted(glob.glob("results/phase4/khanal/raw/*.json"))
    with open("results/phase4/mop_pilot_trajectories.json", "r") as f:
        pilot_list = json.load(f)
    pilot_ids = {t["metadata"]["trajectory_id"] for t in pilot_list}
    
    eval_trajs = []
    pilot_trajs = []
    for fp in raw_files:
        with open(fp, "r") as f:
            d = json.load(f)
        if d["metadata"]["trajectory_id"] in pilot_ids:
            pilot_trajs.append(d)
        else:
            eval_trajs.append(d)
            
    print(f"Loaded {len(eval_trajs)} eval trajectories and {len(pilot_trajs)} pilot trajectories.")
    
    # Also load Phase 3 baseline trajectories
    p3_files = sorted(glob.glob("results/baseline/raw/*.json"))
    p3_trajs = [json.load(open(fp)) for fp in p3_files]
    print(f"Loaded {len(p3_trajs)} Phase 3 baseline trajectories.")
    
    # Compute prefix statistics for eval set
    prefix_stats = {}
    for dh in [1, 2, 3, 5]:
        prefix_stats[f"horizon_{dh}"] = defaultdict(int)
        
    step_counts = defaultdict(int)
    step_fail_counts = defaultdict(int)
    step_err_counts = defaultdict(int)
    
    for t in eval_trajs:
        steps = t["steps"]
        T = len(steps)
        succ = t["metadata"]["success"]
        fail = not succ
        
        cum_err = 0
        for s_idx, s in enumerate(steps, start=1):
            step_counts[s_idx] += 1
            if fail:
                step_fail_counts[s_idx] += 1
            if s.get("error") is not None:
                cum_err += 1
            if cum_err >= 1:
                step_err_counts[s_idx] += 1
                
            for dh in [1, 2, 3, 5]:
                if fail and T <= s_idx + dh:
                    prefix_stats[f"horizon_{dh}"][s_idx] += 1

    total_eval_prefixes = sum(len(t["steps"]) for t in eval_trajs)
    total_pilot_prefixes = sum(len(t["steps"]) for t in pilot_trajs)
    total_p3_prefixes = sum(len(t["steps"]) for t in p3_trajs)
    
    step_table = []
    for s in range(1, 16):
        tot = step_counts[s]
        if tot == 0:
            continue
        fails = step_fail_counts[s]
        prev = fails / tot
        h1 = prefix_stats["horizon_1"][s]
        h3 = prefix_stats["horizon_3"][s]
        step_table.append({
            "step": s,
            "total_prefixes": tot,
            "terminal_failures": fails,
            "terminal_prevalence": prev,
            "fail_within_1_step": h1,
            "fail_within_1_step_prevalence": h1 / tot,
            "fail_within_3_steps": h3,
            "fail_within_3_steps_prevalence": h3 / tot
        })

    # Termination reason distributions
    term_reasons_eval = Counter(t["metadata"].get("termination_reason") for t in eval_trajs)
    term_success_cross = defaultdict(Counter)
    for t in eval_trajs:
        r = t["metadata"].get("termination_reason")
        s = "success" if t["metadata"]["success"] else "failure"
        term_success_cross[r][s] += 1

    specification = {
        "metadata": {
            "phase": "5.1",
            "title": "Future-Failure Label Specification",
            "date": "October 12, 2026",
            "status": "Specification Frozen",
            "unit_of_analysis": "Trajectory Prefix tau_{1:t} = (x, (a_1, o_1), ..., (a_t, o_t))",
            "evaluation_population_size": len(eval_trajs),
            "pilot_population_size": len(pilot_trajs),
            "phase3_baseline_population_size": len(p3_trajs)
        },
        "unit_of_analysis_specification": {
            "definition": "A trajectory prefix tau_{1:t} represents the complete observable interaction history of an agent from task start through step t.",
            "mathematical_representation": "tau_{1:t} = (x, (a_1, o_1), (a_2, o_2), ..., (a_t, o_t))",
            "index_range": "t in {1, 2, ..., T}, where T <= 15 is the trajectory length",
            "total_instances": {
                "phase4_evaluation_partition": total_eval_prefixes,
                "phase4_pilot_partition": total_pilot_prefixes,
                "phase3_baseline_partition": total_p3_prefixes
            }
        },
        "future_failure_label_typology": {
            "label_1_terminal_task_failure": {
                "symbol": "Y_terminal(tau_{1:t})",
                "type": "Binary Categorical",
                "domain": "{0, 1}",
                "mathematical_definition": "Y_terminal(tau_{1:t}) = 1 if Evaluator(Task, FinalState) == False else 0",
                "target_question": "Will this trajectory ultimately fail to satisfy all task deliverables at episode completion?",
                "temporal_scope": "Full remaining trajectory horizon (from step t to termination T)",
                "derivation_status": "Reliably derived from existing evaluator assertions (100% verified)",
                "prevalence_at_t1": step_table[0]["terminal_prevalence"],
                "invariance": "Trajectory-invariant: constant for all prefixes t in [1, T] within the same trajectory"
            },
            "label_2_horizon_bounded_failure": {
                "symbol": "Y_{Delta h}(tau_{1:t})",
                "type": "Binary Categorical (Horizon-Parameterized)",
                "domain": "{0, 1}",
                "mathematical_definition": "Y_{Delta h}(tau_{1:t}) = 1 if (Y_terminal == 1 and T <= t + Delta h) else 0",
                "supported_horizons": [1, 2, 3, 5],
                "target_question": "Will the agent fail and terminate within the next Delta h steps?",
                "temporal_scope": "Immediate future window [t + 1, min(T, t + Delta h)]",
                "derivation_status": "Reliably derived from existing trajectory step lengths and terminal outcomes",
                "use_case": "Early-warning urgent intervention triggering (separates imminent collapse from distant eventual failure)"
            },
            "label_3_uncorrected_error_cascade": {
                "symbol": "Y_cascade(tau_{1:t})",
                "type": "Conditional Binary",
                "domain": "{0, 1, null}",
                "mathematical_definition": "Y_cascade(tau_{1:t}) = 1 if (f_err(t) >= 1 and Y_terminal == 1) else (0 if (f_err(t) >= 1 and Y_terminal == 0) else null)",
                "target_question": "Given that an observable error has occurred at or before step t, does the agent fail to recover before termination?",
                "temporal_scope": "Error recovery persistence from error onset to termination",
                "derivation_status": "Reliably derived from existing step error traces and outcomes",
                "unassisted_recovery_baseline": 0.3469
            },
            "label_4_exact_step_failure_point": {
                "symbol": "t*",
                "type": "Discrete Step Index",
                "domain": "{1, ..., T} U {undetermined}",
                "mathematical_definition": "Earliest step t* where agent action rendered subsequent task completion physically impossible",
                "target_question": "At exactly which step was the first irrecoverable mistake introduced?",
                "derivation_status": "UNDETERMINED from existing artifacts",
                "limitation_disclosure": "Preserves Phase 3.7 Methodological Audit. Without continuous intermediate filesystem snapshots, exact failure points cannot be strictly identified from text logs alone. MUST NOT be treated as ground truth."
            }
        },
        "termination_and_censoring_handling": {
            "successful_completion": {
                "termination_reason": "finished",
                "evaluator_outcome": "success",
                "Y_terminal": 0,
                "count_in_eval": term_success_cross["finished"]["success"]
            },
            "premature_completion_omission": {
                "termination_reason": "finished",
                "evaluator_outcome": "failure",
                "Y_terminal": 1,
                "count_in_eval": term_success_cross["finished"]["failure"],
                "diagnostic_nature": "Agent called finish() prematurely before fulfilling required deliverables"
            },
            "budget_exhaustion": {
                "termination_reason": "budget_exhausted",
                "step_count": 15,
                "count_in_eval": term_reasons_eval["budget_exhausted"],
                "success_count": term_success_cross["budget_exhausted"]["success"],
                "failure_count": term_success_cross["budget_exhausted"]["failure"],
                "censoring_nature": "Administrative Right-Censoring: Trajectory truncated by hard 15-step cap. Ground-truth label is strictly evaluated by final filesystem state at step 15."
            },
            "agent_infrastructure_error": {
                "termination_reason": "agent_error",
                "evaluator_outcome": "failure",
                "Y_terminal": 1,
                "count_in_eval": term_reasons_eval.get("agent_error", 0),
                "handling": "Treated as failure; infrastructure or generation crash prevented task completion"
            }
        },
        "temporal_leakage_controls": {
            "strict_causal_filtration": "Feature vector x(tau_{1:t}) must be computed strictly as a function of prefix events up to step t.",
            "strictly_prohibited_features": [
                "Total trajectory length T",
                "Future actions a_{t'} or observations o_{t'} for t' > t",
                "Terminal exit status or termination reason",
                "Evaluator rule results or post-execution assertions",
                "Post-hoc diagnostic root-cause labels (AgentRx)",
                "Future tool execution error counts f_err(t') for t' > t"
            ],
            "permitted_runtime_features": [
                "Cumulative errors up to step t: f_err(t)",
                "Action repetition streak up to step t: f_rep(t)",
                "Prefix tool entropy over window: H_w(t)",
                "Step budget consumption: t / 15",
                "Task specification metadata (difficulty level, prompt text)"
            ]
        },
        "data_derivation_matrix": {
            "reliably_derivable_from_existing_data": [
                "Terminal task outcome: Y_terminal in {0, 1}",
                "Horizon-bounded failure: Y_{Delta h} in {0, 1} for Delta h in {1, 2, 3, 5}",
                "Uncorrected error cascade: Y_cascade in {0, 1, null}",
                "Remaining execution steps: Delta t_rem = T - t",
                "All causal prefix feature vectors x(tau_{1:t})"
            ],
            "requires_new_instrumentation_or_experiments": [
                "Exact step-level irrecoverable failure point t* (requires intermediate filesystem snapshots)",
                "Counterfactual intervention outcome Y_intervened (requires live GPU execution under intervention policy)",
                "Pre-execution task difficulty classification before step 1"
            ]
        },
        "prefix_prevalence_progression": step_table
    }
    
    os.makedirs("results/phase5", exist_ok=True)
    out_path = "results/phase5/phase5_1_label_specification.json"
    with open(out_path, "w") as f:
        json.dump(specification, f, indent=2)
    print(f"Saved label specification JSON to {out_path}")

if __name__ == "__main__":
    main()
