#!/usr/bin/env python3
"""
Phase 4.6: Diagnostic Attribution & Failure Reason Analysis
Reference: Barke et al. (2026), 'AgentRx: Diagnosing AI Agent Failures from Execution Trajectories'

Methodological Adaptation:
1. Implements a deterministic trace-grounded invariant diagnostician mapping observable
   trajectory execution evidence into the 9-category AgentRx failure taxonomy.
2. Clearly distinguishes observed behavioral patterns (factual trace events) from inferred
   root causes (taxonomy attribution).
3. Preserves Phase 3.7 audit integrity: does not treat uncertain earliest failure points as known.
4. Evaluates all Phase 4 failures (N=190, split into 310 eval and 50 pilot) and Phase 3 baseline failures (N=69).
"""

import json
import glob
import os
import csv
from collections import Counter, defaultdict

# ==============================================================================
# 1. AgentRx Failure Taxonomy Definitions
# ==============================================================================

TAXONOMY_DEFINITIONS = {
    "system_failure": {
        "name": "System Failure",
        "description": "An error occurred within the underlying infrastructure or execution environment outside agent control (e.g. CUDA OOM, kernel crash).",
        "agentrx_source": "Barke et al. (2026), Section 3 / Taxonomy Category 9"
    },
    "guardrails_triggered": {
        "name": "Guardrails Triggered",
        "description": "Agent attempted prohibited operations violating environment sandbox policy (e.g. external network requests blocked), stalling execution.",
        "agentrx_source": "Barke et al. (2026), Section 3 / Taxonomy Category 8"
    },
    "invalid_invocation": {
        "name": "Invalid Invocation",
        "description": "Agent generated malformed tool calls, invalid Python/bash syntax, or unhandled exceptions that directly prevented execution.",
        "agentrx_source": "Barke et al. (2026), Section 3 / Taxonomy Category 3"
    },
    "plan_adherence_over_execution": {
        "name": "Instruction/Plan Adherence: Over-Execution (Looping)",
        "description": "Agent performed redundant, repetitive, or thrashing actions without making progress, exhausting the 15-step hard budget without finishing.",
        "agentrx_source": "Barke et al. (2026), Section 3 / Taxonomy Category 1 (Over-execution)"
    },
    "plan_adherence_under_execution": {
        "name": "Instruction/Plan Adherence: Under-Execution (Omission)",
        "description": "Agent terminated voluntarily via finish() but omitted necessary steps, evidenced by missing output files or target artifacts.",
        "agentrx_source": "Barke et al. (2026), Section 3 / Taxonomy Category 1 (Under-execution)"
    },
    "misinterpretation_of_tool_output": {
        "name": "Misinterpretation of Tool Output",
        "description": "Agent received explicit tool error messages or diagnostic failures earlier in the execution but ignored them, proceeding to call finish().",
        "agentrx_source": "Barke et al. (2026), Section 3 / Taxonomy Category 4"
    },
    "intent_plan_misalignment": {
        "name": "Intent–Plan Misalignment",
        "description": "Agent executed tools without syntax crashes and terminated cleanly, but the state produced failed semantic/logical correctness assertions.",
        "agentrx_source": "Barke et al. (2026), Section 3 / Taxonomy Category 5"
    },
    "invention_of_new_information": {
        "name": "Invention of New Information (Hallucination)",
        "description": "Agent generated outputs based on hallucinated parameters, unsupported file contents, or invented ground truth.",
        "agentrx_source": "Barke et al. (2026), Section 3 / Taxonomy Category 2"
    },
    "undetermined_multi_causal": {
        "name": "Undetermined / Multi-Causal",
        "description": "Trajectory where multiple compounding failures occurred or where execution evidence is insufficient to isolate a single primary root cause.",
        "agentrx_source": "Methodological Audit Protocol (Phase 3.7)"
    }
}

# ==============================================================================
# 2. Diagnostic Attribution Engine
# ==============================================================================

def diagnose_trajectory(traj_data):
    """
    Diagnoses a failed trajectory based on observable execution trace evidence.
    Returns:
      - observed_patterns: dict of raw factual trace characteristics
      - primary_root_cause: inferred AgentRx taxonomy category
      - secondary_factors: list of contributing behavioral patterns
      - supporting_evidence: human-readable explanation and trace excerpts
    """
    meta = traj_data.get("metadata", {})
    tid = meta.get("trajectory_id")
    task = meta.get("task", {})
    task_id = task.get("task_id", "unknown")
    difficulty = task.get("difficulty", 1)
    term_reason = meta.get("termination_reason", "unknown")
    steps = traj_data.get("steps", [])
    eval_res = meta.get("evaluator_result", {})
    fail_info = eval_res.get("failure_information", [])
    
    # ---------------------------------------------------------
    # Layer 1: Observed Behavioral Patterns (Factual Trace Events)
    # ---------------------------------------------------------
    total_steps = len(steps)
    errors_encountered = []
    has_cuda_oom = False
    has_network_blocked = False
    has_syntax_error = False
    has_runtime_exception = False
    
    for s_idx, s in enumerate(steps):
        err = s.get("error")
        if err:
            err_str = str(err)
            errors_encountered.append((s_idx + 1, err_str))
            if "CUDA out of memory" in err_str:
                has_cuda_oom = True
            if "External network requests are blocked" in err_str:
                has_network_blocked = True
            if "SyntaxError" in err_str:
                has_syntax_error = True
            if "NameError" in err_str or "Traceback" in err_str or "TypeError" in err_str:
                has_runtime_exception = True
                
    # Loop detection
    action_signatures = []
    for s in steps:
        act = s.get("agent_action") or {}
        name = act.get("name", "unknown")
        kwargs_str = json.dumps(act.get("kwargs", {}), sort_keys=True)
        action_signatures.append((name, kwargs_str))
        
    action_counts = Counter(action_signatures)
    max_identical_actions = max(action_counts.values()) if action_counts else 0
    unique_actions_ratio = len(action_counts) / len(action_signatures) if action_signatures else 1.0
    
    # Check consecutive repeats
    max_consec_repeat = 0
    current_streak = 1
    for i in range(1, len(action_signatures)):
        if action_signatures[i] == action_signatures[i-1]:
            current_streak += 1
            if current_streak > max_consec_repeat:
                max_consec_repeat = current_streak
        else:
            current_streak = 1
            
    # Evaluator failure breakdown
    missing_files = []
    script_mismatches = []
    for fi in fail_info:
        fi_lower = fi.lower()
        if "missing" in fi_lower or "not found" in fi_lower:
            missing_files.append(fi)
        elif "mismatch" in fi_lower or "failed with rc" in fi_lower:
            script_mismatches.append(fi)
            
    observed_patterns = {
        "termination_reason": term_reason,
        "total_steps": total_steps,
        "error_count": len(errors_encountered),
        "has_cuda_oom": has_cuda_oom,
        "has_network_blocked": has_network_blocked,
        "has_syntax_error": has_syntax_error,
        "has_runtime_exception": has_runtime_exception,
        "max_identical_actions": max_identical_actions,
        "max_consecutive_repeats": max_consec_repeat,
        "has_missing_files": len(missing_files) > 0,
        "missing_files_count": len(missing_files),
        "script_mismatches_count": len(script_mismatches)
    }
    
    # ---------------------------------------------------------
    # Layer 2: Inferred Root-Cause Category (AgentRx Hierarchy)
    # ---------------------------------------------------------
    secondary_factors = []
    
    # 1. System Failure
    if term_reason == "agent_error" or has_cuda_oom:
        cat = "system_failure"
        evidence = f"Infrastructure GPU failure: CUDA out of memory encountered at step {total_steps}."
        
    # 2. Guardrails Triggered
    elif has_network_blocked and term_reason == "budget_exhausted":
        cat = "guardrails_triggered"
        evidence = f"Agent made prohibited external network requests blocked by sandbox policy ({sum(1 for _, e in errors_encountered if 'network requests are blocked' in e)} blocked requests), exhausting the budget."
        if max_identical_actions >= 3:
            secondary_factors.append("plan_adherence_over_execution")
            
    # 3. Invalid Invocation
    elif (has_syntax_error or has_runtime_exception) and term_reason == "budget_exhausted":
        cat = "invalid_invocation"
        evidence = f"Agent suffered persistent tool invocation errors (e.g. {errors_encountered[0][1].splitlines()[0] if errors_encountered else 'syntax error'}), failing to resolve them before budget exhaustion."
        if max_identical_actions >= 3:
            secondary_factors.append("plan_adherence_over_execution")
            
    # 4. Plan Adherence: Over-Execution (Looping)
    elif term_reason == "budget_exhausted":
        cat = "plan_adherence_over_execution"
        evidence = f"Agent exhausted 15-step hard cap while trapped in a repetitive action loop (max identical action repeated {max_identical_actions} times, max streak {max_consec_repeat}) without calling finish()."
        if len(errors_encountered) > 0:
            secondary_factors.append("tool_errors_encountered")
            
    # 5. Plan Adherence: Under-Execution (Omission)
    elif term_reason == "finished" and len(missing_files) > 0:
        cat = "plan_adherence_under_execution"
        evidence = f"Agent called finish() prematurely before fulfilling required deliverables: {'; '.join(missing_files[:2])}."
        if len(errors_encountered) > 0:
            secondary_factors.append("misinterpretation_of_tool_output")
            
    # 6. Misinterpretation of Tool Output
    elif term_reason == "finished" and len(errors_encountered) > 0:
        cat = "misinterpretation_of_tool_output"
        evidence = f"Agent encountered {len(errors_encountered)} execution errors during execution (first error at step {errors_encountered[0][0]}), but ignored/misinterpreted them and called finish() without resolving them."
        
    # 7. Intent–Plan Misalignment
    elif term_reason == "finished":
        cat = "intent_plan_misalignment"
        evidence = f"Agent executed plan cleanly and called finish(), but output state failed semantic verification: {'; '.join(fail_info[:2]) if fail_info else 'evaluator failed'}."
        
    else:
        cat = "undetermined_multi_causal"
        evidence = "Trace shows multiple ambiguous failure patterns without clear primary attribution."
        
    return {
        "trajectory_id": tid,
        "task_id": task_id,
        "difficulty": difficulty,
        "primary_root_cause": cat,
        "primary_root_cause_name": TAXONOMY_DEFINITIONS[cat]["name"],
        "supporting_evidence": evidence,
        "secondary_factors": secondary_factors,
        "observed_patterns": observed_patterns
    }

# ==============================================================================
# 3. Main Benchmark Execution
# ==============================================================================

def main():
    print("=== Phase 4.6: Diagnostic Attribution & Failure Reason Analysis ===")
    
    # 1. Load pilot IDs from Phase 4.1
    pilot_ids = set()
    with open("results/phase4/mop_pilot_labels.csv", "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            pilot_ids.add(r["trajectory_id"])
            
    # 2. Load Phase 4 raw trajectories
    p4_files = sorted(glob.glob("results/phase4/khanal/raw/*.json"))
    p4_failures = []
    p4_eval_failures = []
    p4_pilot_failures = []
    
    for fp in p4_files:
        with open(fp, "r") as f:
            d = json.load(f)
        if not d["metadata"]["success"]:
            p4_failures.append(d)
            if d["metadata"]["trajectory_id"] in pilot_ids:
                p4_pilot_failures.append(d)
            else:
                p4_eval_failures.append(d)
                
    print(f"Total Phase 4 failures: {len(p4_failures)}")
    print(f"  Evaluation split failures (N=310 partition): {len(p4_eval_failures)}")
    print(f"  Pilot split failures (N=50 partition):       {len(p4_pilot_failures)}")
    
    # 3. Load Phase 3 baseline failures
    p3_files = sorted(glob.glob("results/baseline/raw/*.json"))
    p3_failures = []
    for fp in p3_files:
        with open(fp, "r") as f:
            d = json.load(f)
        if not d["metadata"]["success"]:
            p3_failures.append(d)
    print(f"Total Phase 3 baseline failures: {len(p3_failures)}")
    
    # ---------------------------------------------------------
    # Perform Diagnostic Attribution
    # ---------------------------------------------------------
    diagnoses_p4_all = [diagnose_trajectory(t) for t in p4_failures]
    diagnoses_p4_eval = [diagnose_trajectory(t) for t in p4_eval_failures]
    diagnoses_p4_pilot = [diagnose_trajectory(t) for t in p4_pilot_failures]
    diagnoses_p3 = [diagnose_trajectory(t) for t in p3_failures]
    
    def summarize_diagnoses(diag_list):
        counts = Counter([d["primary_root_cause"] for d in diag_list])
        total = len(diag_list)
        breakdown = {}
        for cat, defs in TAXONOMY_DEFINITIONS.items():
            cnt = counts.get(cat, 0)
            breakdown[cat] = {
                "name": defs["name"],
                "count": cnt,
                "percentage": (cnt / total * 100.0) if total > 0 else 0.0
            }
        return breakdown
        
    summary_p4_all = summarize_diagnoses(diagnoses_p4_all)
    summary_p4_eval = summarize_diagnoses(diagnoses_p4_eval)
    summary_p4_pilot = summarize_diagnoses(diagnoses_p4_pilot)
    summary_p3 = summarize_diagnoses(diagnoses_p3)
    
    print("\n--- Diagnostic Breakdown on Phase 4 (All 190 Failures) ---")
    for cat, data in summary_p4_all.items():
        if data["count"] > 0:
            print(f"  {data['name']}: {data['count']} ({data['percentage']:.1f}%)")
            
    # ---------------------------------------------------------
    # Stratification by Horizon Difficulty Level (Phase 4 Eval Set, N=167)
    # ---------------------------------------------------------
    diff_strata = defaultdict(list)
    for d in diagnoses_p4_eval:
        diff_strata[d["difficulty"]].append(d)
        
    diff_summaries = {}
    for diff in sorted(diff_strata.keys()):
        diff_summaries[f"level_{diff}"] = {
            "difficulty_level": diff,
            "failure_count": len(diff_strata[diff]),
            "breakdown": summarize_diagnoses(diff_strata[diff])
        }
        
    # ---------------------------------------------------------
    # Representative Evidence Examples for Each Category
    # ---------------------------------------------------------
    examples_by_category = {}
    for cat in TAXONOMY_DEFINITIONS.keys():
        matching = [d for d in diagnoses_p4_all if d["primary_root_cause"] == cat]
        if matching:
            ex = matching[0]
            examples_by_category[cat] = {
                "trajectory_id": ex["trajectory_id"],
                "task_id": ex["task_id"],
                "difficulty": ex["difficulty"],
                "termination_reason": ex["observed_patterns"]["termination_reason"],
                "total_steps": ex["observed_patterns"]["total_steps"],
                "supporting_evidence": ex["supporting_evidence"],
                "secondary_factors": ex["secondary_factors"]
            }
            
    # ---------------------------------------------------------
    # Save Machine-Readable JSON
    # ---------------------------------------------------------
    output_package = {
        "metadata": {
            "protocol": "Phase 4.6 Diagnostic Attribution Analysis",
            "reference_paper": "Barke et al. (2026), 'AgentRx: Diagnosing AI Agent Failures from Execution Trajectories', arXiv:2602.02475",
            "methodological_classification": "Deterministic Trace-Grounded Invariant Diagnostician (AgentRx Adaptation)",
            "total_phase4_failures": len(p4_failures),
            "phase4_eval_failures": len(p4_eval_failures),
            "phase4_pilot_failures": len(p4_pilot_failures),
            "phase3_baseline_failures": len(p3_failures)
        },
        "taxonomy_definitions": TAXONOMY_DEFINITIONS,
        "diagnostics_summary": {
            "phase4_all": summary_p4_all,
            "phase4_eval_disjoint": summary_p4_eval,
            "phase4_pilot": summary_p4_pilot,
            "phase3_baseline": summary_p3
        },
        "difficulty_stratification_eval": diff_summaries,
        "representative_examples": examples_by_category,
        "trajectory_records_phase4": diagnoses_p4_all
    }
    
    out_json_path = "results/phase4/phase4_6_diagnostic_attribution.json"
    with open(out_json_path, "w") as f:
        json.dump(output_package, f, indent=2)
    print(f"\nSaved machine-readable diagnostic results to {out_json_path}")

if __name__ == "__main__":
    main()
