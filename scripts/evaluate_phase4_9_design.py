#!/usr/bin/env python3
"""
Phase 4.9: Adaptive Intervention & Horizon-Reshaping Design Evaluation
Analyzes historical telemetry to evaluate Policy A (Fixed), Policy B (Reactive),
Policy C (Predictive), and Policy D (Closed-Loop Horizon Reshaping) across the
310 unseen evaluation trajectories.

Generates machine-readable design specifications and comparative offline telemetry.
"""

import os
import sys
import json
import glob
import math
from collections import Counter, defaultdict

def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))

def main():
    print("=== Phase 4.9: Adaptive Intervention & Horizon-Reshaping Evaluation ===")
    
    # 1. Load 310 unseen evaluation trajectories
    raw_files = sorted(glob.glob("results/phase4/khanal/raw/*.json"))
    with open("results/phase4/mop_pilot_trajectories.json", "r") as f:
        pilot_list = json.load(f)
    pilot_ids = {t["metadata"]["trajectory_id"] for t in pilot_list}
    
    eval_trajs = []
    for fp in raw_files:
        with open(fp, "r") as f:
            d = json.load(f)
        if d["metadata"]["trajectory_id"] not in pilot_ids:
            eval_trajs.append(d)
            
    n_total = len(eval_trajs)
    n_succ = sum(1 for t in eval_trajs if t["metadata"]["success"])
    n_fail = n_total - n_succ
    print(f"Loaded {n_total} evaluation trajectories (Success={n_succ}, Failure={n_fail})")
    
    # Load Phase 4.4 composite predictions
    with open("results/phase4/phase4_4_online_failure_evaluation.json", "r") as f:
        p4_4_data = json.load(f)
    comp_cm = p4_4_data["eval_benchmark"]["composite"]["confusion_matrix"]
    
    # -------------------------------------------------------------------------
    # Policy A: Fixed-Step Intervention (t = 5)
    # -------------------------------------------------------------------------
    pa_trig = [t for t in eval_trajs if len(t["steps"]) >= 5]
    pa_n = len(pa_trig)
    pa_tp = sum(1 for t in pa_trig if not t["metadata"]["success"]) # Failures that reach t=5
    pa_fp = sum(1 for t in pa_trig if t["metadata"]["success"])     # Successes that reach t=5
    pa_fpr = pa_fp / n_succ
    pa_rec = pa_tp / n_fail
    
    # -------------------------------------------------------------------------
    # Policy B1: Reactive on First Error (f_err >= 1)
    # -------------------------------------------------------------------------
    pb1_trig = [t for t in eval_trajs if any(s.get("error") is not None for s in t["steps"])]
    pb1_n = len(pb1_trig)
    pb1_tp = sum(1 for t in pb1_trig if not t["metadata"]["success"])
    pb1_fp = sum(1 for t in pb1_trig if t["metadata"]["success"])
    pb1_fpr = pb1_fp / n_succ
    pb1_rec = pb1_tp / n_fail
    
    # -------------------------------------------------------------------------
    # Policy B2: Reactive on Cumulative Errors (f_err >= 3)
    # -------------------------------------------------------------------------
    pb2_trig = []
    for t in eval_trajs:
        errs = sum(1 for s in t["steps"] if s.get("error") is not None)
        if errs >= 3:
            pb2_trig.append(t)
    pb2_n = len(pb2_trig)
    pb2_tp = sum(1 for t in pb2_trig if not t["metadata"]["success"])
    pb2_fp = sum(1 for t in pb2_trig if t["metadata"]["success"])
    pb2_fpr = pb2_fp / n_succ
    pb2_rec = pb2_tp / n_fail
    
    # -------------------------------------------------------------------------
    # Policy C: Prediction-Guided Intervention (p_hat >= 0.56)
    # -------------------------------------------------------------------------
    pc_n = comp_cm["tp"] + comp_cm["fp"]
    pc_tp = comp_cm["tp"]
    pc_fp = comp_cm["fp"]
    pc_fpr = comp_cm["fpr"]
    pc_rec = comp_cm["recall"]
    
    # -------------------------------------------------------------------------
    # Policy D: Closed-Loop Horizon Reshaping
    # -------------------------------------------------------------------------
    # Contraction candidate: severely trapped looping runs (p_hat >= 0.80 / streak >= 3)
    # Expansion candidate: healthy long-horizon exploration (Level 4, budget_exhausted with tool diversity >= 2 in last 4 steps)
    contractions = []
    expansions = []
    premature_finish = []
    
    for t in eval_trajs:
        steps = t["steps"]
        succ = t["metadata"]["success"]
        term = t["metadata"].get("termination_reason")
        
        # Check loop entrapment (candidate for budget contraction)
        action_strings = [json.dumps(s.get("agent_action", {}), sort_keys=True) for s in steps]
        max_streak = 0
        cur_streak = 1
        for i in range(1, len(action_strings)):
            if action_strings[i] == action_strings[i-1]:
                cur_streak += 1
                if cur_streak > max_streak:
                    max_streak = cur_streak
            else:
                cur_streak = 1
                
        if max_streak >= 4 and term == "budget_exhausted" and not succ:
            # Trapped looping run that could have been contracted at step ~6
            contractions.append({
                "tid": t["metadata"]["trajectory_id"],
                "total_steps": len(steps),
                "steps_saved": max(0, len(steps) - 6)
            })
            
        # Check healthy Level 4 runs that ran out of time while actively exploring
        if "lvl4" in t["metadata"]["task"]["task_id"] and term == "budget_exhausted" and not succ:
            last_tools = [s.get("tool_name") for s in steps[-4:]]
            if len(set(last_tools)) >= 2:
                expansions.append({
                    "tid": t["metadata"]["trajectory_id"],
                    "total_steps": len(steps)
                })
                
        # Check premature finish omission (called finish in <= 4 steps and failed)
        if term == "finished" and len(steps) <= 4 and not succ:
            premature_finish.append({
                "tid": t["metadata"]["trajectory_id"],
                "total_steps": len(steps)
            })
            
    total_steps_saved_contraction = sum(c["steps_saved"] for c in contractions)
    avg_tokens_per_step = 1250 # approximate baseline token consumption per step
    estimated_tokens_saved = total_steps_saved_contraction * avg_tokens_per_step
    
    # -------------------------------------------------------------------------
    # Compile Specification & Output
    # -------------------------------------------------------------------------
    spec = {
        "metadata": {
            "phase": "4.9",
            "name": "Adaptive Intervention & Horizon-Reshaping Design Specification",
            "evaluation_population": n_total,
            "baseline_success_count": n_succ,
            "baseline_success_rate": n_succ / n_total,
            "baseline_prevalence": n_fail / n_total
        },
        "policy_comparison_telemetry": {
            "policy_a_fixed_step": {
                "name": "Policy A: Fixed-Step Intervention (t = 5)",
                "decision_rule": "Intervene at step t = 5 unconditionally on all active runs",
                "trigger_count": pa_n,
                "trigger_rate": pa_n / n_total,
                "recall_on_failures": pa_rec,
                "false_alarm_rate_on_successes": pa_fpr,
                "injected_token_overhead_total": pa_n * 75,
                "intervention_efficiency_score": pa_tp / pa_n if pa_n > 0 else 0.0
            },
            "policy_b1_reactive_first_error": {
                "name": "Policy B1: Immediate Reactive Intervention (f_err >= 1)",
                "decision_rule": "Intervene immediately upon first tool error",
                "trigger_count": pb1_n,
                "trigger_rate": pb1_n / n_total,
                "recall_on_failures": pb1_rec,
                "false_alarm_rate_on_successes": pb1_fpr,
                "injected_token_overhead_total": pb1_n * 75,
                "intervention_efficiency_score": pb1_tp / pb1_n if pb1_n > 0 else 0.0
            },
            "policy_b2_reactive_cumulative_error": {
                "name": "Policy B2: Filtered Reactive Intervention (f_err >= 3)",
                "decision_rule": "Intervene when cumulative tool errors >= 3",
                "trigger_count": pb2_n,
                "trigger_rate": pb2_n / n_total,
                "recall_on_failures": pb2_rec,
                "false_alarm_rate_on_successes": pb2_fpr,
                "injected_token_overhead_total": pb2_n * 75,
                "intervention_efficiency_score": pb2_tp / pb2_n if pb2_n > 0 else 0.0
            },
            "policy_c_prediction_guided": {
                "name": "Policy C: Prediction-Guided Intervention (p_hat >= 0.56)",
                "decision_rule": "Intervene when Phase 4.7 composite online failure risk p_hat >= 0.56",
                "trigger_count": pc_n,
                "trigger_rate": pc_n / n_total,
                "recall_on_failures": pc_rec,
                "false_alarm_rate_on_successes": pc_fpr,
                "injected_token_overhead_total": pc_n * 75,
                "intervention_efficiency_score": pc_tp / pc_n if pc_n > 0 else 0.0
            },
            "policy_d_closed_loop_horizon_reshaping": {
                "name": "Policy D: Closed-Loop Horizon Reshaping",
                "decision_rules": {
                    "contraction_rule": "Contract horizon to t + 2 upon extreme loop hazard (streak >= 4 or p_hat >= 0.80)",
                    "expansion_rule": "Expand horizon by +3 steps (up to T=18) for healthy Level 4 exploration (diverse tools, p_hat < 0.35)",
                    "interception_rule": "Intercept premature finish() at t <= 4 on multi-step tasks to verify deliverables"
                },
                "opportunities_identified": {
                    "severe_loop_contractions": len(contractions),
                    "steps_saved_by_contraction": total_steps_saved_contraction,
                    "estimated_tokens_saved_by_contraction": estimated_tokens_saved,
                    "healthy_exploration_expansion_candidates": len(expansions),
                    "premature_finish_interceptions": len(premature_finish)
                }
            }
        },
        "factorial_evaluation_design": {
            "dimension_1_predictor_quality": [
                "Uninformative Prior Baseline (p_hat = 0.46)",
                "Reactive Error Threshold (f_err >= 3)",
                "Composite Calibrated Monitor (p_hat >= 0.56)"
            ],
            "dimension_2_control_policy": [
                "Passive Monitor (Log Only, No Action)",
                "Prompt Injection (Contextual Diagnostic Feedback)",
                "Closed-Loop Horizon Reshaping (Contraction + Expansion + Finish Interception)"
            ],
            "cost_adjusted_utility_formula": "U = Delta_Success - lambda_token * Delta_Tokens - lambda_lat * Delta_Latency",
            "primary_hypothesis": "Prediction-guided horizon reshaping (Policy D) achieves superior cost-adjusted utility by minimizing false-alarm interventions while selectively reclaiming wasted looping steps."
        }
    }
    
    out_path = "results/phase4/phase4_9_adaptive_intervention_specification.json"
    with open(out_path, "w") as f:
        json.dump(spec, f, indent=2)
    print(f"Saved machine-readable specification to {out_path}")

if __name__ == "__main__":
    main()
