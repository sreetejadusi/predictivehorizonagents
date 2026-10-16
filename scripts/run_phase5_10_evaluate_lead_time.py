#!/usr/bin/env python3
"""
Phase 5.10: Evaluate Prediction Lead Time
Evaluates how early frozen failure predictors provide warnings before trajectory termination.

Analyzes:
1. Frozen models: B3 (context), B8 (context + cum_errors), M1 (regularized logistic),
   M2 (interaction logistic), M3 (decision tree), plus frozen horizon models (h=1, 3, 5).
2. Primary benchmark: 310-trajectory held-out evaluation set (167 failures, 143 successes).
3. Generalization benchmark: 120-trajectory independent Phase 3 dataset (69 failures, 51 successes).
4. Lead time definitions:
   - First warning step: earliest prefix step where model score meets decision threshold.
   - Termination step: observed step at which trajectory ends.
   - Observed step lead time: termination step minus first warning step.
   - Observed elapsed-time lead: cumulative latency in seconds from warning to termination.
5. Established thresholds:
   - Canonical Bayes boundary: tau = 0.50
   - Phase 4 pilot-calibrated prevalence threshold: tau = 0.56
   - High-confidence thresholds: tau = 0.70, tau = 0.80
   - Reactive error baseline: f_err >= 3, f_err >= 1
6. Stratifications:
   - Task difficulty (Levels 1 to 4)
   - Termination reason (budget_exhausted vs finished vs agent_error)
   - Fixed milestones (steps 2, 4, 6, 8, 10)
7. Threshold-free trajectory dynamics and operating trade-off frontiers.
8. Trajectory-clustered bootstrap (B=1,000, seed=4242) for paired statistical comparisons.
"""

import os
import sys
import json
import csv
import math
import random
from collections import defaultdict, Counter

sys.path.insert(0, os.path.abspath("."))
from scripts.run_phase5_9_calibration import reconstruct_horizon_models_on_pilot, load_and_enrich_dataset

BOOTSTRAP_SEED = 4242
BOOTSTRAP_ITERATIONS = 1000
CORE_FEATS = [
    "task_difficulty",
    "budget_fraction",
    "cum_errors",
    "consec_errors",
    "rep_streak",
    "tool_entropy_nats",
    "unique_tools_count",
    "input_tokens"
]

# ==============================================================================
# 1. Statistical & Distribution Utilities
# ==============================================================================

def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0

def std_dev(vals):
    if len(vals) < 2: return 0.0
    m = mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))

def quantile(sorted_vals, q):
    if not sorted_vals: return 0.0
    n = len(sorted_vals)
    if n == 1: return sorted_vals[0]
    pos = q * (n - 1)
    base = int(pos)
    rest = pos - base
    if base + 1 < n:
        return sorted_vals[base] + rest * (sorted_vals[base + 1] - sorted_vals[base])
    return sorted_vals[base]

def compute_distribution_stats(vals):
    if not vals:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "iqr": 0.0,
            "q25": 0.0,
            "q75": 0.0,
            "p10": 0.0,
            "p90": 0.0,
            "min": 0.0,
            "max": 0.0
        }
    s = sorted(vals)
    q25 = quantile(s, 0.25)
    q75 = quantile(s, 0.75)
    return {
        "count": len(vals),
        "mean": round(mean(vals), 2),
        "std": round(std_dev(vals), 2),
        "median": round(quantile(s, 0.50), 2),
        "iqr": round(q75 - q25, 2),
        "q25": round(q25, 2),
        "q75": round(q75, 2),
        "p10": round(quantile(s, 0.10), 2),
        "p90": round(quantile(s, 0.90), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2)
    }

# ==============================================================================
# 2. Data Loading & Latency Enrichment Engine
# ==============================================================================

def load_trajectory_data(csv_path, raw_dir):
    """
    Loads prefix dataset, enriches with raw step latencies and tool features,
    and groups into complete trajectory records.
    """
    with open(csv_path, "r") as f:
        rows = list(csv.DictReader(f))

    traj_dict = defaultdict(list)
    for r in rows:
        traj_dict[r["trajectory_id"]].append(r)

    trajectories = {}
    for tid, t_rows in traj_dict.items():
        raw_path = os.path.join(raw_dir, f"{tid}.json")
        raw_steps = []
        if os.path.exists(raw_path):
            with open(raw_path, "r") as f:
                raw_steps = json.load(f).get("steps", [])

        # Cache step latencies
        step_latencies = {}
        for s in raw_steps:
            s_num = s.get("step_number", 0)
            tot_lat = s.get("latency", {}).get("total", 0.0)
            step_latencies[s_num] = tot_lat

        t_rows_sorted = sorted(t_rows, key=lambda x: int(x["step"]))
        consec_err = 0
        unique_tools = set()
        T_total = int(t_rows_sorted[0]["trajectory_total_steps"])
        y_terminal = int(t_rows_sorted[0]["y_terminal"])
        task_id = t_rows_sorted[0]["task_id"]
        difficulty = int(float(t_rows_sorted[0]["task_difficulty"]))
        term_reason = t_rows_sorted[0]["termination_reason"]

        step_records = []
        for r in t_rows_sorted:
            step_idx = int(r["step"])
            in_tok = 0
            if raw_steps and step_idx <= len(raw_steps):
                s_raw = raw_steps[step_idx - 1]
                if s_raw.get("error") is not None:
                    consec_err += 1
                else:
                    consec_err = 0
                tname = s_raw.get("tool_name", "none")
                unique_tools.add(tname)
                tok = s_raw.get("tokens", {})
                in_tok = tok.get("input", 0) if isinstance(tok, dict) else 0
            else:
                consec_err = int(r["cum_errors"])

            step_records.append({
                "step": step_idx,
                "task_difficulty": float(difficulty),
                "budget_fraction": float(r["budget_fraction"]),
                "cum_errors": float(r["cum_errors"]),
                "consec_errors": float(consec_err),
                "rep_streak": float(r["rep_streak"]),
                "tool_entropy_nats": float(r["tool_entropy_nats"]),
                "unique_tools_count": float(len(unique_tools) if unique_tools else 2),
                "input_tokens": float(in_tok),
                "latency_sec": step_latencies.get(step_idx, 0.0),
                "y_imminent_fail_h1": int(r["y_imminent_fail_h1"]),
                "y_imminent_fail_h3": int(r["y_imminent_fail_h3"]),
                "y_imminent_fail_h5": int(r["y_imminent_fail_h5"])
            })

        trajectories[tid] = {
            "trajectory_id": tid,
            "task_id": task_id,
            "task_difficulty": difficulty,
            "y_terminal": y_terminal,
            "termination_reason": term_reason,
            "total_steps": T_total,
            "steps": step_records
        }

    return trajectories

# ==============================================================================
# 3. Model Scoring & Score Injection
# ==============================================================================

def sigmoid(z):
    if z >= 35.0: return 1.0
    elif z <= -35.0: return 0.0
    return 1.0 / (1.0 + math.exp(-z))

def predict_logistic_row(row_feats, means, stds, weights):
    d = len(means)
    xi = [1.0] + [(row_feats[j] - means[j]) / stds[j] for j in range(d)]
    z = sum(weights[j] * xi[j] for j in range(d + 1))
    return sigmoid(z)

def predict_tree_row(row_dict, tree_node, feat_names):
    if tree_node["is_leaf"]:
        return tree_node["prob"]
    fname = tree_node["feature"]
    val = row_dict[fname]
    if val <= tree_node["threshold"]:
        return predict_tree_row(row_dict, tree_node["left"], feat_names)
    else:
        return predict_tree_row(row_dict, tree_node["right"], feat_names)

def score_trajectories(trajectories, frozen_models, horizon_models_dict=None):
    """
    Computes scores for each step in each trajectory across all frozen models.
    """
    p_b3 = frozen_models["B3_context_combined"]
    p_b8 = frozen_models["B8_context_plus_errors"]
    p_m1 = frozen_models["M1_Risk_Logistic_L2"]
    p_m2 = frozen_models["M2_Risk_Logistic_Interactions"]
    p_m3 = frozen_models["M3_Risk_Decision_Tree"]
    tree_struct = p_m3.get("tree_structure") or p_m3.get("tree")

    scored_trajectories = {}
    for tid, t_data in trajectories.items():
        scored_steps = []
        for s in t_data["steps"]:
            # Feature vectors
            x_b3 = [s["task_difficulty"], s["budget_fraction"]]
            x_b8 = [s["task_difficulty"], s["budget_fraction"], s["cum_errors"]]
            x_m1 = [s[f] for f in CORE_FEATS]
            x_m2 = [s[f] for f in CORE_FEATS] + [
                s["cum_errors"] * s["task_difficulty"],
                s["cum_errors"] * s["budget_fraction"],
                s["consec_errors"] * s["rep_streak"]
            ]

            scores = {
                "B3_context_combined": predict_logistic_row(x_b3, p_b3["means"], p_b3["stds"], p_b3["weights"]),
                "B8_context_plus_errors": predict_logistic_row(x_b8, p_b8["means"], p_b8["stds"], p_b8["weights"]),
                "M1_Risk_Logistic_L2": predict_logistic_row(x_m1, p_m1["means"], p_m1["stds"], p_m1["weights"]),
                "M2_Risk_Logistic_Interactions": predict_logistic_row(x_m2, p_m2["means"], p_m2["stds"], p_m2["weights"]),
                "M3_Risk_Decision_Tree": predict_tree_row(s, tree_struct, CORE_FEATS),
                # Rule baselines
                "B4_cum_errors": s["cum_errors"],
                "rep_streak": s["rep_streak"]
            }

            # Optional horizon models
            if horizon_models_dict:
                for h_key, h_models in horizon_models_dict.items():
                    h_m2 = h_models["M2_Risk_Logistic_Interactions"]
                    h_b8 = h_models["B8_context_plus_errors"]
                    scores[f"{h_key}_M2"] = predict_logistic_row(x_m2, h_m2["means"], h_m2["stds"], h_m2["weights"])
                    scores[f"{h_key}_B8"] = predict_logistic_row(x_b8, h_b8["means"], h_b8["stds"], h_b8["weights"])

            s_copy = dict(s)
            s_copy["scores"] = scores
            scored_steps.append(s_copy)

        t_copy = dict(t_data)
        t_copy["steps"] = scored_steps
        scored_trajectories[tid] = t_copy

    return scored_trajectories

# ==============================================================================
# 4. Lead Time Computation Engine
# ==============================================================================

def compute_trajectory_lead_times(scored_trajectories, model_key, threshold, is_error_rule=False):
    """
    Computes first warning step and observed lead times for all trajectories under a model and threshold.
    Returns:
    - failed_warned_lead_steps: list of lead times in steps (T_term - t_warn) for warned failures
    - failed_warned_lead_secs: list of lead times in seconds for warned failures
    - failed_warn_steps: list of first warning steps for warned failures
    - failed_nowarn_count: count of missed failures
    - failed_term_warn_count: count of warnings occurring at final step (lead = 0)
    - succ_warned_count: count of false warnings on successful runs
    - succ_nowarn_count: count of clean successful runs
    - succ_warn_steps: list of first warning steps on successful runs
    - trajectory_records: detailed per-trajectory audit records
    """
    failed_warned_lead_steps = []
    failed_warned_lead_secs = []
    failed_warn_steps = []
    failed_nowarn_count = 0
    failed_term_warn_count = 0

    succ_warned_count = 0
    succ_nowarn_count = 0
    succ_warn_steps = []

    trajectory_records = {}

    for tid, t_data in scored_trajectories.items():
        y_term = t_data["y_terminal"]
        T_term = t_data["total_steps"]
        steps = t_data["steps"]

        # Find earliest step where score meets threshold
        first_warn_step = None
        for s in steps:
            s_num = s["step"]
            val = s["scores"][model_key]
            if is_error_rule:
                if val >= threshold:
                    first_warn_step = s_num
                    break
            else:
                if val >= threshold:
                    first_warn_step = s_num
                    break

        if first_warn_step is not None:
            lead_steps = T_term - first_warn_step
            # Cumulative elapsed latency from step t_warn + 1 to T_term
            lead_secs = sum(s["latency_sec"] for s in steps if s["step"] > first_warn_step)

            rec = {
                "trajectory_id": tid,
                "y_terminal": y_term,
                "total_steps": T_term,
                "task_difficulty": t_data["task_difficulty"],
                "termination_reason": t_data["termination_reason"],
                "warned": True,
                "first_warn_step": first_warn_step,
                "lead_steps": lead_steps,
                "lead_secs": round(lead_secs, 2)
            }

            if y_term == 1:
                failed_warned_lead_steps.append(lead_steps)
                failed_warned_lead_secs.append(lead_secs)
                failed_warn_steps.append(first_warn_step)
                if lead_steps == 0:
                    failed_term_warn_count += 1
            else:
                succ_warned_count += 1
                succ_warn_steps.append(first_warn_step)
        else:
            rec = {
                "trajectory_id": tid,
                "y_terminal": y_term,
                "total_steps": T_term,
                "task_difficulty": t_data["task_difficulty"],
                "termination_reason": t_data["termination_reason"],
                "warned": False,
                "first_warn_step": None,
                "lead_steps": None,
                "lead_secs": None
            }
            if y_term == 1:
                failed_nowarn_count += 1
            else:
                succ_nowarn_count += 1

        trajectory_records[tid] = rec

    return {
        "failed_warned_lead_steps": failed_warned_lead_steps,
        "failed_warned_lead_secs": failed_warned_lead_secs,
        "failed_warn_steps": failed_warn_steps,
        "failed_nowarn_count": failed_nowarn_count,
        "failed_term_warn_count": failed_term_warn_count,
        "succ_warned_count": succ_warned_count,
        "succ_nowarn_count": succ_nowarn_count,
        "succ_warn_steps": succ_warn_steps,
        "trajectory_records": trajectory_records
    }

def summarize_lead_time_performance(eval_dict, total_failed, total_succ):
    w_steps = eval_dict["failed_warned_lead_steps"]
    w_secs = eval_dict["failed_warned_lead_secs"]
    f_steps = eval_dict["failed_warn_steps"]
    n_warn_fail = len(w_steps)
    n_miss_fail = eval_dict["failed_nowarn_count"]
    n_term_warn = eval_dict["failed_term_warn_count"]
    n_warn_succ = eval_dict["succ_warned_count"]

    # Actionable warnings are those with lead_steps >= 1 (before termination)
    actionable_warn_count = n_warn_fail - n_term_warn

    step_stats = compute_distribution_stats(w_steps)
    sec_stats = compute_distribution_stats(w_secs)
    warn_step_stats = compute_distribution_stats(f_steps)

    # First warning step histogram
    step_counts = Counter(f_steps)
    warn_hist = {s: step_counts.get(s, 0) for s in range(1, 16)}

    return {
        "total_failed_trajectories": total_failed,
        "total_successful_trajectories": total_succ,
        "warned_failed_count": n_warn_fail,
        "warning_coverage_failed_pct": round(n_warn_fail / total_failed * 100, 2) if total_failed else 0.0,
        "actionable_warned_before_term_count": actionable_warn_count,
        "actionable_coverage_pct": round(actionable_warn_count / total_failed * 100, 2) if total_failed else 0.0,
        "warned_at_term_zero_lead_count": n_term_warn,
        "missed_failed_count": n_miss_fail,
        "missed_failed_pct": round(n_miss_fail / total_failed * 100, 2) if total_failed else 0.0,
        "false_warning_count_succ": n_warn_succ,
        "false_warning_rate_pct": round(n_warn_succ / total_succ * 100, 2) if total_succ else 0.0,
        "lead_time_steps": step_stats,
        "lead_time_seconds": sec_stats,
        "first_warning_step_stats": warn_step_stats,
        "first_warning_step_histogram": warn_hist
    }

# ==============================================================================
# 5. Trajectory-Clustered Bootstrap Engine
# ==============================================================================

def run_lead_time_bootstrap(scored_trajectories, model_keys, threshold=0.50, n_boot=BOOTSTRAP_ITERATIONS):
    """
    Computes trajectory-clustered bootstrap 95% CIs for mean lead time, coverage,
    and paired differences against B3 and B8 on identical resampled trajectories.
    """
    random.seed(BOOTSTRAP_SEED)
    traj_list = sorted(list(scored_trajectories.keys()))
    n_trajs = len(traj_list)

    boot_coverage = {m: [] for m in model_keys}
    boot_false_alarm = {m: [] for m in model_keys}
    boot_mean_lead = {m: [] for m in model_keys}
    boot_delta_lead_vs_b3 = {m: [] for m in model_keys}
    boot_delta_lead_vs_b8 = {m: [] for m in model_keys}

    for _ in range(n_boot):
        sample_tids = random.choices(traj_list, k=n_trajs)
        # Create virtual resampled dataset with unique synthetic keys
        sample_scored = {f"{tid}_{idx}": scored_trajectories[tid] for idx, tid in enumerate(sample_tids)}

        sample_failed = sum(1 for v in sample_scored.values() if v["y_terminal"] == 1)
        sample_succ = n_trajs - sample_failed
        if sample_failed == 0 or sample_succ == 0:
            continue

        sample_res = {}
        for m in model_keys:
            eval_res = compute_trajectory_lead_times(sample_scored, m, threshold)
            w_steps = eval_res["failed_warned_lead_steps"]
            m_lead = mean(w_steps) if w_steps else 0.0
            cov = len(w_steps) / sample_failed
            fa = eval_res["succ_warned_count"] / sample_succ

            boot_coverage[m].append(cov)
            boot_false_alarm[m].append(fa)
            boot_mean_lead[m].append(m_lead)
            sample_res[m] = m_lead

        b3_lead = sample_res.get("B3_context_combined", 0.0)
        b8_lead = sample_res.get("B8_context_plus_errors", 0.0)
        for m in model_keys:
            boot_delta_lead_vs_b3[m].append(sample_res[m] - b3_lead)
            boot_delta_lead_vs_b8[m].append(sample_res[m] - b8_lead)

    boot_summary = {}
    for m in model_keys:
        cov_s = sorted(boot_coverage[m])
        fa_s = sorted(boot_false_alarm[m])
        lead_s = sorted(boot_mean_lead[m])
        d_b3_s = sorted(boot_delta_lead_vs_b3[m])
        d_b8_s = sorted(boot_delta_lead_vs_b8[m])

        boot_summary[m] = {
            "mean_lead_steps_ci_95": [round(quantile(lead_s, 0.025), 2), round(quantile(lead_s, 0.975), 2)],
            "coverage_pct_ci_95": [round(quantile(cov_s, 0.025) * 100, 2), round(quantile(cov_s, 0.975) * 100, 2)],
            "false_alarm_pct_ci_95": [round(quantile(fa_s, 0.025) * 100, 2), round(quantile(fa_s, 0.975) * 100, 2)],
            "paired_delta_lead_vs_B3": {
                "mean_delta": round(mean(boot_delta_lead_vs_b3[m]), 2),
                "ci_95": [round(quantile(d_b3_s, 0.025), 2), round(quantile(d_b3_s, 0.975), 2)]
            },
            "paired_delta_lead_vs_B8": {
                "mean_delta": round(mean(boot_delta_lead_vs_b8[m]), 2),
                "ci_95": [round(quantile(d_b8_s, 0.025), 2), round(quantile(d_b8_s, 0.975), 2)]
            }
        }

    return boot_summary

# ==============================================================================
# 6. Main Execution Pipeline
# ==============================================================================

def main():
    print("================================================================================")
    print("PHASE 5.10: EVALUATE PREDICTION LEAD TIME")
    print("================================================================================")

    # 1. Load frozen parameters from Phase 5.6 and 5.7
    with open("results/phase5/phase5_7_risk_models_results.json", "r") as f:
        p57_data = json.load(f)
    with open("results/phase5/phase5_6_baseline_results.json", "r") as f:
        p56_data = json.load(f)

    frozen_models = {
        "B3_context_combined": p56_data["calibrated_model_parameters"]["y_terminal"]["B3_context_combined"],
        "B8_context_plus_errors": p56_data["calibrated_model_parameters"]["y_terminal"]["B8_context_plus_errors"],
        "M1_Risk_Logistic_L2": p57_data["fitted_model_parameters"]["M1_Risk_Logistic_L2"],
        "M2_Risk_Logistic_Interactions": p57_data["fitted_model_parameters"]["M2_Risk_Logistic_Interactions"],
        "M3_Risk_Decision_Tree": p57_data["fitted_model_parameters"]["M3_Risk_Decision_Tree"]
    }

    # 2. Reconstruct frozen horizon models from Phase 5.7
    pilot_csv = "results/phase5/prefix_dataset_pilot_50.csv"
    raw_dir_p4 = "results/phase4/khanal/raw"
    raw_dir_p3 = "results/baseline/raw"
    pilot_rows = load_and_enrich_dataset(pilot_csv, raw_dir_p4)

    print("Reconstructing frozen horizon models for h=1, h=3, h=5...")
    horizon_models_dict = {
        "h1": reconstruct_horizon_models_on_pilot(pilot_rows, "y_imminent_fail_h1"),
        "h3": reconstruct_horizon_models_on_pilot(pilot_rows, "y_imminent_fail_h3"),
        "h5": reconstruct_horizon_models_on_pilot(pilot_rows, "y_imminent_fail_h5")
    }

    # 3. Load trajectory datasets
    eval_csv = "results/phase5/prefix_dataset_eval_310.csv"
    p3_csv = "results/phase5/prefix_dataset_baseline_p3_120.csv"

    print("\nLoading and scoring 310 evaluation trajectories...")
    eval_trajs = load_trajectory_data(eval_csv, raw_dir_p4)
    scored_eval = score_trajectories(eval_trajs, frozen_models, horizon_models_dict)

    print("Loading and scoring 120 Phase 3 benchmark trajectories...")
    p3_trajs = load_trajectory_data(p3_csv, raw_dir_p3)
    scored_p3 = score_trajectories(p3_trajs, frozen_models, horizon_models_dict)

    total_eval_failed = sum(1 for v in eval_trajs.values() if v["y_terminal"] == 1)
    total_eval_succ = len(eval_trajs) - total_eval_failed
    print(f"Eval Partition: {len(eval_trajs)} trajectories ({total_eval_failed} failed, {total_eval_succ} successful)")

    total_p3_failed = sum(1 for v in p3_trajs.values() if v["y_terminal"] == 1)
    total_p3_succ = len(p3_trajs) - total_p3_failed
    print(f"Phase 3 Benchmark: {len(p3_trajs)} trajectories ({total_p3_failed} failed, {total_p3_succ} successful)")

    primary_models = ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]

    # 4. Primary Benchmark: Terminal Failure Lead Times at Canonical Threshold tau = 0.50
    print("\n--- Evaluating Primary Lead Time at Canonical Threshold tau = 0.50 ---")
    eval_tau_050 = {}
    for m in primary_models:
        res = compute_trajectory_lead_times(scored_eval, m, threshold=0.50)
        eval_tau_050[m] = summarize_lead_time_performance(res, total_eval_failed, total_eval_succ)

    # Clustered bootstrap for tau = 0.50
    print("Running 1,000 trajectory-clustered bootstrap iterations (tau = 0.50)...")
    boot_tau_050 = run_lead_time_bootstrap(scored_eval, primary_models, threshold=0.50)
    for m in primary_models:
        eval_tau_050[m]["bootstrap_ci_95"] = boot_tau_050[m]

    # 5. Secondary Benchmark: Lead Times at Phase 4 Calibrated Threshold tau = 0.56
    print("\n--- Evaluating Primary Lead Time at Phase 4 Threshold tau = 0.56 ---")
    eval_tau_056 = {}
    for m in primary_models:
        res = compute_trajectory_lead_times(scored_eval, m, threshold=0.56)
        eval_tau_056[m] = summarize_lead_time_performance(res, total_eval_failed, total_eval_succ)

    # 6. Parametric Trade-off Frontier (tau from 0.20 to 0.80)
    print("\n--- Scanning Operating Trade-off Frontier (tau in [0.20, 0.80]) ---")
    frontier_results = {}
    tau_grid = [0.20, 0.30, 0.40, 0.50, 0.56, 0.60, 0.70, 0.80]
    for m in primary_models:
        frontier_results[m] = []
        for tau in tau_grid:
            res = compute_trajectory_lead_times(scored_eval, m, threshold=tau)
            sm = summarize_lead_time_performance(res, total_eval_failed, total_eval_succ)
            frontier_results[m].append({
                "threshold": tau,
                "coverage_pct": sm["warning_coverage_failed_pct"],
                "actionable_coverage_pct": sm["actionable_coverage_pct"],
                "false_alarm_pct": sm["false_warning_rate_pct"],
                "mean_lead_steps": sm["lead_time_steps"]["mean"],
                "median_lead_steps": sm["lead_time_steps"]["median"],
                "mean_lead_secs": sm["lead_time_seconds"]["mean"],
                "missed_failed_count": sm["missed_failed_count"]
            })

    # 7. Reactive Baseline Thresholds: f_err >= 3, f_err >= 1 (Phase 4.4/4.7 Rules)
    print("\n--- Evaluating Reactive Error Baselines (f_err >= 3, f_err >= 1) ---")
    reactive_results = {}
    for err_thresh in [1, 3]:
        res = compute_trajectory_lead_times(scored_eval, "B4_cum_errors", threshold=err_thresh, is_error_rule=True)
        reactive_results[f"cum_errors_gte_{err_thresh}"] = summarize_lead_time_performance(res, total_eval_failed, total_eval_succ)

    # 8. Horizon-Specific Imminent Warning Models (h=1, 3, 5 at tau = 0.50)
    print("\n--- Evaluating Horizon-Specific Proximity Warnings (h=1, 3, 5) ---")
    horizon_lead_results = {}
    for h_key in ["h1", "h3", "h5"]:
        res_m2 = compute_trajectory_lead_times(scored_eval, f"{h_key}_M2", threshold=0.50)
        res_b8 = compute_trajectory_lead_times(scored_eval, f"{h_key}_B8", threshold=0.50)
        horizon_lead_results[f"{h_key}_M2"] = summarize_lead_time_performance(res_m2, total_eval_failed, total_eval_succ)
        horizon_lead_results[f"{h_key}_B8"] = summarize_lead_time_performance(res_b8, total_eval_failed, total_eval_succ)

    # 9. Stratification: Task Difficulty Levels 1 to 4
    print("\n--- Stratifying Lead Time by Task Difficulty ---")
    difficulty_strat = {}
    for lvl in [1, 2, 3, 4]:
        sub_trajs = {tid: t for tid, t in scored_eval.items() if t["task_difficulty"] == lvl}
        n_fail = sum(1 for t in sub_trajs.values() if t["y_terminal"] == 1)
        n_succ = len(sub_trajs) - n_fail
        lvl_res = {}
        for m in primary_models:
            res = compute_trajectory_lead_times(sub_trajs, m, threshold=0.50)
            lvl_res[m] = summarize_lead_time_performance(res, n_fail, n_succ)
        difficulty_strat[f"level_{lvl}"] = {
            "total_trajectories": len(sub_trajs),
            "failed_trajectories": n_fail,
            "successful_trajectories": n_succ,
            "models": lvl_res
        }

    # 10. Stratification: Trajectory Termination Reason
    print("\n--- Stratifying Lead Time by Termination Reason ---")
    term_strat = {}
    for reason in ["budget_exhausted", "finished", "agent_error"]:
        sub_trajs = {tid: t for tid, t in scored_eval.items() if t["termination_reason"] == reason and t["y_terminal"] == 1}
        if not sub_trajs: continue
        reason_res = {}
        for m in primary_models:
            res = compute_trajectory_lead_times(sub_trajs, m, threshold=0.50)
            reason_res[m] = summarize_lead_time_performance(res, len(sub_trajs), 0)
        term_strat[reason] = {
            "failed_trajectories": len(sub_trajs),
            "models": reason_res
        }

    # 11. Fixed Milestone Analysis (Steps 2, 4, 6, 8, 10)
    print("\n--- Evaluating Fixed Milestone Prefix Early Warning ---")
    milestone_results = {}
    for s_mile in [2, 4, 6, 8, 10]:
        active_trajs = {tid: t for tid, t in scored_eval.items() if t["total_steps"] >= s_mile}
        act_fail = sum(1 for t in active_trajs.values() if t["y_terminal"] == 1)
        act_succ = len(active_trajs) - act_fail

        mile_models = {}
        for m in primary_models:
            # Check how many have warned AT OR BEFORE s_mile
            w_fail = 0
            w_succ = 0
            scores_fail = []
            scores_succ = []

            for tid, t in active_trajs.items():
                s_record = next(step for step in t["steps"] if step["step"] == s_mile)
                s_score = s_record["scores"][m]
                if t["y_terminal"] == 1:
                    scores_fail.append(s_score)
                else:
                    scores_succ.append(s_score)

                # Has warned at or before s_mile?
                warned_already = any(st["scores"][m] >= 0.50 for st in t["steps"] if st["step"] <= s_mile)
                if t["y_terminal"] == 1:
                    if warned_already: w_fail += 1
                else:
                    if warned_already: w_succ += 1

            mile_models[m] = {
                "active_failures_warned_pct": round(w_fail / act_fail * 100, 2) if act_fail else 0.0,
                "active_successes_false_warned_pct": round(w_succ / act_succ * 100, 2) if act_succ else 0.0,
                "mean_score_active_failures": round(mean(scores_fail), 4),
                "mean_score_active_successes": round(mean(scores_succ), 4),
                "score_separation_gap": round(mean(scores_fail) - mean(scores_succ), 4)
            }

        milestone_results[f"step_{s_mile}"] = {
            "active_trajectories": len(active_trajs),
            "active_failures": act_fail,
            "active_successes": act_succ,
            "failure_rate": round(act_fail / len(active_trajs), 4),
            "models": mile_models
        }

    # 12. Generalization Benchmark: Phase 3 Independent Benchmark (N=120)
    print("\n--- Evaluating Phase 3 Generalization Benchmark (N=120) ---")
    p3_tau_050 = {}
    for m in primary_models:
        res = compute_trajectory_lead_times(scored_p3, m, threshold=0.50)
        p3_tau_050[m] = summarize_lead_time_performance(res, total_p3_failed, total_p3_succ)

    # Clustered bootstrap on Phase 3
    boot_p3 = run_lead_time_bootstrap(scored_p3, primary_models, threshold=0.50)
    for m in primary_models:
        p3_tau_050[m]["bootstrap_ci_95"] = boot_p3[m]

    # 13. Assemble Output JSON
    output_json = {
        "metadata": {
            "phase": "5.10",
            "title": "Prediction Lead Time Evaluation Benchmark",
            "date": "October 13, 2026",
            "primary_benchmark": "Held-out Evaluation Partition (N=310 trajectories, 167 failures, 143 successes)",
            "generalization_benchmark": "Phase 3 Independent Baseline (N=120 trajectories, 69 failures, 51 successes)",
            "canonical_threshold": 0.50,
            "phase4_calibrated_threshold": 0.56,
            "bootstrap_replicates": BOOTSTRAP_ITERATIONS,
            "bootstrap_seed": BOOTSTRAP_SEED
        },
        "primary_benchmark_lead_time_tau_050": eval_tau_050,
        "secondary_benchmark_lead_time_tau_056": eval_tau_056,
        "parametric_trade_off_frontier": frontier_results,
        "reactive_error_baselines": reactive_results,
        "horizon_proximity_warnings_tau_050": horizon_lead_results,
        "stratification_task_difficulty": difficulty_strat,
        "stratification_termination_reason": term_strat,
        "fixed_milestone_analysis": milestone_results,
        "generalization_benchmark_phase3_tau_050": p3_tau_050
    }

    out_file = "results/phase5/phase5_10_lead_time_results.json"
    with open(out_file, "w") as f:
        json.dump(output_json, f, indent=2)
    print(f"\nSaved machine-readable lead time results to {out_file}")

    # Print Summary Table
    print("\n" + "=" * 105)
    print(f"{'Model':<30} | {'Coverage':<10} | {'Actionable':<10} | {'False Alarm':<12} | {'Mean Lead (Step)':<16} | {'Median Lead':<12}")
    print("-" * 105)
    for m in primary_models:
        s = eval_tau_050[m]
        cov = f"{s['warning_coverage_failed_pct']:.1f}%"
        act = f"{s['actionable_coverage_pct']:.1f}%"
        fa = f"{s['false_warning_rate_pct']:.1f}%"
        m_step = f"{s['lead_time_steps']['mean']:.2f} st"
        med_step = f"{s['lead_time_steps']['median']:.1f} st"
        print(f"{m:<30} | {cov:<10} | {act:<10} | {fa:<12} | {m_step:<16} | {med_step:<12}")
    print("=" * 105)

if __name__ == "__main__":
    main()
