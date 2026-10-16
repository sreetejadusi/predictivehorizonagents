#!/usr/bin/env python3
"""
Phase 5.11: Evaluate Prediction Across Horizons
Determines how reliably the frozen trajectory-risk models predict failure at different future horizons:
- Y_terminal
- Y_Δ1 (1-step horizon)
- Y_Δ2 (2-step horizon)
- Y_Δ3 (3-step horizon)
- Y_Δ5 (5-step horizon)

Analyzes:
1. Frozen models: B3 (context), B8 (context + cum_errors), M1 (regularized logistic),
   M2 (interaction logistic), M3 (decision tree).
2. Primary evaluation set: 310 held-out trajectories (3,556 prefixes).
3. Generalization benchmark: 120 Phase 3 trajectories (1,358 prefixes).
4. Window stratifications:
   - Early-to-mid prefixes (t <= 10): primary actionable early-warning analysis.
   - Late prefixes (t > 10): administrative cap proximity and label degeneration.
   - Full prefixes: aggregate episode overview.
5. Metrics per horizon, window, and model:
   - AUROC, PR-AUC, Brier score, Log loss, ECE (10 uniform bins), MCE, calibration intercept (a) and slope (b).
   - Trajectory-clustered 95% confidence intervals (B=1,000, seed=4242).
   - Paired model comparisons (vs B3 and vs B8) on identical resampled trajectories.
   - Label degeneration metrics: % matching Y_terminal, % cap binding (15 - t <= h).
6. Horizon-length progression: comparing h in {1, 2, 3, 5} and terminal failure.
"""

import os
import sys
import json
import csv
import math
import random
from collections import defaultdict

sys.path.insert(0, os.path.abspath("."))
from scripts.run_phase5_9_calibration import (
    load_and_enrich_dataset, reconstruct_horizon_models_on_pilot, score_all_models,
    compute_calibration_bins, fit_logistic_calibration_curve, brier_score, log_loss
)
from scripts.run_phase5_8_evaluate_future_failure import (
    mann_whitney_auroc, average_precision_prauc
)

BOOTSTRAP_SEED = 4242
BOOTSTRAP_ITERATIONS = 1000
TARGETS = [
    ("y_terminal", "Terminal Failure", "terminal"),
    ("y_imminent_fail_h1", "Horizon h=1 (1-Step Imminent Failure)", "h1"),
    ("y_imminent_fail_h2", "Horizon h=2 (2-Step Imminent Failure)", "h2"),
    ("y_imminent_fail_h3", "Horizon h=3 (3-Step Imminent Failure)", "h3"),
    ("y_imminent_fail_h5", "Horizon h=5 (5-Step Imminent Failure)", "h5")
]
PRIMARY_MODELS = [
    "B3_context_combined",
    "B8_context_plus_errors",
    "M1_Risk_Logistic_L2",
    "M2_Risk_Logistic_Interactions",
    "M3_Risk_Decision_Tree"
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

# ==============================================================================
# 2. Window Evaluation with Trajectory-Clustered Bootstrap
# ==============================================================================

def evaluate_window_models(rows, models_dict, target_col, n_boot=BOOTSTRAP_ITERATIONS):
    """
    Evaluates all models on a given subset of rows for a specific target.
    Computes point metrics, calibration curve, and trajectory-clustered bootstrap 95% CIs.
    """
    random.seed(BOOTSTRAP_SEED)

    y_true = [r[target_col] for r in rows]
    n_instances = len(rows)
    pos_count = sum(y_true)
    prevalence = pos_count / n_instances if n_instances else 0.0

    # Group by trajectory
    traj_dict = defaultdict(list)
    for idx, r in enumerate(rows):
        traj_dict[r["trajectory_id"]].append(idx)
    unique_trajs = sorted(list(traj_dict.keys()))
    n_trajs = len(unique_trajs)

    # Compute label degeneration metrics
    # If horizon target, check match with y_terminal and cap binding (15 - step <= h)
    h_val = None
    for h in [1, 2, 3, 5]:
        if f"h{h}" in target_col:
            h_val = h
            break

    match_y_term_count = sum(1 for r in rows if r[target_col] == r["y_terminal"])
    match_y_term_pct = round(match_y_term_count / n_instances * 100, 2) if n_instances else 0.0
    rem_le_h_count = sum(1 for r in rows if int(r["remaining_steps"]) <= (h_val or 0)) if h_val else None
    cap_binding_count = sum(1 for r in rows if (15 - int(r["step"])) <= (h_val or 0)) if h_val else None

    degeneration = {
        "matches_terminal_count": match_y_term_count,
        "matches_terminal_pct": match_y_term_pct,
        "remaining_steps_le_h_count": rem_le_h_count,
        "cap_binding_count": cap_binding_count,
        "cap_binding_pct": round(cap_binding_count / n_instances * 100, 2) if cap_binding_count is not None and n_instances else 0.0
    }

    # Model predictions
    preds = score_all_models(rows, models_dict)

    # Point metrics
    point_stats = {}
    for mid in PRIMARY_MODELS:
        s = preds[mid]
        auc = mann_whitney_auroc(y_true, s)
        pra = average_precision_prauc(y_true, s)
        brier = brier_score(y_true, s)
        ll = log_loss(y_true, s)
        ece, mce, _ = compute_calibration_bins(y_true, s)
        a, b = fit_logistic_calibration_curve(y_true, s)
        point_stats[mid] = {
            "auroc": round(auc, 4),
            "pr_auc": round(pra, 4),
            "brier_score": round(brier, 4),
            "log_loss": round(ll, 4),
            "ece": round(ece, 4),
            "mce": round(mce, 4),
            "calibration_intercept_a": a,
            "calibration_slope_b": b
        }

    # Clustered Bootstrap
    boot_aucs = {m: [] for m in PRIMARY_MODELS}
    boot_praucs = {m: [] for m in PRIMARY_MODELS}
    boot_briers = {m: [] for m in PRIMARY_MODELS}
    boot_deltas_vs_b3_auc = {m: [] for m in PRIMARY_MODELS}
    boot_deltas_vs_b8_auc = {m: [] for m in PRIMARY_MODELS}
    boot_deltas_vs_b3_pra = {m: [] for m in PRIMARY_MODELS}
    boot_deltas_vs_b8_pra = {m: [] for m in PRIMARY_MODELS}

    for _ in range(n_boot):
        sample_tids = random.choices(unique_trajs, k=n_trajs)
        s_indices = []
        for tid in sample_tids:
            s_indices.extend(traj_dict[tid])

        b_y = [y_true[idx] for idx in s_indices]
        b_n_pos = sum(b_y)
        if b_n_pos == 0 or b_n_pos == len(b_y):
            continue

        b_b3_s = [preds["B3_context_combined"][idx] for idx in s_indices]
        b_b8_s = [preds["B8_context_plus_errors"][idx] for idx in s_indices]
        b_b3_auc = mann_whitney_auroc(b_y, b_b3_s)
        b_b8_auc = mann_whitney_auroc(b_y, b_b8_s)
        b_b3_pra = average_precision_prauc(b_y, b_b3_s)
        b_b8_pra = average_precision_prauc(b_y, b_b8_s)

        for mid in PRIMARY_MODELS:
            b_s = [preds[mid][idx] for idx in s_indices]
            m_auc = mann_whitney_auroc(b_y, b_s)
            m_pra = average_precision_prauc(b_y, b_s)
            m_brier = brier_score(b_y, b_s)

            boot_aucs[mid].append(m_auc)
            boot_praucs[mid].append(m_pra)
            boot_briers[mid].append(m_brier)
            boot_deltas_vs_b3_auc[mid].append(m_auc - b_b3_auc)
            boot_deltas_vs_b8_auc[mid].append(m_auc - b_b8_auc)
            boot_deltas_vs_b3_pra[mid].append(m_pra - b_b3_pra)
            boot_deltas_vs_b8_pra[mid].append(m_pra - b_b8_pra)

    model_results = {}
    for mid in PRIMARY_MODELS:
        pt = point_stats[mid]
        auc_s = sorted(boot_aucs[mid])
        pra_s = sorted(boot_praucs[mid])
        br_s = sorted(boot_briers[mid])

        d_b3_auc_s = sorted(boot_deltas_vs_b3_auc[mid])
        d_b8_auc_s = sorted(boot_deltas_vs_b8_auc[mid])
        d_b3_pra_s = sorted(boot_deltas_vs_b3_pra[mid])
        d_b8_pra_s = sorted(boot_deltas_vs_b8_pra[mid])

        model_results[mid] = {
            "auroc": pt["auroc"],
            "auroc_ci_95": [round(quantile(auc_s, 0.025), 4), round(quantile(auc_s, 0.975), 4)],
            "pr_auc": pt["pr_auc"],
            "pr_auc_ci_95": [round(quantile(pra_s, 0.025), 4), round(quantile(pra_s, 0.975), 4)],
            "brier_score": pt["brier_score"],
            "brier_ci_95": [round(quantile(br_s, 0.025), 4), round(quantile(br_s, 0.975), 4)],
            "log_loss": pt["log_loss"],
            "ece": pt["ece"],
            "mce": pt["mce"],
            "calibration_intercept_a": pt["calibration_intercept_a"],
            "calibration_slope_b": pt["calibration_slope_b"],
            "paired_delta_vs_B3": {
                "delta_auroc": round(pt["auroc"] - point_stats["B3_context_combined"]["auroc"], 4),
                "auroc_ci_95": [round(quantile(d_b3_auc_s, 0.025), 4), round(quantile(d_b3_auc_s, 0.975), 4)],
                "delta_prauc": round(pt["pr_auc"] - point_stats["B3_context_combined"]["pr_auc"], 4),
                "prauc_ci_95": [round(quantile(d_b3_pra_s, 0.025), 4), round(quantile(d_b3_pra_s, 0.975), 4)],
                "statistically_significant": bool(quantile(d_b3_auc_s, 0.025) > 0.0 or quantile(d_b3_auc_s, 0.975) < 0.0)
            },
            "paired_delta_vs_B8": {
                "delta_auroc": round(pt["auroc"] - point_stats["B8_context_plus_errors"]["auroc"], 4),
                "auroc_ci_95": [round(quantile(d_b8_auc_s, 0.025), 4), round(quantile(d_b8_auc_s, 0.975), 4)],
                "delta_prauc": round(pt["pr_auc"] - point_stats["B8_context_plus_errors"]["pr_auc"], 4),
                "prauc_ci_95": [round(quantile(d_b8_pra_s, 0.025), 4), round(quantile(d_b8_pra_s, 0.975), 4)],
                "statistically_significant": bool(quantile(d_b8_auc_s, 0.025) > 0.0 or quantile(d_b8_auc_s, 0.975) < 0.0)
            }
        }

    return {
        "n_instances": n_instances,
        "n_trajectories": n_trajs,
        "positive_count": pos_count,
        "prevalence": round(prevalence, 4),
        "degeneration": degeneration,
        "models": model_results
    }

# ==============================================================================
# 3. Main Pipeline Execution
# ==============================================================================

def main():
    print("================================================================================")
    print("PHASE 5.11: EVALUATE PREDICTION ACROSS HORIZONS")
    print("================================================================================")

    # 1. Load datasets
    pilot_csv = "results/phase5/prefix_dataset_pilot_50.csv"
    eval_csv = "results/phase5/prefix_dataset_eval_310.csv"
    p3_csv = "results/phase5/prefix_dataset_baseline_p3_120.csv"
    raw_dir_p4 = "results/phase4/khanal/raw"
    raw_dir_p3 = "results/baseline/raw"

    print("Loading prefix datasets...")
    pilot_rows = load_and_enrich_dataset(pilot_csv, raw_dir_p4)
    eval_rows = load_and_enrich_dataset(eval_csv, raw_dir_p4)
    p3_rows = load_and_enrich_dataset(p3_csv, raw_dir_p3)

    print(f"Loaded {len(eval_rows)} evaluation prefixes (310 trajectories).")
    print(f"Loaded {len(p3_rows)} Phase 3 prefixes (120 trajectories).")
    print(f"Loaded {len(pilot_rows)} pilot prefixes (50 trajectories).")

    # 2. Reconstruct / load frozen model parameters
    with open("results/phase5/phase5_7_risk_models_results.json", "r") as f:
        p57_data = json.load(f)
    with open("results/phase5/phase5_6_baseline_results.json", "r") as f:
        p56_data = json.load(f)

    frozen_terminal = {
        "B3_context_combined": p56_data["calibrated_model_parameters"]["y_terminal"]["B3_context_combined"],
        "B8_context_plus_errors": p56_data["calibrated_model_parameters"]["y_terminal"]["B8_context_plus_errors"],
        "M1_Risk_Logistic_L2": p57_data["fitted_model_parameters"]["M1_Risk_Logistic_L2"],
        "M2_Risk_Logistic_Interactions": p57_data["fitted_model_parameters"]["M2_Risk_Logistic_Interactions"],
        "M3_Risk_Decision_Tree": p57_data["fitted_model_parameters"]["M3_Risk_Decision_Tree"]
    }

    print("\nReconstructing frozen horizon models on pilot split...")
    target_models_map = {
        "y_terminal": frozen_terminal,
        "y_imminent_fail_h1": reconstruct_horizon_models_on_pilot(pilot_rows, "y_imminent_fail_h1"),
        "y_imminent_fail_h2": reconstruct_horizon_models_on_pilot(pilot_rows, "y_imminent_fail_h2"),
        "y_imminent_fail_h3": reconstruct_horizon_models_on_pilot(pilot_rows, "y_imminent_fail_h3"),
        "y_imminent_fail_h5": reconstruct_horizon_models_on_pilot(pilot_rows, "y_imminent_fail_h5")
    }

    # 3. Primary Evaluation Partition Benchmarks (N=310)
    print("\n================================================================================")
    print("EVALUATING PRIMARY PARTITION (N=310 EVALUATION TRAJECTORIES)")
    print("================================================================================")

    eval_results = {}
    for t_col, t_name, t_code in TARGETS:
        print(f"\n--- Evaluating Target: {t_name} ({t_col}) ---")
        t_models = target_models_map[t_col]

        # Early-to-mid window (t <= 10): Primary Actionable Early Warning
        rows_early = [r for r in eval_rows if r["step"] <= 10]
        res_early = evaluate_window_models(rows_early, t_models, t_col)

        # Late window (t > 10): Administrative Cap Proximity
        rows_late = [r for r in eval_rows if r["step"] > 10]
        res_late = evaluate_window_models(rows_late, t_models, t_col)

        # Full window (all t)
        res_full = evaluate_window_models(eval_rows, t_models, t_col)

        eval_results[t_col] = {
            "target_name": t_name,
            "target_code": t_code,
            "early_to_mid_t_le_10": res_early,
            "late_t_gt_10": res_late,
            "full_all_t": res_full
        }

    # 4. Generalization Benchmark on Phase 3 (N=120)
    print("\n================================================================================")
    print("EVALUATING GENERALIZATION BENCHMARK (N=120 PHASE 3 TRAJECTORIES)")
    print("================================================================================")

    p3_results = {}
    for t_col, t_name, t_code in TARGETS:
        print(f"\n--- Evaluating Phase 3 Target: {t_name} ({t_col}) ---")
        t_models = target_models_map[t_col]

        rows_early = [r for r in p3_rows if r["step"] <= 10]
        res_early = evaluate_window_models(rows_early, t_models, t_col)

        rows_late = [r for r in p3_rows if r["step"] > 10]
        res_late = evaluate_window_models(rows_late, t_models, t_col)

        res_full = evaluate_window_models(p3_rows, t_models, t_col)

        p3_results[t_col] = {
            "target_name": t_name,
            "target_code": t_code,
            "early_to_mid_t_le_10": res_early,
            "late_t_gt_10": res_late,
            "full_all_t": res_full
        }

    # 5. Horizon-Length Synthesis Progression Analysis
    print("\n================================================================================")
    print("COMPUTING HORIZON-LENGTH PROGRESSION SYNTHESIS")
    print("================================================================================")

    progression_early = {}
    progression_late = {}
    progression_full = {}

    for t_col, t_name, t_code in TARGETS:
        e_m2 = eval_results[t_col]["early_to_mid_t_le_10"]["models"]["M2_Risk_Logistic_Interactions"]
        e_b8 = eval_results[t_col]["early_to_mid_t_le_10"]["models"]["B8_context_plus_errors"]
        e_b3 = eval_results[t_col]["early_to_mid_t_le_10"]["models"]["B3_context_combined"]

        progression_early[t_code] = {
            "target_col": t_col,
            "prevalence": eval_results[t_col]["early_to_mid_t_le_10"]["prevalence"],
            "degeneration_matches_terminal_pct": eval_results[t_col]["early_to_mid_t_le_10"]["degeneration"]["matches_terminal_pct"],
            "M2_auroc": e_m2["auroc"],
            "M2_prauc": e_m2["pr_auc"],
            "B8_auroc": e_b8["auroc"],
            "B8_prauc": e_b8["pr_auc"],
            "B3_auroc": e_b3["auroc"],
            "M2_minus_B8_delta_auroc": e_m2["paired_delta_vs_B8"]["delta_auroc"]
        }

        l_m2 = eval_results[t_col]["late_t_gt_10"]["models"]["M2_Risk_Logistic_Interactions"]
        l_b8 = eval_results[t_col]["late_t_gt_10"]["models"]["B8_context_plus_errors"]
        l_b3 = eval_results[t_col]["late_t_gt_10"]["models"]["B3_context_combined"]

        progression_late[t_code] = {
            "target_col": t_col,
            "prevalence": eval_results[t_col]["late_t_gt_10"]["prevalence"],
            "degeneration_matches_terminal_pct": eval_results[t_col]["late_t_gt_10"]["degeneration"]["matches_terminal_pct"],
            "M2_auroc": l_m2["auroc"],
            "M2_prauc": l_m2["pr_auc"],
            "B8_auroc": l_b8["auroc"],
            "B8_prauc": l_b8["pr_auc"],
            "B3_auroc": l_b3["auroc"],
            "M2_minus_B8_delta_auroc": l_m2["paired_delta_vs_B8"]["delta_auroc"]
        }

    horizon_progression_analysis = {
        "early_to_mid_t_le_10": progression_early,
        "late_t_gt_10": progression_late
    }

    # 6. Structure Final Output JSON
    output_json = {
        "metadata": {
            "phase": "5.11",
            "title": "Prediction Across Horizons Evaluation Benchmark",
            "date": "October 16, 2026",
            "primary_benchmark": "Held-out Evaluation Partition (N=310 trajectories, M=3,556 prefixes, 119 tasks)",
            "generalization_benchmark": "Phase 3 Independent Baseline (N=120 trajectories, M=1,358 prefixes, 40 tasks)",
            "early_window": "t <= 10 prefixes (primary actionable early warning)",
            "late_window": "t > 10 prefixes (administrative execution cap proximity)",
            "bootstrap_replicates": BOOTSTRAP_ITERATIONS,
            "bootstrap_seed": BOOTSTRAP_SEED
        },
        "primary_evaluation_partition_310": eval_results,
        "generalization_benchmark_phase3_120": p3_results,
        "horizon_progression_analysis": horizon_progression_analysis
    }

    out_file = "results/phase5/phase5_11_horizon_evaluation_results.json"
    with open(out_file, "w") as f:
        json.dump(output_json, f, indent=2)
    print(f"\nSaved machine-readable results to {out_file}")

    # 7. Print Consolidated Summary Table
    print("\n" + "=" * 115)
    print("PHASE 5.11 CROSS-HORIZON DISCRIMINATION SUMMARY (EARLY-TO-MID PREFIXES t <= 10, N=310)")
    print("=" * 115)
    print(f"{'Target Horizon':<28} | {'Prev':<7} | {'B3 AUROC':<10} | {'B8 AUROC':<10} | {'M1 AUROC':<10} | {'M2 AUROC':<10} | {'M2-B8 Delta':<12} | {'M2 PR-AUC':<10}")
    print("-" * 115)
    for t_col, t_name, t_code in TARGETS:
        res = eval_results[t_col]["early_to_mid_t_le_10"]
        m = res["models"]
        prev_str = f"{res['prevalence']:.1%}"
        b3_a = f"{m['B3_context_combined']['auroc']:.4f}"
        b8_a = f"{m['B8_context_plus_errors']['auroc']:.4f}"
        m1_a = f"{m['M1_Risk_Logistic_L2']['auroc']:.4f}"
        m2_a = f"{m['M2_Risk_Logistic_Interactions']['auroc']:.4f}"
        delta = f"{m['M2_Risk_Logistic_Interactions']['paired_delta_vs_B8']['delta_auroc']:+.4f}"
        m2_p = f"{m['M2_Risk_Logistic_Interactions']['pr_auc']:.4f}"
        print(f"{t_name:<28} | {prev_str:<7} | {b3_a:<10} | {b8_a:<10} | {m1_a:<10} | {m2_a:<10} | {delta:<12} | {m2_p:<10}")
    print("=" * 115)

if __name__ == "__main__":
    main()
