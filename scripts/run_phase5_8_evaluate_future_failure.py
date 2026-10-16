#!/usr/bin/env python3
"""
Phase 5.8: Evaluate Future-Failure Prediction
Evaluates the frozen trajectory-risk models and simple baselines from Phase 5.6 and 5.7.
Does NOT retrain, tune, or alter any model weights or thresholds.

Focuses on:
1. Primary target: Y_terminal.
2. Secondary horizon targets: Y_Δ1, Y_Δ2, Y_Δ3, Y_Δ5, with primary emphasis on t <= 10 (actionable early warning).
3. Primary evaluation partition: 310 unseen evaluation trajectories (3,556 prefixes).
4. Generalization benchmark: 120 independent Phase 3 trajectories (1,358 prefixes).
5. Comparing frozen methods: B3 (context), B8 (champion simple baseline), M1 (core logistic), M2 (interaction logistic), M3 (decision tree).
6. Clustered 95% CIs and paired trajectory-clustered tests (vs B3 and vs B8).
7. Trajectory-weighted analysis (w = 1/T_i) and fixed-step cross-sectional milestones.
8. Stratification by task difficulty and execution step.
"""

import os
import sys
import json
import csv
import math
import random
from collections import defaultdict

BOOTSTRAP_SEED = 4242
BOOTSTRAP_ITERATIONS = 1000

# ==============================================================================
# 1. Pure Python Math & Statistical Utilities
# ==============================================================================

def sigmoid(z):
    if z >= 30.0: return 1.0
    elif z <= -30.0: return 0.0
    return 1.0 / (1.0 + math.exp(-z))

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

def rank_vector(values):
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * len(values)
    i = 0
    n = len(values)
    while i < n:
        j = i
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks

def mann_whitney_auroc(y_true, scores):
    n1 = sum(y_true)
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = rank_vector(scores)
    sum_rank_pos = sum(ranks[idx] for idx, y in enumerate(y_true) if y == 1)
    u = sum_rank_pos - (n1 * (n1 + 1)) / 2.0
    return u / (n1 * n0)

def average_precision_prauc(y_true, scores):
    n1 = sum(y_true)
    if n1 == 0:
        return 0.0
    combined = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    i = 0
    total = len(combined)
    while i < total:
        j = i
        while j < total and combined[j][0] == combined[i][0]:
            if combined[j][1] == 1: tp += 1
            else: fp += 1
            j += 1
        cur_recall = tp / n1
        cur_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        if cur_recall > prev_recall:
            ap += cur_precision * (cur_recall - prev_recall)
            prev_recall = cur_recall
        i = j
    return ap

def brier_score(y_true, scores):
    return sum((p - y) ** 2 for p, y in zip(scores, y_true)) / len(y_true)

def compute_ece(y_true, y_prob, n_bins=10):
    bin_size = 1.0 / n_bins
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        low = b * bin_size
        high = (b + 1) * bin_size
        indices = [i for i, p in enumerate(y_prob) if (low <= p < high or (b == n_bins - 1 and p == 1.0))]
        if not indices: continue
        bin_acc = sum(y_true[i] for i in indices) / len(indices)
        bin_conf = sum(y_prob[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(bin_acc - bin_conf)
    return ece

def weighted_auroc(y_true, scores, weights):
    combined = sorted(zip(scores, y_true, weights), key=lambda x: x[0])
    w_pos_total = sum(w for _, y, w in combined if y == 1)
    w_neg_total = sum(w for _, y, w in combined if y == 0)
    if w_pos_total == 0 or w_neg_total == 0:
        return 0.5
    cum_neg_weight = 0.0
    u = 0.0
    i = 0
    n = len(combined)
    while i < n:
        j = i
        pos_w_tie = 0.0
        neg_w_tie = 0.0
        while j < n and combined[j][0] == combined[i][0]:
            if combined[j][1] == 1: pos_w_tie += combined[j][2]
            else: neg_w_tie += combined[j][2]
            j += 1
        u += pos_w_tie * cum_neg_weight + 0.5 * pos_w_tie * neg_w_tie
        cum_neg_weight += neg_w_tie
        i = j
    return u / (w_pos_total * w_neg_total)

def weighted_brier_score(y_true, scores, weights):
    total_w = sum(weights)
    return sum(w * (p - y)**2 for p, y, w in zip(scores, y_true, weights)) / total_w

# ==============================================================================
# 2. Frozen Model Scoring Engine
# ==============================================================================

def predict_frozen_logistic(X_raw, means, stds, weights):
    d = len(means)
    probas = []
    for row in X_raw:
        xi = [1.0] + [(row[j] - means[j]) / stds[j] for j in range(d)]
        z = sum(weights[j] * xi[j] for j in range(d + 1))
        probas.append(sigmoid(z))
    return probas

def predict_frozen_tree_row(tree_dict, x, feat_names):
    if tree_dict["is_leaf"]:
        return tree_dict["prob"]
    feat_name = tree_dict["feature"]
    feat_idx = feat_names.index(feat_name)
    if x[feat_idx] <= tree_dict["threshold"]:
        return predict_frozen_tree_row(tree_dict["left"], x, feat_names)
    else:
        return predict_frozen_tree_row(tree_dict["right"], x, feat_names)

def predict_frozen_tree(X_raw, tree_dict, feat_names):
    return [predict_frozen_tree_row(tree_dict, row, feat_names) for row in X_raw]

# ==============================================================================
# 3. Data Loading & Feature Construction Pipeline
# ==============================================================================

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

def load_and_enrich_dataset(csv_path, raw_dir):
    with open(csv_path, "r") as f:
        rows = list(csv.DictReader(f))

    traj_dict = defaultdict(list)
    for r in rows:
        traj_dict[r["trajectory_id"]].append(r)

    enriched = []
    for tid, t_rows in traj_dict.items():
        raw_path = os.path.join(raw_dir, f"{tid}.json")
        raw_steps = []
        if os.path.exists(raw_path):
            with open(raw_path, "r") as f:
                raw_steps = json.load(f).get("steps", [])

        t_rows_sorted = sorted(t_rows, key=lambda x: int(x["step"]))
        consec_err = 0
        unique_tools = set()
        T_total = int(t_rows_sorted[0]["trajectory_total_steps"])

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

            record = {
                "trajectory_id": tid,
                "task_id": r["task_id"],
                "step": step_idx,
                "task_difficulty": float(r["task_difficulty"]),
                "trajectory_total_steps": T_total,
                "remaining_steps": int(r["remaining_steps"]),
                "weight_inv_T": 1.0 / T_total,
                # Features
                "cum_errors": float(r["cum_errors"]),
                "consec_errors": float(consec_err),
                "rep_streak": float(r["rep_streak"]),
                "tool_entropy_nats": float(r["tool_entropy_nats"]),
                "unique_tools_count": float(len(unique_tools) if unique_tools else 2),
                "budget_fraction": float(r["budget_fraction"]),
                "input_tokens": float(in_tok),
                # Targets
                "y_terminal": int(r["y_terminal"]),
                "y_imminent_fail_h1": int(r["y_imminent_fail_h1"]),
                "y_imminent_fail_h2": int(r["y_imminent_fail_h2"]),
                "y_imminent_fail_h3": int(r["y_imminent_fail_h3"]),
                "y_imminent_fail_h5": int(r["y_imminent_fail_h5"]),
                "termination_reason": r["termination_reason"]
            }
            enriched.append(record)
    return enriched

def extract_features(rows, feature_names, add_interactions=False):
    X = []
    for r in rows:
        base = [r[f] for f in feature_names]
        if add_interactions:
            base.append(r["cum_errors"] * r["task_difficulty"])
            base.append(r["cum_errors"] * r["budget_fraction"])
            base.append(r["consec_errors"] * r["rep_streak"])
        X.append(base)
    return X

# ==============================================================================
# 4. Evaluation Function with Trajectory-Clustered Uncertainty
# ==============================================================================

def score_all_methods(rows, frozen_models):
    """
    Computes predictions for B3, B8, M1, M2, M3 using frozen parameters.
    """
    preds = {}
    # B3: task_difficulty, budget_fraction
    X_b3 = extract_features(rows, ["task_difficulty", "budget_fraction"])
    p_b3 = frozen_models["B3_context_combined"]
    preds["B3_context_combined"] = predict_frozen_logistic(X_b3, p_b3["means"], p_b3["stds"], p_b3["weights"])

    # B8: task_difficulty, budget_fraction, cum_errors
    X_b8 = extract_features(rows, ["task_difficulty", "budget_fraction", "cum_errors"])
    p_b8 = frozen_models["B8_context_plus_errors"]
    preds["B8_context_plus_errors"] = predict_frozen_logistic(X_b8, p_b8["means"], p_b8["stds"], p_b8["weights"])

    # M1: Core 8 features
    X_m1 = extract_features(rows, CORE_FEATS)
    p_m1 = frozen_models["M1_Risk_Logistic_L2"]
    preds["M1_Risk_Logistic_L2"] = predict_frozen_logistic(X_m1, p_m1["means"], p_m1["stds"], p_m1["weights"])

    # M2: Core 8 features + 3 interactions
    X_m2 = extract_features(rows, CORE_FEATS, add_interactions=True)
    p_m2 = frozen_models["M2_Risk_Logistic_Interactions"]
    preds["M2_Risk_Logistic_Interactions"] = predict_frozen_logistic(X_m2, p_m2["means"], p_m2["stds"], p_m2["weights"])

    # M3: Decision Tree
    X_m3 = extract_features(rows, CORE_FEATS)
    p_m3 = frozen_models["M3_Risk_Decision_Tree"]
    preds["M3_Risk_Decision_Tree"] = predict_frozen_tree(X_m3, p_m3["tree_structure"], CORE_FEATS)

    return preds

def run_evaluation_with_bootstrap(rows, frozen_models, target_col="y_terminal", n_boot=BOOTSTRAP_ITERATIONS):
    random.seed(BOOTSTRAP_SEED)

    y_true = [r[target_col] for r in rows]
    weights = [r["weight_inv_T"] for r in rows]
    n_instances = len(rows)
    prev = mean(y_true)

    traj_dict = defaultdict(list)
    for r in rows:
        traj_dict[r["trajectory_id"]].append(r)
    unique_trajs = sorted(list(traj_dict.keys()))
    n_trajs = len(unique_trajs)

    methods = ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]
    preds = score_all_methods(rows, frozen_models)

    # Point metrics
    point_stats = {}
    for mid in methods:
        s = preds[mid]
        auc = mann_whitney_auroc(y_true, s)
        pra = average_precision_prauc(y_true, s)
        brier = brier_score(y_true, s)
        ece = compute_ece(y_true, s)
        w_auc = weighted_auroc(y_true, s, weights)
        w_brier = weighted_brier_score(y_true, s, weights)

        # Per-trajectory aggregated score AUROC
        traj_y = []
        traj_s = []
        for tid in unique_trajs:
            t_rows = traj_dict[tid]
            t_indices = [rows.index(r) for r in t_rows]
            traj_y.append(t_rows[0][target_col])
            traj_s.append(mean([s[idx] for idx in t_indices]))
        traj_auc = mann_whitney_auroc(traj_y, traj_s)

        point_stats[mid] = {
            "auroc": auc,
            "pr_auc": pra,
            "brier": brier,
            "ece": ece,
            "weighted_auroc": w_auc,
            "weighted_brier": w_brier,
            "trajectory_level_auroc": traj_auc
        }

    # Bootstrap distributions
    boot_aucs = {mid: [] for mid in methods}
    boot_praucs = {mid: [] for mid in methods}
    boot_deltas_vs_b3 = {mid: [] for mid in methods}
    boot_deltas_vs_b8 = {mid: [] for mid in methods}

    for b in range(n_boot):
        sampled_tids = random.choices(unique_trajs, k=n_trajs)
        sampled_rows = []
        for tid in sampled_tids:
            sampled_rows.extend(traj_dict[tid])

        b_y = [r[target_col] for r in sampled_rows]
        n_pos = sum(b_y)
        if n_pos == 0 or n_pos == len(b_y):
            continue

        b_preds = score_all_methods(sampled_rows, frozen_models)
        b_b3_auc = mann_whitney_auroc(b_y, b_preds["B3_context_combined"])
        b_b8_auc = mann_whitney_auroc(b_y, b_preds["B8_context_plus_errors"])

        for mid in methods:
            m_auc = mann_whitney_auroc(b_y, b_preds[mid])
            m_pra = average_precision_prauc(b_y, b_preds[mid])
            boot_aucs[mid].append(m_auc)
            boot_praucs[mid].append(m_pra)
            boot_deltas_vs_b3[mid].append(m_auc - b_b3_auc)
            boot_deltas_vs_b8[mid].append(m_auc - b_b8_auc)

    results = {}
    for mid in methods:
        aucs_s = sorted(boot_aucs[mid])
        pras_s = sorted(boot_praucs[mid])
        d_b3_s = sorted(boot_deltas_vs_b3[mid])
        d_b8_s = sorted(boot_deltas_vs_b8[mid])

        results[mid] = {
            "auroc": round(point_stats[mid]["auroc"], 4),
            "auroc_ci_95": [round(quantile(aucs_s, 0.025), 4), round(quantile(aucs_s, 0.975), 4)],
            "auroc_se": round(std_dev(aucs_s), 4),
            "pr_auc": round(point_stats[mid]["pr_auc"], 4),
            "pr_auc_ci_95": [round(quantile(pras_s, 0.025), 4), round(quantile(pras_s, 0.975), 4)],
            "pr_auc_se": round(std_dev(pras_s), 4),
            "brier_score": round(point_stats[mid]["brier"], 4),
            "ece": round(point_stats[mid]["ece"], 4),
            "weighted_auroc": round(point_stats[mid]["weighted_auroc"], 4),
            "weighted_brier": round(point_stats[mid]["weighted_brier"], 4),
            "trajectory_level_auroc": round(point_stats[mid]["trajectory_level_auroc"], 4),
            "paired_delta_vs_B3": {
                "delta_auroc": round(point_stats[mid]["auroc"] - point_stats["B3_context_combined"]["auroc"], 4),
                "ci_95": [round(quantile(d_b3_s, 0.025), 4), round(quantile(d_b3_s, 0.975), 4)],
                "p_lt_05": bool(quantile(d_b3_s, 0.025) > 0.0)
            },
            "paired_delta_vs_B8": {
                "delta_auroc": round(point_stats[mid]["auroc"] - point_stats["B8_context_plus_errors"]["auroc"], 4),
                "ci_95": [round(quantile(d_b8_s, 0.025), 4), round(quantile(d_b8_s, 0.975), 4)],
                "p_lt_05": bool(quantile(d_b8_s, 0.025) > 0.0)
            }
        }

    return {
        "n_instances": n_instances,
        "n_trajectories": n_trajs,
        "positive_count": sum(y_true),
        "prevalence": round(prev, 4),
        "methods": results
    }

# ==============================================================================
# 5. Main Execution Script
# ==============================================================================

def main():
    print("=== Phase 5.8: Evaluate Future-Failure Prediction ===")

    # 1. Load frozen parameters from Phase 5.6 and 5.7
    with open("results/phase5/phase5_7_risk_models_results.json", "r") as f:
        p57_data = json.load(f)

    with open("results/phase5/phase5_6_baseline_results.json", "r") as f:
        p56_data = json.load(f)

    # Reconstruct frozen models dictionary for scoring
    # Note: B3 and B8 parameters from Phase 5.6
    p56_models = p56_data["calibrated_model_parameters"]["y_terminal"]
    p57_models = p57_data["fitted_model_parameters"]

    frozen_models = {
        "B3_context_combined": p56_models["B3_context_combined"],
        "B8_context_plus_errors": p56_models["B8_context_plus_errors"],
        "M1_Risk_Logistic_L2": p57_models["M1_Risk_Logistic_L2"],
        "M2_Risk_Logistic_Interactions": p57_models["M2_Risk_Logistic_Interactions"],
        "M3_Risk_Decision_Tree": p57_models["M3_Risk_Decision_Tree"]
    }

    print("Loaded frozen model parameters for B3, B8, M1, M2, and M3.")
    print("Zero retraining or threshold tuning will be performed.")

    # 2. Load evaluation datasets
    eval_csv = "results/phase5/prefix_dataset_eval_310.csv"
    p3_csv = "results/phase5/prefix_dataset_baseline_p3_120.csv"
    raw_dir_p4 = "results/phase4/khanal/raw"
    raw_dir_p3 = "results/baseline/raw"

    eval_rows = load_and_enrich_dataset(eval_csv, raw_dir_p4)
    p3_rows = load_and_enrich_dataset(p3_csv, raw_dir_p3)

    print(f"Loaded {len(eval_rows)} evaluation prefixes (310 trajectories).")
    print(f"Loaded {len(p3_rows)} Phase 3 generalization prefixes (120 trajectories).")

    # 3. Primary Target: Terminal Failure (Y_terminal)
    print("\n--- Evaluating Primary Target: Y_terminal ---")
    eval_full = run_evaluation_with_bootstrap(eval_rows, frozen_models, target_col="y_terminal")
    eval_early_mid = run_evaluation_with_bootstrap([r for r in eval_rows if r["step"] <= 10], frozen_models, target_col="y_terminal")
    eval_late = run_evaluation_with_bootstrap([r for r in eval_rows if r["step"] > 10], frozen_models, target_col="y_terminal")
    gen_p3 = run_evaluation_with_bootstrap(p3_rows, frozen_models, target_col="y_terminal")

    # 4. Secondary Horizon-Bounded Targets: Y_Δ1, Y_Δ2, Y_Δ3, Y_Δ5
    print("\n--- Evaluating Secondary Horizon Targets: Y_Δ1, Y_Δ2, Y_Δ3, Y_Δ5 ---")
    horizon_results = {}
    for h_target in ["y_imminent_fail_h1", "y_imminent_fail_h2", "y_imminent_fail_h3", "y_imminent_fail_h5"]:
        print(f"Evaluating {h_target}...")
        # Note: In Phase 5.8, we evaluate how well the risk models predict each horizon target
        # For horizon-bounded targets, t <= 10 is the primary actionable early-warning analysis
        h_full = run_evaluation_with_bootstrap(eval_rows, frozen_models, target_col=h_target)
        h_early = run_evaluation_with_bootstrap([r for r in eval_rows if r["step"] <= 10], frozen_models, target_col=h_target)
        h_late = run_evaluation_with_bootstrap([r for r in eval_rows if r["step"] > 10], frozen_models, target_col=h_target)
        horizon_results[h_target] = {
            "full_eval": h_full,
            "early_to_mid_t_le_10": h_early,
            "late_t_gt_10": h_late
        }

    # 5. Fixed-Step Cross-Sectional Analysis
    print("\n--- Computing Fixed-Step Cross-Sectional Metrics ---")
    fixed_step_results = {}
    for s in [2, 4, 6, 8, 10, 12, 14]:
        s_rows = [r for r in eval_rows if r["step"] == s]
        if not s_rows: continue
        s_preds = score_all_methods(s_rows, frozen_models)
        y_s = [r["y_terminal"] for r in s_rows]
        s_metrics = {}
        for mid in ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
            s_metrics[mid] = {
                "auroc": round(mann_whitney_auroc(y_s, s_preds[mid]), 4),
                "pr_auc": round(average_precision_prauc(y_s, s_preds[mid]), 4),
                "brier": round(brier_score(y_s, s_preds[mid]), 4)
            }
        fixed_step_results[f"step_{s}"] = {
            "n_trajectories": len(s_rows),
            "failure_rate": round(mean(y_s), 4),
            "methods": s_metrics
        }

    # 6. Task Difficulty Breakdown
    print("\n--- Computing Task Difficulty Breakdown ---")
    difficulty_results = {}
    for lvl in [1, 2, 3, 4]:
        d_rows = [r for r in eval_rows if int(r["task_difficulty"]) == lvl]
        d_preds = score_all_methods(d_rows, frozen_models)
        y_d = [r["y_terminal"] for r in d_rows]
        d_metrics = {}
        for mid in ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
            d_metrics[mid] = {
                "auroc": round(mann_whitney_auroc(y_d, d_preds[mid]), 4),
                "pr_auc": round(average_precision_prauc(y_d, d_preds[mid]), 4),
                "brier": round(brier_score(y_d, d_preds[mid]), 4)
            }
        difficulty_results[f"level_{lvl}"] = {
            "n_prefixes": len(d_rows),
            "n_trajectories": len(set(r["trajectory_id"] for r in d_rows)),
            "failure_rate": round(mean(y_d), 4),
            "methods": d_metrics
        }

    # 7. Compile Final Output JSON
    output_json = {
        "metadata": {
            "phase": "5.8",
            "title": "Future-Failure Prediction Evaluation",
            "date": "October 13, 2026",
            "frozen_source_artifacts": [
                "results/phase5/phase5_6_baseline_results.json",
                "results/phase5/phase5_7_risk_models_results.json"
            ],
            "evaluation_partition": "Phase 4 Held-Out Evaluation (N=310 trajectories, M=3556 prefixes)",
            "generalization_benchmark": "Phase 3 Independent Baseline (N=120 trajectories, M=1358 prefixes)",
            "methods_compared": [
                "B3_context_combined",
                "B8_context_plus_errors",
                "M1_Risk_Logistic_L2",
                "M2_Risk_Logistic_Interactions",
                "M3_Risk_Decision_Tree"
            ],
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_iterations": BOOTSTRAP_ITERATIONS
        },
        "primary_terminal_failure_evaluation": {
            "full_evaluation_310": eval_full,
            "actionable_early_to_mid_t_le_10": eval_early_mid,
            "late_steps_t_gt_10": eval_late,
            "phase3_generalization_120": gen_p3
        },
        "secondary_horizon_targets_evaluation": horizon_results,
        "fixed_step_cross_sectional_evaluation": fixed_step_results,
        "task_difficulty_breakdown": difficulty_results
    }

    out_path = "results/phase5/phase5_8_future_failure_evaluation.json"
    with open(out_path, "w") as f:
        json.dump(output_json, f, indent=2)
    print(f"\nSaved machine-readable results to {out_path}")

    # Summary Display
    print("\n==========================================================================================")
    print("PHASE 5.8 FUTURE-FAILURE PREDICTION SUMMARY (N=310 Held-Out Evaluation)")
    print("==========================================================================================")
    print("Target: Y_terminal (Full Evaluation, M=3556 prefixes)")
    print(f"{'Method':30s} | {'AUROC':7s} | {'95% Clustered CI':18s} | {'PR-AUC':7s} | {'Brier':7s} | {'Δ vs B3':16s} | {'Δ vs B8':16s}")
    print("-" * 115)
    for mid in ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
        m = eval_full["methods"][mid]
        d_b3 = f"{m['paired_delta_vs_B3']['delta_auroc']:+.3f} {m['paired_delta_vs_B3']['ci_95']}"
        d_b8 = f"{m['paired_delta_vs_B8']['delta_auroc']:+.3f} {m['paired_delta_vs_B8']['ci_95']}"
        print(f"{mid:30s} | {m['auroc']:7.4f} | {str(m['auroc_ci_95']):18s} | {m['pr_auc']:7.4f} | {m['brier_score']:7.4f} | {d_b3:16s} | {d_b8:16s}")

    print("\nActionable Early-to-Mid Horizon: Y_terminal (t <= 10, M=2744 prefixes)")
    print(f"{'Method':30s} | {'AUROC':7s} | {'95% Clustered CI':18s} | {'PR-AUC':7s} | {'Brier':7s} | {'Δ vs B3':16s} | {'Δ vs B8':16s}")
    print("-" * 115)
    for mid in ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
        m = eval_early_mid["methods"][mid]
        d_b3 = f"{m['paired_delta_vs_B3']['delta_auroc']:+.3f} {m['paired_delta_vs_B3']['ci_95']}"
        d_b8 = f"{m['paired_delta_vs_B8']['delta_auroc']:+.3f} {m['paired_delta_vs_B8']['ci_95']}"
        print(f"{mid:30s} | {m['auroc']:7.4f} | {str(m['auroc_ci_95']):18s} | {m['pr_auc']:7.4f} | {m['brier_score']:7.4f} | {d_b3:16s} | {d_b8:16s}")

    print("\nActionable Early Warning: Y_Δ3 (Failure within 3 steps, t <= 10, M=2744 prefixes)")
    print(f"{'Method':30s} | {'AUROC':7s} | {'95% Clustered CI':18s} | {'PR-AUC':7s} | {'Brier':7s} | {'Δ vs B3':16s} | {'Δ vs B8':16s}")
    print("-" * 115)
    for mid in ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
        m = horizon_results["y_imminent_fail_h3"]["early_to_mid_t_le_10"]["methods"][mid]
        d_b3 = f"{m['paired_delta_vs_B3']['delta_auroc']:+.3f} {m['paired_delta_vs_B3']['ci_95']}"
        d_b8 = f"{m['paired_delta_vs_B8']['delta_auroc']:+.3f} {m['paired_delta_vs_B8']['ci_95']}"
        print(f"{mid:30s} | {m['auroc']:7.4f} | {str(m['auroc_ci_95']):18s} | {m['pr_auc']:7.4f} | {m['brier_score']:7.4f} | {d_b3:16s} | {d_b8:16s}")

if __name__ == "__main__":
    main()
