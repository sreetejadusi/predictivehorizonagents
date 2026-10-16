#!/usr/bin/env python3
"""
Phase 5.6: Establish Simple Prediction Baselines
Evaluates simple, transparent prediction baselines for online failure prediction:
1. B0_prevalence: Constant pilot prevalence prior.
2. B1_difficulty: Task difficulty tier only (static context).
3. B2_budget_fraction: Step budget position only (administrative clock).
4. B3_context_combined: Task difficulty + budget fraction (non-behavioral baseline).
5. B4_cum_errors: Cumulative tool errors (behavioral).
6. B5_consec_errors: Consecutive error streak (behavioral).
7. B6_rep_streak: Action repetition streak (behavioral).
8. B7_tool_entropy: Sliding tool entropy (behavioral).
9. B8_context_plus_errors: Context (diff + budget) + cumulative errors.
10. B9_context_plus_all_errors: Context + cum_errors + consec_errors.

Evaluated on:
- Primary Target: Y_terminal
- Horizon Targets: Y_Δ1, Y_Δ2, Y_Δ3, Y_Δ5

Stratifications:
- Full evaluation set (t in 1..15, N=310, M=3556)
- Early-to-mid steps (t <= 10, N=310, M=2788)
- Late steps (t > 10, N=192, M=768)
- Independent Phase 3 generalization benchmark (N=120, M=1358)

Uncertainty:
- Trajectory-clustered bootstrap (B=1000, seed=4242) for all AUROCs, PR-AUCs, and paired ΔAUROCs.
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
# 1. Pure Python Math & Optimization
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
            if combined[j][1] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        cur_recall = tp / n1
        cur_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        if cur_recall > prev_recall:
            ap += cur_precision * (cur_recall - prev_recall)
            prev_recall = cur_recall
        i = j
    return ap

def compute_brier(y_true, y_prob):
    return sum((p - y) ** 2 for p, y in zip(y_prob, y_true)) / len(y_true)

def compute_ece(y_true, y_prob, n_bins=10):
    bin_size = 1.0 / n_bins
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        low = b * bin_size
        high = (b + 1) * bin_size
        indices = [i for i, p in enumerate(y_prob) if (low <= p < high or (b == n_bins - 1 and p == 1.0))]
        if not indices:
            continue
        bin_acc = sum(y_true[i] for i in indices) / len(indices)
        bin_conf = sum(y_prob[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(bin_acc - bin_conf)
    return ece

def fit_logistic_standardized(X_raw, y, lr=0.05, n_iter=1500, l2=0.01):
    """
    Standardizes features based on calibration set and fits L2 regularized logistic regression.
    Returns: (means, stds, weights) where weights[0] is bias.
    """
    n = len(X_raw)
    d = len(X_raw[0])
    means = [mean([row[j] for row in X_raw]) for j in range(d)]
    stds = [std_dev([row[j] for row in X_raw]) for j in range(d)]
    stds = [s if s > 1e-6 else 1.0 for s in stds]

    X_std = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X_raw]
    w = [0.0] * (d + 1)

    for it in range(n_iter):
        grad = [0.0] * (d + 1)
        for i in range(n):
            xi = [1.0] + X_std[i]
            z = sum(w[j] * xi[j] for j in range(d + 1))
            p = sigmoid(z)
            err = p - y[i]
            for j in range(d + 1):
                grad[j] += err * xi[j]
        grad[0] /= n
        for j in range(1, d + 1):
            grad[j] = (grad[j] / n) + (l2 * w[j])
        for j in range(d + 1):
            w[j] -= lr * grad[j]

    return {
        "means": means,
        "stds": stds,
        "weights": w
    }

def predict_logistic(X_raw, model):
    means = model["means"]
    stds = model["stds"]
    w = model["weights"]
    d = len(means)
    probas = []
    for row in X_raw:
        xi = [1.0] + [(row[j] - means[j]) / stds[j] for j in range(d)]
        z = sum(w[j] * xi[j] for j in range(d + 1))
        probas.append(sigmoid(z))
    return probas

# ==============================================================================
# 2. Data Loading & Enrichment Pipeline
# ==============================================================================

def load_enriched_partition(csv_path, raw_dir):
    """Loads CSV and enriches with consec_errors from raw JSON traces."""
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

        # Sort by step
        t_rows_sorted = sorted(t_rows, key=lambda x: int(x["step"]))
        consec_err = 0
        for r in t_rows_sorted:
            step_idx = int(r["step"])
            if raw_steps and step_idx <= len(raw_steps):
                s_raw = raw_steps[step_idx - 1]
                if s_raw.get("error") is not None:
                    consec_err += 1
                else:
                    consec_err = 0
            else:
                consec_err = int(r["cum_errors"]) # fallback

            record = {
                "trajectory_id": tid,
                "task_id": r["task_id"],
                "step": step_idx,
                "task_difficulty": float(r["task_difficulty"]),
                "trajectory_total_steps": int(r["trajectory_total_steps"]),
                "remaining_steps": int(r["remaining_steps"]),
                "cum_errors": float(r["cum_errors"]),
                "consec_errors": float(consec_err),
                "rep_streak": float(r["rep_streak"]),
                "tool_entropy_nats": float(r["tool_entropy_nats"]),
                "budget_fraction": float(r["budget_fraction"]),
                "y_terminal": int(r["y_terminal"]),
                "y_imminent_fail_h1": int(r["y_imminent_fail_h1"]),
                "y_imminent_fail_h2": int(r["y_imminent_fail_h2"]),
                "y_imminent_fail_h3": int(r["y_imminent_fail_h3"]),
                "y_imminent_fail_h5": int(r["y_imminent_fail_h5"]),
                "termination_reason": r["termination_reason"]
            }
            enriched.append(record)
    return enriched

# ==============================================================================
# 3. Model Calibration & Evaluation Suite
# ==============================================================================

BASELINE_SPECS = [
    {
        "id": "B0_prevalence",
        "name": "Prevalence Null Baseline",
        "type": "constant",
        "description": "Predicts constant calibration prior π_calib."
    },
    {
        "id": "B1_difficulty",
        "name": "Task Difficulty Baseline",
        "type": "logistic",
        "features": ["task_difficulty"],
        "description": "Univariate logistic model using static task difficulty tier (diff in {1,2,3,4})."
    },
    {
        "id": "B2_budget_fraction",
        "name": "Step Budget Position Baseline",
        "type": "logistic",
        "features": ["budget_fraction"],
        "description": "Univariate logistic model using elapsed budget fraction (t / 15)."
    },
    {
        "id": "B3_context_combined",
        "name": "Context Baseline (Diff + Budget)",
        "type": "logistic",
        "features": ["task_difficulty", "budget_fraction"],
        "description": "Bivariate logistic model combining task difficulty and budget fraction (non-behavioral reference)."
    },
    {
        "id": "B4_cum_errors",
        "name": "Cumulative Errors Baseline",
        "type": "logistic",
        "features": ["cum_errors"],
        "description": "Univariate logistic model using cumulative tool execution errors."
    },
    {
        "id": "B5_consec_errors",
        "name": "Consecutive Error Streak Baseline",
        "type": "logistic",
        "features": ["consec_errors"],
        "description": "Univariate logistic model using consecutive error streak."
    },
    {
        "id": "B6_rep_streak",
        "name": "Action Repetition Streak Baseline",
        "type": "logistic",
        "features": ["rep_streak"],
        "description": "Univariate logistic model using consecutive action repetition streak."
    },
    {
        "id": "B7_tool_entropy",
        "name": "Sliding Tool Entropy Baseline",
        "type": "logistic",
        "features": ["tool_entropy_nats"],
        "description": "Univariate logistic model using sliding tool entropy (nats)."
    },
    {
        "id": "B8_context_plus_errors",
        "name": "Context + Errors Composite",
        "type": "logistic",
        "features": ["task_difficulty", "budget_fraction", "cum_errors"],
        "description": "Trivariate logistic model adding cumulative errors to context features."
    },
    {
        "id": "B9_context_plus_all_errors",
        "name": "Context + Compound Errors Composite",
        "type": "logistic",
        "features": ["task_difficulty", "budget_fraction", "cum_errors", "consec_errors"],
        "description": "Multivariate logistic model adding both cumulative and consecutive errors to context."
    }
]

def calibrate_baselines_on_pilot(pilot_rows, target_col):
    """Fits all baselines strictly on the 50 pilot trajectories."""
    y_pilot = [r[target_col] for r in pilot_rows]
    pi_pilot = mean(y_pilot)

    fitted_models = {}
    for spec in BASELINE_SPECS:
        bid = spec["id"]
        btype = spec["type"]
        if btype == "constant":
            fitted_models[bid] = {"type": "constant", "prior": pi_pilot}
        elif btype == "logistic":
            feat_keys = spec["features"]
            X_pilot = [[r[k] for k in feat_keys] for r in pilot_rows]
            model = fit_logistic_standardized(X_pilot, y_pilot, lr=0.05, n_iter=1500, l2=0.01)
            model["type"] = "logistic"
            model["features"] = feat_keys
            fitted_models[bid] = model
    return fitted_models

def score_dataset(rows, fitted_models, target_col):
    """Scores a dataset with all calibrated baselines."""
    y_true = [r[target_col] for r in rows]
    predictions = {}
    for bid, model in fitted_models.items():
        if model["type"] == "constant":
            p = model["prior"]
            predictions[bid] = [p] * len(rows)
        elif model["type"] == "logistic":
            feat_keys = model["features"]
            X_eval = [[r[k] for k in feat_keys] for r in rows]
            predictions[bid] = predict_logistic(X_eval, model)
    return y_true, predictions

# ==============================================================================
# 4. Trajectory-Clustered Bootstrapping Engine
# ==============================================================================

def evaluate_with_trajectory_bootstrap(rows, fitted_models, target_col, n_boot=BOOTSTRAP_ITERATIONS):
    """
    Computes AUROC, PR-AUC, Brier score, ECE, and trajectory-clustered bootstrap 95% CIs.
    Also computes paired bootstrap difference: ΔAUROC = B8 - B3 (Behavioral vs Context).
    """
    random.seed(BOOTSTRAP_SEED)

    # Group by trajectory
    traj_dict = defaultdict(list)
    for r in rows:
        traj_dict[r["trajectory_id"]].append(r)

    unique_trajs = sorted(list(traj_dict.keys()))
    n_trajs = len(unique_trajs)

    y_true_base, preds_base = score_dataset(rows, fitted_models, target_col)
    prevalence_base = mean(y_true_base)

    # Point metrics
    point_results = {}
    for bid in fitted_models.keys():
        scores = preds_base[bid]
        auc = mann_whitney_auroc(y_true_base, scores)
        pr = average_precision_prauc(y_true_base, scores)
        brier = compute_brier(y_true_base, scores)
        ece = compute_ece(y_true_base, scores)
        point_results[bid] = {
            "auroc": auc,
            "pr_auc": pr,
            "brier": brier,
            "ece": ece
        }

    # Paired delta point estimate
    delta_b8_b3 = point_results["B8_context_plus_errors"]["auroc"] - point_results["B3_context_combined"]["auroc"]
    delta_pr_b8_b3 = point_results["B8_context_plus_errors"]["pr_auc"] - point_results["B3_context_combined"]["pr_auc"]

    # Bootstrap distributions
    boot_aucs = {bid: [] for bid in fitted_models.keys()}
    boot_praucs = {bid: [] for bid in fitted_models.keys()}
    boot_deltas = []
    boot_deltas_pr = []

    for b in range(n_boot):
        sampled_tids = random.choices(unique_trajs, k=n_trajs)
        sampled_rows = []
        for tid in sampled_tids:
            sampled_rows.extend(traj_dict[tid])

        b_y, b_preds = score_dataset(sampled_rows, fitted_models, target_col)
        n_pos = sum(b_y)
        if n_pos == 0 or n_pos == len(b_y):
            continue

        for bid in fitted_models.keys():
            scores = b_preds[bid]
            boot_aucs[bid].append(mann_whitney_auroc(b_y, scores))
            boot_praucs[bid].append(average_precision_prauc(b_y, scores))

        # Paired delta
        d_auc = mann_whitney_auroc(b_y, b_preds["B8_context_plus_errors"]) - mann_whitney_auroc(b_y, b_preds["B3_context_combined"])
        d_pr = average_precision_prauc(b_y, b_preds["B8_context_plus_errors"]) - average_precision_prauc(b_y, b_preds["B3_context_combined"])
        boot_deltas.append(d_auc)
        boot_deltas_pr.append(d_pr)

    summary_metrics = {}
    for bid in fitted_models.keys():
        aucs_sorted = sorted(boot_aucs[bid])
        praucs_sorted = sorted(boot_praucs[bid])
        summary_metrics[bid] = {
            "auroc": round(point_results[bid]["auroc"], 4),
            "auroc_ci_95": [round(quantile(aucs_sorted, 0.025), 4), round(quantile(aucs_sorted, 0.975), 4)],
            "auroc_se": round(std_dev(aucs_sorted), 4),
            "pr_auc": round(point_results[bid]["pr_auc"], 4),
            "pr_auc_ci_95": [round(quantile(praucs_sorted, 0.025), 4), round(quantile(praucs_sorted, 0.975), 4)],
            "pr_auc_se": round(std_dev(praucs_sorted), 4),
            "brier_score": round(point_results[bid]["brier"], 4),
            "ece": round(point_results[bid]["ece"], 4)
        }

    deltas_sorted = sorted(boot_deltas)
    deltas_pr_sorted = sorted(boot_deltas_pr)
    paired_comparison = {
        "contrast": "B8_context_plus_errors vs B3_context_combined",
        "delta_auroc": round(delta_b8_b3, 4),
        "delta_auroc_ci_95": [round(quantile(deltas_sorted, 0.025), 4), round(quantile(deltas_sorted, 0.975), 4)],
        "delta_auroc_se": round(std_dev(deltas_sorted), 4),
        "statistically_significant_at_p05": bool(quantile(deltas_sorted, 0.025) > 0.0),
        "delta_pr_auc": round(delta_pr_b8_b3, 4),
        "delta_pr_auc_ci_95": [round(quantile(deltas_pr_sorted, 0.025), 4), round(quantile(deltas_pr_sorted, 0.975), 4)]
    }

    return {
        "n_prefixes": len(rows),
        "n_trajectories": n_trajs,
        "positive_count": sum(y_true_base),
        "prevalence": round(prevalence_base, 4),
        "baselines": summary_metrics,
        "paired_behavioral_incremental_test": paired_comparison
    }

# ==============================================================================
# 5. Main Execution Script
# ==============================================================================

def main():
    print("=== Phase 5.6: Establish Simple Prediction Baselines ===")

    # 1. Load data
    pilot_csv = "results/phase5/prefix_dataset_pilot_50.csv"
    eval_csv = "results/phase5/prefix_dataset_eval_310.csv"
    p3_csv = "results/phase5/prefix_dataset_baseline_p3_120.csv"
    raw_dir_p4 = "results/phase4/khanal/raw"
    raw_dir_p3 = "results/baseline/raw"

    pilot_rows = load_enriched_partition(pilot_csv, raw_dir_p4)
    eval_rows = load_enriched_partition(eval_csv, raw_dir_p4)
    p3_rows = load_enriched_partition(p3_csv, raw_dir_p3)

    print(f"Loaded {len(pilot_rows)} pilot prefixes (50 trajs).")
    print(f"Loaded {len(eval_rows)} eval prefixes (310 trajs).")
    print(f"Loaded {len(p3_rows)} baseline prefixes (120 trajs).")

    # Define targets to benchmark
    targets = [
        "y_terminal",
        "y_imminent_fail_h1",
        "y_imminent_fail_h2",
        "y_imminent_fail_h3",
        "y_imminent_fail_h5"
    ]

    all_results = {
        "metadata": {
            "phase": "5.6",
            "title": "Simple Prediction Baselines Benchmark",
            "date": "October 12, 2026",
            "calibration_partition": "Phase 4 Pilot (N=50 trajectories, M=534 prefixes)",
            "evaluation_partition": "Phase 4 Unseen Evaluation (N=310 trajectories, M=3556 prefixes)",
            "generalization_benchmark": "Phase 3 Independent Baseline (N=120 trajectories, M=1358 prefixes)",
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
            "baselines_evaluated": [s["id"] for s in BASELINE_SPECS]
        },
        "calibrated_model_parameters": {},
        "target_benchmarks": {}
    }

    # Loop over targets
    for tgt in targets:
        print(f"\n------------------------------------------------------------")
        print(f"Benchmarking Target: {tgt}")
        print(f"------------------------------------------------------------")

        # 1. Calibrate on Pilot Split
        fitted_models = calibrate_baselines_on_pilot(pilot_rows, tgt)
        all_results["calibrated_model_parameters"][tgt] = {
            bid: {
                "type": m["type"],
                "weights": [round(w, 4) for w in m["weights"]] if "weights" in m else None,
                "means": [round(mu, 4) for mu in m["means"]] if "means" in m else None,
                "stds": [round(s, 4) for s in m["stds"]] if "stds" in m else None,
                "prior": round(m["prior"], 4) if "prior" in m else None
            }
            for bid, m in fitted_models.items()
        }

        # 2. Evaluate on Full Evaluation Dataset (t in 1..15)
        print("Running Trajectory-Clustered Bootstrap on Full Eval Partition (N=310)...")
        eval_full = evaluate_with_trajectory_bootstrap(eval_rows, fitted_models, tgt)

        # 3. Evaluate on Early-to-Mid Steps (t <= 10)
        print("Evaluating Early-to-Mid Steps (t <= 10)...")
        eval_early_mid_rows = [r for r in eval_rows if r["step"] <= 10]
        eval_early_mid = evaluate_with_trajectory_bootstrap(eval_early_mid_rows, fitted_models, tgt)

        # 4. Evaluate on Late Steps (t > 10)
        print("Evaluating Late Steps (t > 10)...")
        eval_late_rows = [r for r in eval_rows if r["step"] > 10]
        eval_late = evaluate_with_trajectory_bootstrap(eval_late_rows, fitted_models, tgt)

        # 5. Evaluate on Independent Phase 3 Generalization Benchmark
        print("Evaluating Independent Phase 3 Generalization Benchmark (N=120)...")
        eval_p3 = evaluate_with_trajectory_bootstrap(p3_rows, fitted_models, tgt)

        all_results["target_benchmarks"][tgt] = {
            "eval_full_t_1_to_15": eval_full,
            "eval_early_to_mid_t_le_10": eval_early_mid,
            "eval_late_t_gt_10": eval_late,
            "generalization_phase3_120": eval_p3
        }

        # Print quick summary for y_terminal and y_imminent_fail_h3
        print(f"\n--- Results Summary for {tgt} (Full Eval Set) ---")
        for bid in ["B0_prevalence", "B1_difficulty", "B2_budget_fraction", "B3_context_combined", "B4_cum_errors", "B8_context_plus_errors"]:
            res = eval_full["baselines"][bid]
            print(f"  {bid:25s}: AUROC={res['auroc']:.4f} {res['auroc_ci_95']} | PR-AUC={res['pr_auc']:.4f} {res['pr_auc_ci_95']} | Brier={res['brier_score']:.4f}")
        comp = eval_full["paired_behavioral_incremental_test"]
        print(f"  Incremental Behavioral Gain (B8 - B3): ΔAUROC = {comp['delta_auroc']:+.4f} {comp['delta_auroc_ci_95']} (p<0.05: {comp['statistically_significant_at_p05']})")

    # Save output JSON
    out_json = "results/phase5/phase5_6_baseline_results.json"
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved machine-readable results to {out_json}")

if __name__ == "__main__":
    main()
