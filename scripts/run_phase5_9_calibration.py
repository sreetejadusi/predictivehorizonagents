#!/usr/bin/env python3
"""
Phase 5.9: Evaluate Prediction Calibration
Evaluates whether the frozen trajectory-risk models' predicted failure probabilities
correspond to observed failure frequencies.

Analyzes:
1. Frozen models: B3 (context), B8 (context + cum_errors), M1 (regularized logistic),
   M2 (interaction logistic), M3 (decision tree).
2. Primary benchmark: 310-trajectory held-out evaluation set (3,556 prefixes).
3. Generalization benchmark: 120-trajectory independent Phase 3 dataset (1,358 prefixes).
4. Pilot partition (50 trajectories, 534 prefixes) used strictly for post-hoc calibration fitting.
5. Metrics: Brier score, Log loss (eps=1e-15), Expected Calibration Error (ECE, 10 uniform bins),
   Maximum Calibration Error (MCE), Calibration intercept (a) and slope (b) via logistic regression on logits.
6. 10-bin reliability tables for all models on primary and generalization benchmarks.
7. Stratifications: All prefixes, early-to-mid (t <= 10), late (t > 10), task difficulty levels 1-4.
8. Horizon-specific calibration: Y_Δ1, Y_Δ2, Y_Δ3, Y_Δ5 (prioritizing t <= 10).
   Compares models explicitly trained for horizons vs. naive uncalibrated cross-target terminal risk.
9. Recalibration assessment: Platt scaling fitted on pilot partition and evaluated out-of-sample.
10. Trajectory-clustered bootstrap (B=1,000, seed=4242) for 95% confidence intervals.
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
# 1. Pure Python Numerical & Calibration Routines
# ==============================================================================

def sigmoid(z):
    if z >= 35.0: return 1.0
    elif z <= -35.0: return 0.0
    return 1.0 / (1.0 + math.exp(-z))

def logit(p, eps=1e-12):
    p_clamped = max(eps, min(1.0 - eps, p))
    return math.log(p_clamped / (1.0 - p_clamped))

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

def brier_score(y_true, probas):
    return sum((p - y) ** 2 for p, y in zip(probas, y_true)) / len(y_true)

def log_loss(y_true, probas, eps=1e-15):
    total = 0.0
    for y, p in zip(y_true, probas):
        p_c = max(eps, min(1.0 - eps, p))
        total -= y * math.log(p_c) + (1.0 - y) * math.log(1.0 - p_c)
    return total / len(y_true)

def compute_calibration_bins(y_true, probas, n_bins=10):
    """
    Computes 10 uniform bins [0, 0.1), [0.1, 0.2), ..., [0.9, 1.0].
    Returns ECE, MCE, and the detailed bin reliability table.
    """
    bin_size = 1.0 / n_bins
    n = len(y_true)
    table = []
    ece = 0.0
    mce = 0.0

    for b in range(n_bins):
        low = b * bin_size
        high = (b + 1) * bin_size
        # For the last bin, include p == 1.0
        if b == n_bins - 1:
            indices = [i for i, p in enumerate(probas) if low <= p <= high]
        else:
            indices = [i for i, p in enumerate(probas) if low <= p < high]

        count = len(indices)
        if count == 0:
            table.append({
                "bin_index": b,
                "bin_range": f"[{low:.1f}, {high:.1f})" if b < n_bins - 1 else f"[{low:.1f}, {high:.1f}]",
                "count": 0,
                "pct": 0.0,
                "mean_pred": round(low + 0.5 * bin_size, 4),
                "obs_freq": None,
                "gap": None
            })
            continue

        bin_mean_p = sum(probas[i] for i in indices) / count
        bin_obs_y = sum(y_true[i] for i in indices) / count
        gap = bin_mean_p - bin_obs_y
        abs_gap = abs(gap)

        ece += (count / n) * abs_gap
        if abs_gap > mce:
            mce = abs_gap

        table.append({
            "bin_index": b,
            "bin_range": f"[{low:.1f}, {high:.1f})" if b < n_bins - 1 else f"[{low:.1f}, {high:.1f}]",
            "count": count,
            "pct": round(count / n, 4),
            "mean_pred": round(bin_mean_p, 4),
            "obs_freq": round(bin_obs_y, 4),
            "gap": round(gap, 4)
        })

    return round(ece, 4), round(mce, 4), table

def fit_logistic_calibration_curve(y_true, probas):
    """
    Fits logistic calibration curve: logit(P(Y=1)) = a + b * logit(p).
    Uses damped Newton-Raphson with L2 shrinkage and backtracking line search.
    Returns (intercept_a, slope_b).
    """
    eps = 1e-7
    z = [logit(p, eps=eps) for p in probas]
    n = len(y_true)

    # Check for degenerate cases
    n_pos = sum(y_true)
    if n_pos == 0:
        return -10.0, 1.0
    if n_pos == n:
        return 10.0, 1.0

    a = 0.0
    b = 1.0

    def loss(cur_a, cur_b):
        ll = 0.0
        for i in range(n):
            eta = cur_a + cur_b * z[i]
            p = sigmoid(eta)
            p = max(1e-15, min(1.0 - 1e-15, p))
            ll -= y_true[i] * math.log(p) + (1.0 - y_true[i]) * math.log(1.0 - p)
        # Small ridge penalty on (a - 0)^2 and (b - 1)^2 for stability
        ll += 0.5 * 1e-3 * (cur_a ** 2 + (cur_b - 1.0) ** 2)
        return ll

    cur_loss = loss(a, b)

    for it in range(50):
        g_a = 0.0
        g_b = 0.0
        H_aa = 0.0
        H_ab = 0.0
        H_bb = 0.0

        for i in range(n):
            eta = a + b * z[i]
            p = sigmoid(eta)
            w = max(1e-6, p * (1.0 - p))
            err = p - y_true[i]

            g_a += err
            g_b += err * z[i]
            H_aa += w
            H_ab += w * z[i]
            H_bb += w * z[i] * z[i]

        # Regularization on gradient and Hessian
        g_a += 1e-3 * a
        g_b += 1e-3 * (b - 1.0)
        H_aa += 1e-3 + 1e-4
        H_bb += 1e-3 + 1e-4

        det = H_aa * H_bb - H_ab * H_ab
        if abs(det) < 1e-12:
            break

        delta_a = (H_bb * g_a - H_ab * g_b) / det
        delta_b = (-H_ab * g_a + H_aa * g_b) / det

        step_norm = math.sqrt(delta_a ** 2 + delta_b ** 2)
        if step_norm > 2.0:
            scale = 2.0 / step_norm
            delta_a *= scale
            delta_b *= scale

        step_size = 1.0
        found = False
        for _ in range(10):
            new_a = a - step_size * delta_a
            new_b = b - step_size * delta_b
            new_loss = loss(new_a, new_b)
            if new_loss < cur_loss:
                a, b = new_a, new_b
                cur_loss = new_loss
                found = True
                break
            step_size *= 0.5

        if not found or (abs(delta_a) < 1e-5 and abs(delta_b) < 1e-5):
            break

    return round(a, 4), round(b, 4)

# ==============================================================================
# 2. Dataset Enrichment & Frozen Model Scoring Engine
# ==============================================================================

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

def score_all_models(rows, frozen_models):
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
    # Tree might be under "tree_structure" or "tree"
    tree_struct = p_m3.get("tree_structure") or p_m3.get("tree")
    preds["M3_Risk_Decision_Tree"] = predict_frozen_tree(X_m3, tree_struct, CORE_FEATS)

    return preds

# ==============================================================================
# 3. Comprehensive Calibration Evaluation Engine
# ==============================================================================

def evaluate_calibration_metrics(y_true, probas):
    brier = brier_score(y_true, probas)
    ll = log_loss(y_true, probas)
    ece, mce, table = compute_calibration_bins(y_true, probas)
    a, b = fit_logistic_calibration_curve(y_true, probas)
    return {
        "brier_score": round(brier, 4),
        "log_loss": round(ll, 4),
        "ece": round(ece, 4),
        "mce": round(mce, 4),
        "calibration_intercept_a": a,
        "calibration_slope_b": b,
        "reliability_table_10_bins": table
    }

def run_calibration_evaluation(rows, frozen_models, target_col="y_terminal", n_boot=BOOTSTRAP_ITERATIONS):
    """
    Computes calibration metrics with cluster-robust 95% CIs across trajectories.
    """
    random.seed(BOOTSTRAP_SEED)

    y_true = [r[target_col] for r in rows]
    n_instances = len(rows)
    prev = mean(y_true)

    traj_dict = defaultdict(list)
    for idx, r in enumerate(rows):
        traj_dict[r["trajectory_id"]].append(idx)
    unique_trajs = sorted(list(traj_dict.keys()))
    n_trajs = len(unique_trajs)

    methods = ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]
    preds = score_all_models(rows, frozen_models)

    # Point metrics
    point_results = {}
    for mid in methods:
        point_results[mid] = evaluate_calibration_metrics(y_true, preds[mid])

    # Bootstrap distributions for clustered uncertainty
    boot_briers = {mid: [] for mid in methods}
    boot_loglosses = {mid: [] for mid in methods}
    boot_eces = {mid: [] for mid in methods}

    for _ in range(n_boot):
        s_tids = random.choices(unique_trajs, k=n_trajs)
        s_indices = []
        for tid in s_tids:
            s_indices.extend(traj_dict[tid])

        b_y = [y_true[idx] for idx in s_indices]
        n_pos = sum(b_y)
        if n_pos == 0 or n_pos == len(b_y):
            continue

        for mid in methods:
            b_p = [preds[mid][idx] for idx in s_indices]
            boot_briers[mid].append(brier_score(b_y, b_p))
            boot_loglosses[mid].append(log_loss(b_y, b_p))
            b_ece, _, _ = compute_calibration_bins(b_y, b_p)
            boot_eces[mid].append(b_ece)

    final_methods = {}
    for mid in methods:
        pt = point_results[mid]
        b_s = sorted(boot_briers[mid])
        l_s = sorted(boot_loglosses[mid])
        e_s = sorted(boot_eces[mid])

        final_methods[mid] = {
            "brier_score": pt["brier_score"],
            "brier_ci_95": [round(quantile(b_s, 0.025), 4), round(quantile(b_s, 0.975), 4)],
            "brier_se": round(std_dev(b_s), 4),
            "log_loss": pt["log_loss"],
            "log_loss_ci_95": [round(quantile(l_s, 0.025), 4), round(quantile(l_s, 0.975), 4)],
            "log_loss_se": round(std_dev(l_s), 4),
            "ece": pt["ece"],
            "ece_ci_95": [round(quantile(e_s, 0.025), 4), round(quantile(e_s, 0.975), 4)],
            "ece_se": round(std_dev(e_s), 4),
            "mce": pt["mce"],
            "calibration_intercept_a": pt["calibration_intercept_a"],
            "calibration_slope_b": pt["calibration_slope_b"],
            "reliability_table": pt["reliability_table_10_bins"]
        }

    return {
        "n_instances": n_instances,
        "n_trajectories": n_trajs,
        "positive_count": sum(y_true),
        "prevalence": round(prev, 4),
        "methods": final_methods
    }

# ==============================================================================
# 4. Horizon Models Trainer (Exact Frozen Reconstruction from Phase 5.7)
# ==============================================================================

def fit_logistic_standardized(X, y, l2=0.01, lr=0.05, max_iter=800):
    n = len(X)
    d = len(X[0])
    means = [mean([X[i][j] for i in range(n)]) for j in range(d)]
    stds = [std_dev([X[i][j] for i in range(n)]) for j in range(d)]
    for j in range(d):
        if stds[j] < 1e-9:
            stds[j] = 1.0

    X_std = [[(X[i][j] - means[j]) / stds[j] for j in range(d)] for i in range(n)]
    w = [0.0] * (d + 1)
    for _ in range(max_iter):
        gw = [0.0] * (d + 1)
        for i in range(n):
            z = w[0] + sum(w[j + 1] * X_std[i][j] for j in range(d))
            p = sigmoid(z)
            err = p - y[i]
            gw[0] += err
            for j in range(d):
                gw[j + 1] += err * X_std[i][j]
        gw[0] /= n
        for j in range(1, d + 1):
            gw[j] = (gw[j] / n) + l2 * w[j]
        w[0] -= lr * gw[0]
        for j in range(1, d + 1):
            w[j] -= lr * gw[j]

    return {"means": means, "stds": stds, "weights": w}

def build_decision_tree(X, y, max_depth=3, min_samples_leaf=15):
    def entropy(y_sub):
        n = len(y_sub)
        if n == 0: return 0.0
        p = sum(y_sub) / n
        if p <= 0.0 or p >= 1.0: return 0.0
        return -p * math.log(p) - (1.0 - p) * math.log(1.0 - p)

    def fit_node(indices, depth):
        y_node = [y[i] for i in indices]
        n_node = len(indices)
        mean_y = sum(y_node) / n_node if n_node > 0 else 0.5
        if depth >= max_depth or n_node <= min_samples_leaf or len(set(y_node)) == 1:
            return {"is_leaf": True, "prob": mean_y, "samples": n_node}

        best_gain = -1.0
        best_split = None
        base_ent = entropy(y_node)
        d = len(X[0])

        for j in range(d):
            vals = sorted(list(set(X[i][j] for i in indices)))
            for v_idx in range(len(vals) - 1):
                thresh = 0.5 * (vals[v_idx] + vals[v_idx + 1])
                left = [i for i in indices if X[i][j] <= thresh]
                right = [i for i in indices if X[i][j] > thresh]
                if len(left) < min_samples_leaf or len(right) < min_samples_leaf:
                    continue
                rem_ent = (len(left) / n_node) * entropy([y[i] for i in left]) + (len(right) / n_node) * entropy([y[i] for i in right])
                gain = base_ent - rem_ent
                if gain > best_gain:
                    best_gain = gain
                    best_split = (j, thresh, left, right)

        if best_split is None or best_gain <= 1e-5:
            return {"is_leaf": True, "prob": mean_y, "samples": n_node}

        j, thresh, left, right = best_split
        return {
            "is_leaf": False,
            "feature": CORE_FEATS[j],
            "threshold": thresh,
            "left": fit_node(left, depth + 1),
            "right": fit_node(right, depth + 1),
            "samples": n_node
        }

    return fit_node(list(range(len(X))), 0)

def reconstruct_horizon_models_on_pilot(pilot_rows, target_col):
    """
    Fits B3, B8, M1, M2, M3 on the pilot set for the specified horizon target,
    exactly matching the frozen Phase 5.7 protocol.
    """
    y_pilot = [r[target_col] for r in pilot_rows]

    # B3
    X_b3 = extract_features(pilot_rows, ["task_difficulty", "budget_fraction"])
    m_b3 = fit_logistic_standardized(X_b3, y_pilot, l2=0.01)

    # B8
    X_b8 = extract_features(pilot_rows, ["task_difficulty", "budget_fraction", "cum_errors"])
    m_b8 = fit_logistic_standardized(X_b8, y_pilot, l2=0.01)

    # M1
    X_m1 = extract_features(pilot_rows, CORE_FEATS)
    m_m1 = fit_logistic_standardized(X_m1, y_pilot, l2=0.001)

    # M2
    X_m2 = extract_features(pilot_rows, CORE_FEATS, add_interactions=True)
    m_m2 = fit_logistic_standardized(X_m2, y_pilot, l2=0.001)

    # M3
    m_m3_tree = build_decision_tree(X_m1, y_pilot, max_depth=3, min_samples_leaf=15)
    m_m3 = {"tree_structure": m_m3_tree}

    return {
        "B3_context_combined": m_b3,
        "B8_context_plus_errors": m_b8,
        "M1_Risk_Logistic_L2": m_m1,
        "M2_Risk_Logistic_Interactions": m_m2,
        "M3_Risk_Decision_Tree": m_m3
    }

# ==============================================================================
# 5. Main Execution Flow
# ==============================================================================

def main():
    print("================================================================================")
    print("PHASE 5.9: EVALUATE PREDICTION CALIBRATION")
    print("================================================================================")

    # 1. Load frozen parameters for terminal models from Phase 5.6 and 5.7
    with open("results/phase5/phase5_7_risk_models_results.json", "r") as f:
        p57_data = json.load(f)
    with open("results/phase5/phase5_6_baseline_results.json", "r") as f:
        p56_data = json.load(f)

    p56_models = p56_data["calibrated_model_parameters"]["y_terminal"]
    p57_models = p57_data["fitted_model_parameters"]

    frozen_terminal_models = {
        "B3_context_combined": p56_models["B3_context_combined"],
        "B8_context_plus_errors": p56_models["B8_context_plus_errors"],
        "M1_Risk_Logistic_L2": p57_models["M1_Risk_Logistic_L2"],
        "M2_Risk_Logistic_Interactions": p57_models["M2_Risk_Logistic_Interactions"],
        "M3_Risk_Decision_Tree": p57_models["M3_Risk_Decision_Tree"]
    }

    # 2. Load datasets
    eval_csv = "results/phase5/prefix_dataset_eval_310.csv"
    pilot_csv = "results/phase5/prefix_dataset_pilot_50.csv"
    p3_csv = "results/phase5/prefix_dataset_baseline_p3_120.csv"
    raw_dir_p4 = "results/phase4/khanal/raw"
    raw_dir_p3 = "results/baseline/raw"

    print("Loading and enriching prefix datasets...")
    eval_rows = load_and_enrich_dataset(eval_csv, raw_dir_p4)
    pilot_rows = load_and_enrich_dataset(pilot_csv, raw_dir_p4)
    p3_rows = load_and_enrich_dataset(p3_csv, raw_dir_p3)

    print(f"Eval rows: {len(eval_rows)} (310 trajectories)")
    print(f"Pilot rows: {len(pilot_rows)} (50 trajectories)")
    print(f"Phase 3 rows: {len(p3_rows)} (120 trajectories)")

    # 3. Benchmark 1: Primary Evaluation Partition (N=310, M=3,556)
    print("\n--- Evaluating Primary Benchmark: Full Evaluation Set (N=310) ---")
    eval_benchmark = run_calibration_evaluation(eval_rows, frozen_terminal_models, target_col="y_terminal")

    # 4. Stratifications: Early-to-mid (t <= 10) vs. Late (t > 10)
    print("\n--- Evaluating Stratification: Early-to-Mid (t <= 10) ---")
    eval_early = run_calibration_evaluation([r for r in eval_rows if r["step"] <= 10], frozen_terminal_models, target_col="y_terminal")

    print("\n--- Evaluating Stratification: Late (t > 10) ---")
    eval_late = run_calibration_evaluation([r for r in eval_rows if r["step"] > 10], frozen_terminal_models, target_col="y_terminal")

    # 5. Stratifications: Task Difficulty Levels 1 to 4
    print("\n--- Evaluating Stratification: Task Difficulty Levels 1-4 ---")
    diff_benchmarks = {}
    for lvl in [1, 2, 3, 4]:
        d_rows = [r for r in eval_rows if int(r["task_difficulty"]) == lvl]
        diff_benchmarks[f"level_{lvl}"] = run_calibration_evaluation(d_rows, frozen_terminal_models, target_col="y_terminal")

    # 6. Benchmark 2: Phase 3 Independent Benchmark (N=120, M=1,358)
    print("\n--- Evaluating Generalization Benchmark: Phase 3 Benchmark (N=120) ---")
    p3_benchmark = run_calibration_evaluation(p3_rows, frozen_terminal_models, target_col="y_terminal")

    # 7. Recalibration Assessment: Platt Scaling Fitted on Pilot Split
    print("\n--- Fitting Post-Hoc Platt Scaling Mappings on Pilot Split (N=50) ---")
    pilot_preds = score_all_models(pilot_rows, frozen_terminal_models)
    y_pilot = [r["y_terminal"] for r in pilot_rows]

    methods = ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]
    platt_mappings = {}
    for mid in methods:
        a_pil, b_pil = fit_logistic_calibration_curve(y_pilot, pilot_preds[mid])
        platt_mappings[mid] = {"intercept_a": a_pil, "slope_b": b_pil}
        print(f"  {mid}: Pilot Platt fit a={a_pil:+.4f}, b={b_pil:.4f}")

    # Evaluate Platt Recalibration on Eval and Phase 3
    print("\n--- Evaluating Platt Recalibration Out-of-Sample ---")
    eval_preds_raw = score_all_models(eval_rows, frozen_terminal_models)
    p3_preds_raw = score_all_models(p3_rows, frozen_terminal_models)
    y_eval = [r["y_terminal"] for r in eval_rows]
    y_p3 = [r["y_terminal"] for r in p3_rows]

    recal_eval_results = {}
    recal_p3_results = {}
    for mid in methods:
        a_p = platt_mappings[mid]["intercept_a"]
        b_p = platt_mappings[mid]["slope_b"]

        p_eval_recal = [sigmoid(a_p + b_p * logit(p)) for p in eval_preds_raw[mid]]
        p_p3_recal = [sigmoid(a_p + b_p * logit(p)) for p in p3_preds_raw[mid]]

        recal_eval_results[mid] = evaluate_calibration_metrics(y_eval, p_eval_recal)
        recal_p3_results[mid] = evaluate_calibration_metrics(y_p3, p_p3_recal)

    # 8. Secondary Horizon-Bounded Targets Calibration
    print("\n--- Evaluating Secondary Horizon-Bounded Targets Calibration ---")
    horizon_calibration_results = {}
    horizon_cross_transfer_results = {}

    for h_target in ["y_imminent_fail_h1", "y_imminent_fail_h2", "y_imminent_fail_h3", "y_imminent_fail_h5"]:
        print(f"Reconstructing frozen horizon models for {h_target}...")
        h_models = reconstruct_horizon_models_on_pilot(pilot_rows, h_target)

        # Primary emphasis: early-to-mid steps (t <= 10)
        h_rows_early = [r for r in eval_rows if r["step"] <= 10]
        h_eval = run_calibration_evaluation(h_rows_early, h_models, target_col=h_target)
        horizon_calibration_results[h_target] = h_eval

        # Also evaluate the naive cross-target transfer:
        # What if terminal models are evaluated directly against horizon labels?
        y_h_early = [r[h_target] for r in h_rows_early]
        eval_preds_early = score_all_models(h_rows_early, frozen_terminal_models)
        cross_res = {}
        for mid in methods:
            cross_res[mid] = evaluate_calibration_metrics(y_h_early, eval_preds_early[mid])
        horizon_cross_transfer_results[h_target] = {
            "n_instances": len(h_rows_early),
            "prevalence": round(mean(y_h_early), 4),
            "methods": cross_res
        }

    # 9. Structure Output Dictionary
    output_json = {
        "metadata": {
            "phase": "5.9",
            "title": "Prediction Calibration Evaluation Benchmark",
            "date": "October 13, 2026",
            "evaluation_set": "Held-out Evaluation Partition (N=310 trajectories, M=3,556 prefixes, 119 tasks)",
            "generalization_benchmark": "Phase 3 Independent Baseline (N=120 trajectories, M=1,358 prefixes, 40 tasks)",
            "calibration_mapping_set": "Phase 4 Pilot Partition (N=50 trajectories, M=534 prefixes, 42 tasks)",
            "bins": 10,
            "bootstrap_replicates": BOOTSTRAP_ITERATIONS,
            "bootstrap_seed": BOOTSTRAP_SEED
        },
        "primary_benchmark_eval_310": eval_benchmark,
        "stratification_early_mid_t_le_10": eval_early,
        "stratification_late_t_gt_10": eval_late,
        "stratification_task_difficulty": diff_benchmarks,
        "generalization_benchmark_phase3_120": p3_benchmark,
        "pilot_platt_scaling_fit": platt_mappings,
        "recalibration_assessment": {
            "evaluation_set_recalibrated": recal_eval_results,
            "phase3_benchmark_recalibrated": recal_p3_results
        },
        "horizon_bounded_calibration_t_le_10": horizon_calibration_results,
        "horizon_cross_target_transfer_naive_t_le_10": horizon_cross_transfer_results
    }

    out_file = "results/phase5/phase5_9_calibration_results.json"
    with open(out_file, "w") as f:
        json.dump(output_json, f, indent=2)
    print(f"\nSaved machine-readable results to {out_file}")

    # Print Summary Table
    print("\n" + "=" * 95)
    print("PHASE 5.9 CALIBRATION BENCHMARK SUMMARY (N=310 EVALUATION TRAJECTORIES, M=3,556 PREFIXES)")
    print("=" * 95)
    print(f"{'Model':<30} | {'Brier':<8} | {'LogLoss':<8} | {'ECE':<8} | {'MCE':<8} | {'Intercept a':<12} | {'Slope b':<8}")
    print("-" * 95)
    for mid in methods:
        m = eval_benchmark["methods"][mid]
        print(f"{mid:<30} | {m['brier_score']:<8.4f} | {m['log_loss']:<8.4f} | {m['ece']:<8.4f} | {m['mce']:<8.4f} | {m['calibration_intercept_a']:<+12.4f} | {m['calibration_slope_b']:<8.4f}")
    print("=" * 95)

if __name__ == "__main__":
    main()
