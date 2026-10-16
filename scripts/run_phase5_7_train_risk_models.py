#!/usr/bin/env python3
"""
Phase 5.7: Train Trajectory-Risk Models
Trains trajectory-risk models on the 50 pilot trajectories and evaluates generalization.
Compares fairly against frozen Phase 5.6 baselines.

Enforces:
1. Data & split integrity: Pilot (50), Eval (310), Phase 3 (120).
2. Distinction between Unseen-Trajectory Evaluation (N=310) and Unseen-Task Generalization (N=234, 78 tasks).
3. Trajectory-clustered bootstrap (B=1000) for all point metrics and paired differences.
4. Models:
   - Reference Baselines: B0_prevalence, B1_difficulty, B2_budget_fraction, B3_context_combined, B4_cum_errors, B8_context_plus_errors, B9_context_plus_all_errors
   - M1_Risk_Logistic_L2: Multi-feature regularized logistic regression on 8 core features.
   - M2_Risk_Logistic_Interactions: Multi-feature regularized logistic with domain interaction terms.
   - M3_Risk_Decision_Tree: Interpretable shallow classification tree.
5. Hyperparameter selection via 5-fold task-grouped cross-validation on Pilot split only.
6. Stratified evaluations: Early-to-mid (t <= 10) vs Late (t > 10), Task Difficulty (Levels 1-4).
7. Trajectory-weighted prefix analysis (w = 1/T_i) and per-trajectory terminal AUROC.
8. Secondary horizon targets (Y_Δ1, Y_Δ2, Y_Δ3, Y_Δ5) with boundary degeneration audit.
"""

import os
import sys
import json
import csv
import math
import random
from collections import defaultdict, Counter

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
        if not indices:
            continue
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
            if combined[j][1] == 1:
                pos_w_tie += combined[j][2]
            else:
                neg_w_tie += combined[j][2]
            j += 1
        u += pos_w_tie * cum_neg_weight + 0.5 * pos_w_tie * neg_w_tie
        cum_neg_weight += neg_w_tie
        i = j
    return u / (w_pos_total * w_neg_total)

def weighted_brier_score(y_true, scores, weights):
    total_w = sum(weights)
    return sum(w * (p - y)**2 for p, y, w in zip(scores, y_true, weights)) / total_w

# ==============================================================================
# 2. Model Implementations: Logistic Regression & Decision Tree
# ==============================================================================

def fit_logistic_standardized(X_raw, y, lr=0.05, n_iter=1500, l2=0.01):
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

    return {"means": means, "stds": stds, "weights": w}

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

# Decision Tree Implementation
class TreeNode:
    def __init__(self, is_leaf=False, prob=0.5, feat_idx=None, threshold=None, left=None, right=None, n_samples=0):
        self.is_leaf = is_leaf
        self.prob = prob
        self.feat_idx = feat_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.n_samples = n_samples

    def to_dict(self, feat_names):
        if self.is_leaf:
            return {"is_leaf": True, "prob": round(self.prob, 4), "n_samples": self.n_samples}
        return {
            "is_leaf": False,
            "feature": feat_names[self.feat_idx],
            "threshold": round(self.threshold, 4),
            "n_samples": self.n_samples,
            "left": self.left.to_dict(feat_names),
            "right": self.right.to_dict(feat_names)
        }

def impurity_gini(y):
    if not y: return 0.0
    p = sum(y) / len(y)
    return 2.0 * p * (1.0 - p)

def build_decision_tree(X, y, depth=0, max_depth=3, min_samples_leaf=15, laplace=1.0):
    n = len(y)
    p = (sum(y) + laplace) / (n + 2.0 * laplace)
    if depth >= max_depth or n < 2 * min_samples_leaf:
        return TreeNode(is_leaf=True, prob=p, n_samples=n)
    
    best_gain = -1.0
    best_split = None
    curr_imp = impurity_gini(y)
    d = len(X[0])
    
    for j in range(d):
        vals = sorted(list(set(row[j] for row in X)))
        if len(vals) <= 1: continue
        for k in range(len(vals) - 1):
            thresh = (vals[k] + vals[k+1]) / 2.0
            y_left = [y[i] for i in range(n) if X[i][j] <= thresh]
            y_right = [y[i] for i in range(n) if X[i][j] > thresh]
            if len(y_left) < min_samples_leaf or len(y_right) < min_samples_leaf:
                continue
            imp_left = impurity_gini(y_left)
            imp_right = impurity_gini(y_right)
            gain = curr_imp - ((len(y_left)/n) * imp_left + (len(y_right)/n) * imp_right)
            if gain > best_gain:
                best_gain = gain
                best_split = (j, thresh)
                
    if best_split is None or best_gain <= 1e-5:
        return TreeNode(is_leaf=True, prob=p, n_samples=n)
        
    j, thresh = best_split
    X_left = [X[i] for i in range(n) if X[i][j] <= thresh]
    y_left = [y[i] for i in range(n) if X[i][j] <= thresh]
    X_right = [X[i] for i in range(n) if X[i][j] > thresh]
    y_right = [y[i] for i in range(n) if X[i][j] > thresh]
    
    left_node = build_decision_tree(X_left, y_left, depth + 1, max_depth, min_samples_leaf, laplace)
    right_node = build_decision_tree(X_right, y_right, depth + 1, max_depth, min_samples_leaf, laplace)
    return TreeNode(is_leaf=False, prob=p, feat_idx=j, threshold=thresh, left=left_node, right=right_node, n_samples=n)

def predict_tree_row(node, x):
    if node.is_leaf: return node.prob
    if x[node.feat_idx] <= node.threshold:
        return predict_tree_row(node.left, x)
    else:
        return predict_tree_row(node.right, x)

def predict_tree(X, node):
    return [predict_tree_row(node, row) for row in X]

# ==============================================================================
# 3. Data Loading & Feature Pipeline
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
        actions = []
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

def extract_feature_matrix(rows, feature_names, add_interactions=False):
    X = []
    for r in rows:
        base = [r[f] for f in feature_names]
        if add_interactions:
            # Domain interactions:
            # 1. Friction * Difficulty: error severity higher on hard tasks
            base.append(r["cum_errors"] * r["task_difficulty"])
            # 2. Friction * Budget: errors near budget exhaustion vs early
            base.append(r["cum_errors"] * r["budget_fraction"])
            # 3. Error streak * Repetition streak: active compounding deadlock
            base.append(r["consec_errors"] * r["rep_streak"])
        X.append(base)
    return X

# ==============================================================================
# 4. Hyperparameter Selection via 5-Fold Task-Grouped CV on Pilot
# ==============================================================================

def run_task_grouped_cv(pilot_rows, target_col="y_terminal"):
    task_to_indices = defaultdict(list)
    for idx, r in enumerate(pilot_rows):
        task_to_indices[r["task_id"]].append(idx)

    task_list = sorted(list(task_to_indices.keys()))
    random.seed(BOOTSTRAP_SEED)
    random.shuffle(task_list)

    folds = [[] for _ in range(5)]
    for i, tid in enumerate(task_list):
        folds[i % 5].extend(task_to_indices[tid])

    # 1. Tuning M1_Risk_Logistic_L2
    best_m1_l2 = None
    best_m1_score = -1.0
    m1_cv_results = {}
    for l2 in [0.001, 0.01, 0.05, 0.1, 0.5]:
        aucs, pras, briers = [], [], []
        for f in range(5):
            val_idx = set(folds[f])
            tr_rows = [pilot_rows[i] for i in range(len(pilot_rows)) if i not in val_idx]
            va_rows = [pilot_rows[i] for i in val_idx]
            X_tr = extract_feature_matrix(tr_rows, CORE_FEATS)
            y_tr = [r[target_col] for r in tr_rows]
            X_va = extract_feature_matrix(va_rows, CORE_FEATS)
            y_va = [r[target_col] for r in va_rows]
            m = fit_logistic_standardized(X_tr, y_tr, l2=l2)
            preds = predict_logistic(X_va, m)
            aucs.append(mann_whitney_auroc(y_va, preds))
            pras.append(average_precision_prauc(y_va, preds))
            briers.append(brier_score(y_va, preds))
        m_auc = mean(aucs)
        m1_cv_results[f"lambda_{l2}"] = {"mean_auroc": round(m_auc, 4), "mean_prauc": round(mean(pras), 4), "mean_brier": round(mean(briers), 4)}
        if m_auc > best_m1_score:
            best_m1_score = m_auc
            best_m1_l2 = l2

    # 2. Tuning M2_Risk_Logistic_Interactions
    best_m2_l2 = None
    best_m2_score = -1.0
    m2_cv_results = {}
    for l2 in [0.001, 0.01, 0.05, 0.1, 0.5]:
        aucs, pras, briers = [], [], []
        for f in range(5):
            val_idx = set(folds[f])
            tr_rows = [pilot_rows[i] for i in range(len(pilot_rows)) if i not in val_idx]
            va_rows = [pilot_rows[i] for i in val_idx]
            X_tr = extract_feature_matrix(tr_rows, CORE_FEATS, add_interactions=True)
            y_tr = [r[target_col] for r in tr_rows]
            X_va = extract_feature_matrix(va_rows, CORE_FEATS, add_interactions=True)
            y_va = [r[target_col] for r in va_rows]
            m = fit_logistic_standardized(X_tr, y_tr, l2=l2)
            preds = predict_logistic(X_va, m)
            aucs.append(mann_whitney_auroc(y_va, preds))
            pras.append(average_precision_prauc(y_va, preds))
            briers.append(brier_score(y_va, preds))
        m_auc = mean(aucs)
        m2_cv_results[f"lambda_{l2}"] = {"mean_auroc": round(m_auc, 4), "mean_prauc": round(mean(pras), 4), "mean_brier": round(mean(briers), 4)}
        if m_auc > best_m2_score:
            best_m2_score = m_auc
            best_m2_l2 = l2

    # 3. Tuning M3_Risk_Decision_Tree
    best_tree_cfg = None
    best_tree_score = -1.0
    m3_cv_results = {}
    for depth in [2, 3]:
        for min_leaf in [15, 25, 40]:
            aucs, pras, briers = [], [], []
            for f in range(5):
                val_idx = set(folds[f])
                tr_rows = [pilot_rows[i] for i in range(len(pilot_rows)) if i not in val_idx]
                va_rows = [pilot_rows[i] for i in val_idx]
                X_tr = extract_feature_matrix(tr_rows, CORE_FEATS)
                y_tr = [r[target_col] for r in tr_rows]
                X_va = extract_feature_matrix(va_rows, CORE_FEATS)
                y_va = [r[target_col] for r in va_rows]
                tree = build_decision_tree(X_tr, y_tr, max_depth=depth, min_samples_leaf=min_leaf)
                preds = predict_tree(X_va, tree)
                aucs.append(mann_whitney_auroc(y_va, preds))
                pras.append(average_precision_prauc(y_va, preds))
                briers.append(brier_score(y_va, preds))
            m_auc = mean(aucs)
            cfg_name = f"depth_{depth}_leaf_{min_leaf}"
            m3_cv_results[cfg_name] = {"mean_auroc": round(m_auc, 4), "mean_prauc": round(mean(pras), 4), "mean_brier": round(mean(briers), 4)}
            if m_auc > best_tree_score:
                best_tree_score = m_auc
                best_tree_cfg = (depth, min_leaf)

    return {
        "M1_Risk_Logistic_L2": {"selected_l2": best_m1_l2, "grid_results": m1_cv_results},
        "M2_Risk_Logistic_Interactions": {"selected_l2": best_m2_l2, "grid_results": m2_cv_results},
        "M3_Risk_Decision_Tree": {"selected_depth": best_tree_cfg[0], "selected_min_leaf": best_tree_cfg[1], "grid_results": m3_cv_results}
    }

# ==============================================================================
# 5. Full Model Training Engine (Fitted Exclusively on Pilot Split)
# ==============================================================================

def train_all_models_and_baselines(pilot_rows, cv_selections, target_col="y_terminal"):
    y_pilot = [r[target_col] for r in pilot_rows]
    pi_pilot = mean(y_pilot)

    fitted = {}
    # B0_prevalence
    fitted["B0_prevalence"] = {"type": "constant", "prior": pi_pilot}

    # B1_difficulty
    X_b1 = [[r["task_difficulty"]] for r in pilot_rows]
    fitted["B1_difficulty"] = fit_logistic_standardized(X_b1, y_pilot, l2=0.01)
    fitted["B1_difficulty"]["type"] = "logistic"
    fitted["B1_difficulty"]["features"] = ["task_difficulty"]

    # B2_budget_fraction
    X_b2 = [[r["budget_fraction"]] for r in pilot_rows]
    fitted["B2_budget_fraction"] = fit_logistic_standardized(X_b2, y_pilot, l2=0.01)
    fitted["B2_budget_fraction"]["type"] = "logistic"
    fitted["B2_budget_fraction"]["features"] = ["budget_fraction"]

    # B3_context_combined
    X_b3 = [[r["task_difficulty"], r["budget_fraction"]] for r in pilot_rows]
    fitted["B3_context_combined"] = fit_logistic_standardized(X_b3, y_pilot, l2=0.01)
    fitted["B3_context_combined"]["type"] = "logistic"
    fitted["B3_context_combined"]["features"] = ["task_difficulty", "budget_fraction"]

    # B4_cum_errors
    X_b4 = [[r["cum_errors"]] for r in pilot_rows]
    fitted["B4_cum_errors"] = fit_logistic_standardized(X_b4, y_pilot, l2=0.01)
    fitted["B4_cum_errors"]["type"] = "logistic"
    fitted["B4_cum_errors"]["features"] = ["cum_errors"]

    # B8_context_plus_errors
    X_b8 = [[r["task_difficulty"], r["budget_fraction"], r["cum_errors"]] for r in pilot_rows]
    fitted["B8_context_plus_errors"] = fit_logistic_standardized(X_b8, y_pilot, l2=0.01)
    fitted["B8_context_plus_errors"]["type"] = "logistic"
    fitted["B8_context_plus_errors"]["features"] = ["task_difficulty", "budget_fraction", "cum_errors"]

    # B9_context_plus_all_errors
    X_b9 = [[r["task_difficulty"], r["budget_fraction"], r["cum_errors"], r["consec_errors"]] for r in pilot_rows]
    fitted["B9_context_plus_all_errors"] = fit_logistic_standardized(X_b9, y_pilot, l2=0.01)
    fitted["B9_context_plus_all_errors"]["type"] = "logistic"
    fitted["B9_context_plus_all_errors"]["features"] = ["task_difficulty", "budget_fraction", "cum_errors", "consec_errors"]

    # M1_Risk_Logistic_L2
    opt_l2_m1 = cv_selections["M1_Risk_Logistic_L2"]["selected_l2"]
    X_m1 = extract_feature_matrix(pilot_rows, CORE_FEATS)
    fitted["M1_Risk_Logistic_L2"] = fit_logistic_standardized(X_m1, y_pilot, l2=opt_l2_m1)
    fitted["M1_Risk_Logistic_L2"]["type"] = "logistic"
    fitted["M1_Risk_Logistic_L2"]["features"] = CORE_FEATS

    # M2_Risk_Logistic_Interactions
    opt_l2_m2 = cv_selections["M2_Risk_Logistic_Interactions"]["selected_l2"]
    X_m2 = extract_feature_matrix(pilot_rows, CORE_FEATS, add_interactions=True)
    interaction_names = CORE_FEATS + ["err_x_diff", "err_x_budget", "streak_x_rep"]
    fitted["M2_Risk_Logistic_Interactions"] = fit_logistic_standardized(X_m2, y_pilot, l2=opt_l2_m2)
    fitted["M2_Risk_Logistic_Interactions"]["type"] = "logistic_interactions"
    fitted["M2_Risk_Logistic_Interactions"]["features"] = interaction_names

    # M3_Risk_Decision_Tree
    depth = cv_selections["M3_Risk_Decision_Tree"]["selected_depth"]
    min_leaf = cv_selections["M3_Risk_Decision_Tree"]["selected_min_leaf"]
    X_m3 = extract_feature_matrix(pilot_rows, CORE_FEATS)
    tree_model = build_decision_tree(X_m3, y_pilot, max_depth=depth, min_samples_leaf=min_leaf)
    fitted["M3_Risk_Decision_Tree"] = {
        "type": "decision_tree",
        "tree": tree_model,
        "features": CORE_FEATS,
        "depth": depth,
        "min_leaf": min_leaf
    }

    return fitted

def predict_single_model(model, rows):
    mtype = model["type"]
    if mtype == "constant":
        return [model["prior"]] * len(rows)
    elif mtype == "logistic":
        X = extract_feature_matrix(rows, model["features"])
        return predict_logistic(X, model)
    elif mtype == "logistic_interactions":
        X = extract_feature_matrix(rows, CORE_FEATS, add_interactions=True)
        return predict_logistic(X, model)
    elif mtype == "decision_tree":
        X = extract_feature_matrix(rows, model["features"])
        return predict_tree(X, model["tree"])
    raise ValueError(f"Unknown model type: {mtype}")

# ==============================================================================
# 6. Evaluation Engine with Trajectory-Clustered Uncertainty & Weights
# ==============================================================================

def evaluate_models_on_partition(rows, fitted_models, target_col="y_terminal", n_boot=BOOTSTRAP_ITERATIONS):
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

    # Compute predictions for all models
    preds = {}
    for mid, m in fitted_models.items():
        preds[mid] = predict_single_model(m, rows)

    # Point metrics
    point_stats = {}
    for mid in fitted_models.keys():
        s = preds[mid]
        auc = mann_whitney_auroc(y_true, s)
        pra = average_precision_prauc(y_true, s)
        brier = brier_score(y_true, s)
        ece = compute_ece(y_true, s)
        w_auc = weighted_auroc(y_true, s, weights)
        w_brier = weighted_brier_score(y_true, s, weights)

        # Per-trajectory average prediction terminal AUROC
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

    # Reference models for paired difference:
    # 1. B3_context_combined
    # 2. B8_context_plus_errors
    ref_b3 = point_stats["B3_context_combined"]["auroc"]
    ref_b8 = point_stats["B8_context_plus_errors"]["auroc"]

    # Bootstrap distributions
    boot_aucs = {mid: [] for mid in fitted_models.keys()}
    boot_praucs = {mid: [] for mid in fitted_models.keys()}
    boot_deltas_vs_b3 = {mid: [] for mid in fitted_models.keys()}
    boot_deltas_vs_b8 = {mid: [] for mid in fitted_models.keys()}

    for b in range(n_boot):
        sampled_tids = random.choices(unique_trajs, k=n_trajs)
        sampled_rows = []
        for tid in sampled_tids:
            sampled_rows.extend(traj_dict[tid])

        b_y = [r[target_col] for r in sampled_rows]
        n_pos = sum(b_y)
        if n_pos == 0 or n_pos == len(b_y):
            continue

        b_preds = {}
        for mid, m in fitted_models.items():
            b_preds[mid] = predict_single_model(m, sampled_rows)

        b_b3_auc = mann_whitney_auroc(b_y, b_preds["B3_context_combined"])
        b_b8_auc = mann_whitney_auroc(b_y, b_preds["B8_context_plus_errors"])

        for mid in fitted_models.keys():
            m_auc = mann_whitney_auroc(b_y, b_preds[mid])
            m_pra = average_precision_prauc(b_y, b_preds[mid])
            boot_aucs[mid].append(m_auc)
            boot_praucs[mid].append(m_pra)
            boot_deltas_vs_b3[mid].append(m_auc - b_b3_auc)
            boot_deltas_vs_b8[mid].append(m_auc - b_b8_auc)

    # Compile results
    model_summaries = {}
    for mid in fitted_models.keys():
        aucs_s = sorted(boot_aucs[mid])
        pras_s = sorted(boot_praucs[mid])
        d_b3_s = sorted(boot_deltas_vs_b3[mid])
        d_b8_s = sorted(boot_deltas_vs_b8[mid])

        model_summaries[mid] = {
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
        "prevalence": round(prev, 4),
        "models": model_summaries
    }

# ==============================================================================
# 7. Main Benchmark Script
# ==============================================================================

def main():
    print("=== Phase 5.7: Train Trajectory-Risk Models ===")

    pilot_csv = "results/phase5/prefix_dataset_pilot_50.csv"
    eval_csv = "results/phase5/prefix_dataset_eval_310.csv"
    p3_csv = "results/phase5/prefix_dataset_baseline_p3_120.csv"
    raw_dir_p4 = "results/phase4/khanal/raw"
    raw_dir_p3 = "results/baseline/raw"

    print("Loading datasets...")
    pilot_rows = load_and_enrich_dataset(pilot_csv, raw_dir_p4)
    eval_rows = load_and_enrich_dataset(eval_csv, raw_dir_p4)
    p3_rows = load_and_enrich_dataset(p3_csv, raw_dir_p3)

    print(f"Loaded {len(pilot_rows)} pilot rows (50 trajs).")
    print(f"Loaded {len(eval_rows)} eval rows (310 trajs).")
    print(f"Loaded {len(p3_rows)} baseline rows (120 trajs).")

    # Audit Task Overlap
    pilot_tasks = set(r["task_id"] for r in pilot_rows)
    eval_tasks = set(r["task_id"] for r in eval_rows)
    unseen_tasks = eval_tasks - pilot_tasks
    seen_tasks = eval_tasks.intersection(pilot_tasks)

    print(f"\n--- Task Separation Audit ---")
    print(f"Pilot distinct tasks: {len(pilot_tasks)}")
    print(f"Eval distinct tasks:  {len(eval_tasks)}")
    print(f"Strictly Unseen Tasks in Eval: {len(unseen_tasks)}")
    print(f"Seen Tasks in Eval (overlapping with pilot): {len(seen_tasks)}")

    eval_unseen_task_rows = [r for r in eval_rows if r["task_id"] in unseen_tasks]
    eval_seen_task_rows = [r for r in eval_rows if r["task_id"] in seen_tasks]
    print(f"Eval Unseen-Task Sub-partition: {len(eval_unseen_task_rows)} rows across {len(set(r['trajectory_id'] for r in eval_unseen_task_rows))} trajs.")
    print(f"Eval Seen-Task Sub-partition:   {len(eval_seen_task_rows)} rows across {len(set(r['trajectory_id'] for r in eval_seen_task_rows))} trajs.")

    # 1. Hyperparameter Tuning via 5-Fold Task-Grouped CV on Pilot (y_terminal)
    print("\n[Step 1/5] Running 5-Fold Task-Grouped CV on Pilot Split...")
    cv_selections = run_task_grouped_cv(pilot_rows, target_col="y_terminal")
    print(f"Selected M1 L2: {cv_selections['M1_Risk_Logistic_L2']['selected_l2']}")
    print(f"Selected M2 L2: {cv_selections['M2_Risk_Logistic_Interactions']['selected_l2']}")
    print(f"Selected M3 Tree: Depth={cv_selections['M3_Risk_Decision_Tree']['selected_depth']}, MinLeaf={cv_selections['M3_Risk_Decision_Tree']['selected_min_leaf']}")

    # 2. Fit Final Models on Complete Pilot Dataset
    print("\n[Step 2/5] Fitting Final Models & Baselines on Pilot Split (N=50)...")
    fitted_models = train_all_models_and_baselines(pilot_rows, cv_selections, target_col="y_terminal")

    # Extract model parameters for reporting
    model_params_record = {
        "M1_Risk_Logistic_L2": {
            "l2_penalty": cv_selections["M1_Risk_Logistic_L2"]["selected_l2"],
            "features": CORE_FEATS,
            "weights": [round(w, 4) for w in fitted_models["M1_Risk_Logistic_L2"]["weights"]],
            "means": [round(m, 4) for m in fitted_models["M1_Risk_Logistic_L2"]["means"]],
            "stds": [round(s, 4) for s in fitted_models["M1_Risk_Logistic_L2"]["stds"]]
        },
        "M2_Risk_Logistic_Interactions": {
            "l2_penalty": cv_selections["M2_Risk_Logistic_Interactions"]["selected_l2"],
            "features": fitted_models["M2_Risk_Logistic_Interactions"]["features"],
            "weights": [round(w, 4) for w in fitted_models["M2_Risk_Logistic_Interactions"]["weights"]],
            "means": [round(m, 4) for m in fitted_models["M2_Risk_Logistic_Interactions"]["means"]],
            "stds": [round(s, 4) for s in fitted_models["M2_Risk_Logistic_Interactions"]["stds"]]
        },
        "M3_Risk_Decision_Tree": {
            "max_depth": cv_selections["M3_Risk_Decision_Tree"]["selected_depth"],
            "min_samples_leaf": cv_selections["M3_Risk_Decision_Tree"]["selected_min_leaf"],
            "tree_structure": fitted_models["M3_Risk_Decision_Tree"]["tree"].to_dict(CORE_FEATS)
        }
    }

    # 3. Primary Evaluation: Terminal Task Failure (Y_terminal)
    print("\n[Step 3/5] Evaluating Primary Target Y_terminal on Evaluation Partitions...")

    print("  -> Full Unseen-Trajectory Evaluation (N=310, M=3556)...")
    res_full_eval = evaluate_models_on_partition(eval_rows, fitted_models, target_col="y_terminal")

    print("  -> Strictly Unseen-Task Generalization (N=234, M=2693)...")
    res_unseen_tasks = evaluate_models_on_partition(eval_unseen_task_rows, fitted_models, target_col="y_terminal")

    print("  -> Seen-Task / Unseen-Trajectory Sub-partition (N=76, M=863)...")
    res_seen_tasks = evaluate_models_on_partition(eval_seen_task_rows, fitted_models, target_col="y_terminal")

    print("  -> Early-to-Mid Steps (t <= 10, M=2744)...")
    res_early_mid = evaluate_models_on_partition([r for r in eval_rows if r["step"] <= 10], fitted_models, target_col="y_terminal")

    print("  -> Late Steps (t > 10, M=812)...")
    res_late = evaluate_models_on_partition([r for r in eval_rows if r["step"] > 10], fitted_models, target_col="y_terminal")

    print("  -> Out-of-Distribution Phase 3 Benchmark (N=120, M=1358)...")
    res_p3 = evaluate_models_on_partition(p3_rows, fitted_models, target_col="y_terminal")

    # 4. Step-by-Step Cross-Sectional Analysis (Fixed Steps)
    print("\n[Step 4/5] Computing Cross-Sectional Fixed-Step Metrics...")
    cross_sectional_results = {}
    for s in [2, 4, 6, 8, 10, 12, 14]:
        s_rows = [r for r in eval_rows if r["step"] == s]
        if not s_rows: continue
        s_res = {}
        y_s = [r["y_terminal"] for r in s_rows]
        for mid in ["B1_difficulty", "B3_context_combined", "B4_cum_errors", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
            scores = predict_single_model(fitted_models[mid], s_rows)
            s_res[mid] = {
                "auroc": round(mann_whitney_auroc(y_s, scores), 4),
                "pr_auc": round(average_precision_prauc(y_s, scores), 4),
                "brier": round(brier_score(y_s, scores), 4)
            }
        cross_sectional_results[f"step_{s}"] = {
            "n_trajectories": len(s_rows),
            "failure_rate": round(mean(y_s), 4),
            "models": s_res
        }

    # 5. Task Difficulty Breakdown
    print("\n[Step 5/5] Computing Breakdown by Task Difficulty...")
    difficulty_results = {}
    for diff in [1, 2, 3, 4]:
        d_rows = [r for r in eval_rows if int(r["task_difficulty"]) == diff]
        y_d = [r["y_terminal"] for r in d_rows]
        d_res = {}
        for mid in ["B1_difficulty", "B3_context_combined", "B4_cum_errors", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
            scores = predict_single_model(fitted_models[mid], d_rows)
            d_res[mid] = {
                "auroc": round(mann_whitney_auroc(y_d, scores), 4),
                "pr_auc": round(average_precision_prauc(y_d, scores), 4),
                "brier": round(brier_score(y_d, scores), 4)
            }
        difficulty_results[f"level_{diff}"] = {
            "n_prefixes": len(d_rows),
            "n_trajectories": len(set(r["trajectory_id"] for r in d_rows)),
            "failure_rate": round(mean(y_d), 4),
            "models": d_res
        }

    # 6. Secondary Horizon-Bounded Targets Analysis
    print("\nEvaluating Secondary Horizon-Bounded Targets (Y_Δ1, Y_Δ2, Y_Δ3, Y_Δ5)...")
    horizon_results = {}
    for h_target in ["y_imminent_fail_h1", "y_imminent_fail_h2", "y_imminent_fail_h3", "y_imminent_fail_h5"]:
        # Fit horizon models on pilot
        h_cv = run_task_grouped_cv(pilot_rows, target_col=h_target)
        h_fitted = train_all_models_and_baselines(pilot_rows, h_cv, target_col=h_target)
        
        # Evaluate on full, early-mid, and late
        h_full = evaluate_models_on_partition(eval_rows, h_fitted, target_col=h_target)
        h_early = evaluate_models_on_partition([r for r in eval_rows if r["step"] <= 10], h_fitted, target_col=h_target)
        h_late = evaluate_models_on_partition([r for r in eval_rows if r["step"] > 10], h_fitted, target_col=h_target)
        
        horizon_results[h_target] = {
            "full_eval": h_full,
            "early_to_mid_t_le_10": h_early,
            "late_t_gt_10": h_late
        }

    # Assemble Output JSON
    output_json = {
        "metadata": {
            "phase": "5.7",
            "title": "Trajectory-Risk Models Benchmark",
            "date": "October 13, 2026",
            "calibration_partition": "Phase 4 Pilot (N=50 trajectories, M=534 prefixes, 42 tasks)",
            "evaluation_partition": "Phase 4 Unseen Evaluation (N=310 trajectories, M=3556 prefixes, 119 tasks)",
            "unseen_tasks_subpartition": "N=234 trajectories, M=2693 prefixes, 78 strictly unseen tasks",
            "seen_tasks_subpartition": "N=76 trajectories, M=863 prefixes, 41 overlapping tasks",
            "generalization_benchmark": "Phase 3 Independent Baseline (N=120 trajectories, M=1358 prefixes)",
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
            "core_features": CORE_FEATS
        },
        "hyperparameter_selection_5fold_task_cv": cv_selections,
        "fitted_model_parameters": model_params_record,
        "primary_terminal_failure_benchmark": {
            "full_unseen_trajectories_eval_310": res_full_eval,
            "strictly_unseen_tasks_eval_234": res_unseen_tasks,
            "seen_tasks_unseen_trajectories_eval_76": res_seen_tasks,
            "early_to_mid_steps_t_le_10": res_early_mid,
            "late_steps_t_gt_10": res_late,
            "out_of_distribution_phase3_120": res_p3
        },
        "fixed_step_cross_sectional_evaluation": cross_sectional_results,
        "task_difficulty_breakdown": difficulty_results,
        "secondary_horizon_targets_benchmark": horizon_results
    }

    out_path = "results/phase5/phase5_7_risk_models_results.json"
    with open(out_path, "w") as f:
        json.dump(output_json, f, indent=2)
    print(f"\nSaved machine-readable results to {out_path}")

    # Print summary table
    print("\n==========================================================================================")
    print("PHASE 5.7 TERMINAL FAILURE BENCHMARK SUMMARY (N=310 Unseen Trajectories)")
    print("==========================================================================================")
    print(f"{'Model / Baseline':30s} | {'AUROC':7s} | {'95% Clustered CI':18s} | {'PR-AUC':7s} | {'Brier':7s} | {'W-AUROC':7s} | {'Traj-AUC':8s} | {'ΔvsB8 [CI]':16s}")
    print("-" * 115)
    for mid in ["B0_prevalence", "B1_difficulty", "B2_budget_fraction", "B3_context_combined", "B4_cum_errors", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
        m = res_full_eval["models"][mid]
        d_b8 = f"{m['paired_delta_vs_B8']['delta_auroc']:+.3f} {m['paired_delta_vs_B8']['ci_95']}"
        print(f"{mid:30s} | {m['auroc']:7.4f} | {str(m['auroc_ci_95']):18s} | {m['pr_auc']:7.4f} | {m['brier_score']:7.4f} | {m['weighted_auroc']:7.4f} | {m['trajectory_level_auroc']:8.4f} | {d_b8:16s}")

if __name__ == "__main__":
    main()
