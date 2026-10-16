#!/usr/bin/env python3
"""
Test 5-Fold Task-Grouped Cross-Validation on Pilot for Phase 5.7 Models
"""

import json
import csv
import math
import os
import random
from collections import defaultdict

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

def auroc(y_true, scores):
    n1 = sum(y_true)
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0: return 0.5
    ranks = rank_vector(scores)
    sum_rank_pos = sum(ranks[idx] for idx, y in enumerate(y_true) if y == 1)
    u = sum_rank_pos - (n1 * (n1 + 1)) / 2.0
    return u / (n1 * n0)

def prauc(y_true, scores):
    n1 = sum(y_true)
    if n1 == 0: return 0.0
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

# Logistic regression with standardization
def fit_logistic(X_raw, y, lr=0.05, n_iter=1500, l2=0.01):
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

# Decision Tree
class TreeNode:
    def __init__(self, is_leaf=False, prob=0.5, feat_idx=None, threshold=None, left=None, right=None, n_samples=0):
        self.is_leaf = is_leaf
        self.prob = prob
        self.feat_idx = feat_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.n_samples = n_samples

def impurity_gini(y):
    if not y: return 0.0
    p = sum(y) / len(y)
    return 2.0 * p * (1.0 - p)

def build_tree(X, y, depth=0, max_depth=3, min_samples_leaf=20, laplace=1.0):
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
    
    left_node = build_tree(X_left, y_left, depth + 1, max_depth, min_samples_leaf, laplace)
    right_node = build_tree(X_right, y_right, depth + 1, max_depth, min_samples_leaf, laplace)
    return TreeNode(is_leaf=False, prob=p, feat_idx=j, threshold=thresh, left=left_node, right=right_node, n_samples=n)

def predict_tree_row(node, x):
    if node.is_leaf: return node.prob
    if x[node.feat_idx] <= node.threshold:
        return predict_tree_row(node.left, x)
    else:
        return predict_tree_row(node.right, x)

def predict_tree(X, node):
    return [predict_tree_row(node, row) for row in X]

# Load and enrich pilot data
with open("results/phase5/prefix_dataset_pilot_50.csv", "r") as f:
    pilot_rows = list(csv.DictReader(f))

# Enrich pilot rows with tokens & consec_errors
pilot_enriched = []
for r in pilot_rows:
    tid = r["trajectory_id"]
    raw_path = f"results/phase4/khanal/raw/{tid}.json"
    consec_err = 0
    in_tok = 0
    unique_tools = set()
    step_idx = int(r["step"])
    if os.path.exists(raw_path):
        with open(raw_path, "r") as f:
            raw_steps = json.load(f).get("steps", [])
        for s in raw_steps[:step_idx]:
            if s.get("error") is not None: consec_err += 1
            else: consec_err = 0
            tname = s.get("tool_name", "none")
            unique_tools.add(tname)
        if step_idx <= len(raw_steps):
            tok = raw_steps[step_idx - 1].get("tokens", {})
            in_tok = tok.get("input", 0) if isinstance(tok, dict) else 0

    pilot_enriched.append({
        "trajectory_id": tid,
        "task_id": r["task_id"],
        "step": step_idx,
        "task_difficulty": float(r["task_difficulty"]),
        "budget_fraction": float(r["budget_fraction"]),
        "cum_errors": float(r["cum_errors"]),
        "consec_errors": float(consec_err),
        "rep_streak": float(r["rep_streak"]),
        "tool_entropy_nats": float(r["tool_entropy_nats"]),
        "unique_tools_count": float(len(unique_tools) if unique_tools else 2),
        "input_tokens": float(in_tok),
        "y_terminal": int(r["y_terminal"]),
        "y_imminent_fail_h3": int(r["y_imminent_fail_h3"])
    })

print(f"Enriched {len(pilot_enriched)} pilot rows.")

# Group by task
task_to_indices = defaultdict(list)
for idx, r in enumerate(pilot_enriched):
    task_to_indices[r["task_id"]].append(idx)

task_list = sorted(list(task_to_indices.keys()))
random.seed(4242)
random.shuffle(task_list)

folds = [[] for _ in range(5)]
for i, tid in enumerate(task_list):
    folds[i % 5].extend(task_to_indices[tid])

core_feats = [
    "task_difficulty", "budget_fraction", "cum_errors", "consec_errors",
    "rep_streak", "tool_entropy_nats", "unique_tools_count", "input_tokens"
]

def get_X_matrix(rows, feats, add_interactions=False):
    X = []
    for r in rows:
        base = [r[f] for f in feats]
        if add_interactions:
            # Add key interaction terms: cum_errors * task_diff, cum_errors * budget, consec_errors * rep_streak
            base.append(r["cum_errors"] * r["task_difficulty"])
            base.append(r["cum_errors"] * r["budget_fraction"])
            base.append(r["consec_errors"] * r["rep_streak"])
        X.append(base)
    return X

# Evaluate 5-fold CV for different hyperparams
print("\n--- 5-Fold Task-Grouped CV on Pilot (y_terminal) ---")

# 1. Logistic Core with different L2 penalties
for l2 in [0.001, 0.01, 0.05, 0.1, 0.5]:
    cv_aucs = []
    cv_pras = []
    cv_briers = []
    for f in range(5):
        val_idx = set(folds[f])
        train_idx = [i for i in range(len(pilot_enriched)) if i not in val_idx]
        train_rows = [pilot_enriched[i] for i in train_idx]
        val_rows = [pilot_enriched[i] for i in val_idx]
        
        X_tr = get_X_matrix(train_rows, core_feats)
        y_tr = [r["y_terminal"] for r in train_rows]
        X_va = get_X_matrix(val_rows, core_feats)
        y_va = [r["y_terminal"] for r in val_rows]
        
        m = fit_logistic(X_tr, y_tr, l2=l2)
        preds = predict_logistic(X_va, m)
        cv_aucs.append(auroc(y_va, preds))
        cv_pras.append(prauc(y_va, preds))
        cv_briers.append(brier_score(y_va, preds))
        
    print(f"M1_Logistic_L2 (lambda={l2:5.3f}): Mean CV AUROC={mean(cv_aucs):.4f}, PR-AUC={mean(cv_pras):.4f}, Brier={mean(cv_briers):.4f}")

# 2. Logistic with Interactions
for l2 in [0.001, 0.01, 0.05, 0.1, 0.5]:
    cv_aucs = []
    cv_pras = []
    cv_briers = []
    for f in range(5):
        val_idx = set(folds[f])
        train_idx = [i for i in range(len(pilot_enriched)) if i not in val_idx]
        train_rows = [pilot_enriched[i] for i in train_idx]
        val_rows = [pilot_enriched[i] for i in val_idx]
        
        X_tr = get_X_matrix(train_rows, core_feats, add_interactions=True)
        y_tr = [r["y_terminal"] for r in train_rows]
        X_va = get_X_matrix(val_rows, core_feats, add_interactions=True)
        y_va = [r["y_terminal"] for r in val_rows]
        
        m = fit_logistic(X_tr, y_tr, l2=l2)
        preds = predict_logistic(X_va, m)
        cv_aucs.append(auroc(y_va, preds))
        cv_pras.append(prauc(y_va, preds))
        cv_briers.append(brier_score(y_va, preds))
        
    print(f"M2_Logistic_Interactions (lambda={l2:5.3f}): Mean CV AUROC={mean(cv_aucs):.4f}, PR-AUC={mean(cv_pras):.4f}, Brier={mean(cv_briers):.4f}")

# 3. Decision Tree with depths and min_samples_leaf
for depth in [2, 3]:
    for min_leaf in [15, 25, 40]:
        cv_aucs = []
        cv_pras = []
        cv_briers = []
        for f in range(5):
            val_idx = set(folds[f])
            train_idx = [i for i in range(len(pilot_enriched)) if i not in val_idx]
            train_rows = [pilot_enriched[i] for i in train_idx]
            val_rows = [pilot_enriched[i] for i in val_idx]
            
            X_tr = get_X_matrix(train_rows, core_feats)
            y_tr = [r["y_terminal"] for r in train_rows]
            X_va = get_X_matrix(val_rows, core_feats)
            y_va = [r["y_terminal"] for r in val_rows]
            
            tree = build_tree(X_tr, y_tr, max_depth=depth, min_samples_leaf=min_leaf)
            preds = predict_tree(X_va, tree)
            cv_aucs.append(auroc(y_va, preds))
            cv_pras.append(prauc(y_va, preds))
            cv_briers.append(brier_score(y_va, preds))
            
        print(f"M3_Decision_Tree (depth={depth}, min_leaf={min_leaf:2d}): Mean CV AUROC={mean(cv_aucs):.4f}, PR-AUC={mean(cv_pras):.4f}, Brier={mean(cv_briers):.4f}")
