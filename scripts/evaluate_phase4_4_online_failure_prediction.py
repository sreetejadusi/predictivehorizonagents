#!/usr/bin/env python3
"""
Phase 4.4: Observable Prefix Failure Monitor Benchmark
Methodological Adaptation of Online Failure Prediction

Strictly enforces:
1. Causal prefix features: zero future actions, terminal outcomes, or evaluator states.
2. 50 pilot trajectories (seed 4242) for calibration; 310 disjoint trajectories for evaluation.
3. Zero test tuning: all weights, thresholds, and normalizations frozen on pilot split.
4. Pure deterministic standard library implementation (no unpinned external dependencies).
"""

import json
import glob
import os
import csv
import math
from collections import Counter

# ==============================================================================
# 1. Feature Extraction (Strictly Causal)
# ==============================================================================

def compute_step_features(steps_prefix, window_size=5):
    """
    Computes observable features for a prefix tau_{1:t}.
    steps_prefix is a list of step dicts from step 1 to step t.
    """
    t = len(steps_prefix)
    
    # 1. Cumulative tool errors
    cum_errors = 0
    for s in steps_prefix:
        if s.get("error") is not None:
            cum_errors += 1
            
    # 2. Action repetition
    # An action is uniquely identified by tool_name and stringified sorted kwargs
    action_signatures = []
    for s in steps_prefix:
        act = s.get("agent_action") or {}
        name = act.get("name", "unknown")
        kwargs = json.dumps(act.get("kwargs", {}), sort_keys=True)
        action_signatures.append((name, kwargs))
        
    cum_action_repeats = 0
    seen_actions = set()
    for act_sig in action_signatures:
        if act_sig in seen_actions:
            cum_action_repeats += 1
        else:
            seen_actions.add(act_sig)
            
    # Consecutive repeat streak ending at step t
    current_sig = action_signatures[-1] if action_signatures else None
    consec_streak = 0
    for act_sig in reversed(action_signatures):
        if act_sig == current_sig:
            consec_streak += 1
        else:
            break
            
    # 3. Tool-call entropy
    tool_names = [s.get("agent_action", {}).get("name", "unknown") for s in steps_prefix]
    
    # Sliding window entropy (w=5) in nats
    start_w = max(0, t - window_size)
    window_tools = tool_names[start_w:t]
    w_counts = Counter(window_tools)
    w_len = len(window_tools)
    h_window = 0.0
    for cnt in w_counts.values():
        p = cnt / w_len
        if p > 0:
            h_window -= p * math.log(p)
            
    # Cumulative tool entropy in nats
    cum_counts = Counter(tool_names)
    h_cum = 0.0
    for cnt in cum_counts.values():
        p = cnt / t
        if p > 0:
            h_cum -= p * math.log(p)
            
    # 4. Step budget consumption
    budget_frac = t / 15.0
    
    return {
        "step": t,
        "cum_errors": float(cum_errors),
        "cum_repeats": float(cum_action_repeats),
        "consec_repeats": float(consec_streak),
        "entropy_window": float(h_window),
        "entropy_cum": float(h_cum),
        "budget_consumption": float(budget_frac),
        "error_rate": float(cum_errors / t)
    }

# ==============================================================================
# 2. Pure-Python Statistical & Optimization Utilities
# ==============================================================================

def sigmoid(z):
    if z >= 30.0:
        return 1.0
    elif z <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))

def fit_logistic_regression(X, y, l2_reg=0.01, lr=0.1, n_iter=1000):
    """
    Fits logistic regression with L2 regularization using gradient descent.
    X: list of lists (N x D)
    y: list of ints (N) in {0, 1}
    Returns weights w (length D+1, where w[0] is bias).
    """
    n_samples = len(X)
    n_features = len(X[0])
    w = [0.0] * (n_features + 1)
    
    for it in range(n_iter):
        grad = [0.0] * (n_features + 1)
        for i in range(n_samples):
            xi = [1.0] + X[i]
            z = sum(w[j] * xi[j] for j in range(len(w)))
            pred = sigmoid(z)
            err = pred - y[i]
            for j in range(len(w)):
                grad[j] += err * xi[j]
                
        # Average gradient and add L2 penalty (exclude bias)
        grad[0] = grad[0] / n_samples
        for j in range(1, len(w)):
            grad[j] = (grad[j] / n_samples) + (l2_reg * w[j])
            
        # Update
        for j in range(len(w)):
            w[j] -= lr * grad[j]
            
    return w

def predict_proba(X, w):
    probas = []
    for x in X:
        xi = [1.0] + x
        z = sum(w[j] * xi[j] for j in range(len(w)))
        probas.append(sigmoid(z))
    return probas

def mann_whitney_auc(y_true, scores):
    """Area Under the ROC Curve via Mann-Whitney U statistic."""
    n1 = sum(y_true)
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return None
    indexed = sorted(enumerate(scores), key=lambda x: x[1])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(scores):
        j = i
        while j < len(scores) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    sum_rank_pos = sum(ranks[idx] for idx, y in enumerate(y_true) if y == 1)
    u = sum_rank_pos - (n1 * (n1 + 1)) / 2.0
    return u / (n1 * n0)

def pr_auc(y_true, scores):
    """Area Under the Precision-Recall curve (Average Precision)."""
    n1 = sum(y_true)
    if n1 == 0:
        return None
    combined = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    precisions = []
    recalls = [0.0]
    
    # Calculate precision at each step where recall changes
    ap = 0.0
    prev_recall = 0.0
    for i, (score, label) in enumerate(combined):
        if label == 1:
            tp += 1
        else:
            fp += 1
        cur_prec = tp / (tp + fp)
        cur_recall = tp / n1
        if cur_recall > prev_recall:
            ap += cur_prec * (cur_recall - prev_recall)
            prev_recall = cur_recall
            
    return ap

def compute_confusion_matrix(y_true, y_pred):
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    
    prec = tp / (tp + fp) if (tp + fp) > 0 else None
    rec = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
    acc = (tp + tn) / len(y_true) if len(y_true) > 0 else None
    fpr = fp / (fp + tn) if (fp + tn) > 0 else None
    spec = tn / (tn + fp) if (tn + fp) > 0 else None
    
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": prec, "recall": rec, "f1": f1,
        "accuracy": acc, "fpr": fpr, "specificity": spec
    }

def wilson_ci(k, n, z=1.95996):
    """Wilson score 95% confidence interval for proportion k/n."""
    if n == 0:
        return (None, None)
    p_hat = k / n
    denom = 1 + (z**2) / n
    center = (p_hat + (z**2) / (2 * n)) / denom
    margin = (z / denom) * math.sqrt((p_hat * (1 - p_hat) / n) + ((z**2) / (4 * n**2)))
    return (max(0.0, center - margin), min(1.0, center + margin))

def hanley_mcneil_ci(auc, n1, n0, z=1.95996):
    """Hanley-McNeil standard error and 95% confidence interval for AUROC."""
    if auc is None or n1 <= 1 or n0 <= 1:
        return (None, None, None)
    q1 = auc / (2.0 - auc)
    q2 = (2.0 * (auc ** 2)) / (1.0 + auc)
    term1 = auc * (1.0 - auc)
    term2 = (n1 - 1) * (q1 - (auc ** 2))
    term3 = (n0 - 1) * (q2 - (auc ** 2))
    var_auc = (term1 + term2 + term3) / (n1 * n0)
    if var_auc <= 0:
        se = 0.0
    else:
        se = math.sqrt(var_auc)
    return (se, max(0.0, auc - z * se), min(1.0, auc + z * se))

# ==============================================================================
# 3. Main Benchmark Engine
# ==============================================================================

def main():
    print("=== Phase 4.4: Observable Prefix Failure Monitor Benchmark ===")
    
    # 1. Load pilot IDs
    pilot_ids = set()
    with open("results/phase4/mop_pilot_labels.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pilot_ids.add(row["trajectory_id"])
    if len(pilot_ids) != 50:
        raise ValueError(f"Expected exactly 50 pilot IDs, found {len(pilot_ids)}")
        
    # 2. Load all 360 Phase 4 trajectories
    raw_files = sorted(glob.glob("results/phase4/khanal/raw/*.json"))
    if len(raw_files) != 360:
        raise ValueError(f"Expected 360 raw trajectories, found {len(raw_files)}")
        
    calib_trajs = []
    eval_trajs = []
    
    for fpath in raw_files:
        with open(fpath, "r") as f:
            d = json.load(f)
        meta = d["metadata"]
        tid = meta["trajectory_id"]
        is_fail = not meta["success"]
        task_id = meta["task"]["task_id"]
        difficulty = meta["task"]["difficulty"]
        steps = d.get("steps", [])
        
        # Precompute step-by-step observable prefix features
        prefix_features = []
        for t in range(1, len(steps) + 1):
            prefix_features.append(compute_step_features(steps[:t]))
            
        record = {
            "trajectory_id": tid,
            "task_id": task_id,
            "difficulty": difficulty,
            "success": meta["success"],
            "is_failure": is_fail,
            "total_steps": len(steps),
            "prefix_features": prefix_features
        }
        
        if tid in pilot_ids:
            calib_trajs.append(record)
        else:
            eval_trajs.append(record)
            
    print(f"Calibration trajectories (pilot): {len(calib_trajs)}")
    print(f"Evaluation trajectories (unseen): {len(eval_trajs)}")
    if len(calib_trajs) != 50 or len(eval_trajs) != 310:
        raise ValueError("Partition mismatch: expected 50 calib and 310 eval.")
        
    # Class balance verification
    calib_fails = sum(1 for tr in calib_trajs if tr["is_failure"])
    eval_fails = sum(1 for tr in eval_trajs if tr["is_failure"])
    print(f"Pilot split: {calib_fails}/50 failures ({calib_fails/50*100:.1f}%)")
    print(f"Eval split:  {eval_fails}/310 failures ({eval_fails/310*100:.1f}%)")
    
    # ==============================================================================
    # 4. Calibration on 50 Pilot Trajectories Only
    # ==============================================================================
    print("\n--- Fitting Parameters on 50 Pilot Trajectories ---")
    
    # Feature columns: [cum_errors, cum_repeats, entropy_window, budget_consumption]
    feat_names = ["cum_errors", "cum_repeats", "entropy_window", "budget_consumption"]
    
    # Gather training instances from pilot trajectories (all prefix steps)
    train_X_raw = []
    train_y = []
    for tr in calib_trajs:
        y = 1 if tr["is_failure"] else 0
        for pf in tr["prefix_features"]:
            train_X_raw.append([pf[fn] for fn in feat_names])
            train_y.append(y)
            
    # Compute standardization stats strictly on calibration set
    n_feat = len(feat_names)
    means = [0.0] * n_feat
    stds = [0.0] * n_feat
    n_train = len(train_X_raw)
    
    for row in train_X_raw:
        for j in range(n_feat):
            means[j] += row[j]
    means = [m / n_train for m in means]
    
    for row in train_X_raw:
        for j in range(n_feat):
            stds[j] += (row[j] - means[j]) ** 2
    stds = [math.sqrt(s / (n_train - 1)) if s > 0 else 1.0 for s in stds]
    # Guard against zero std
    stds = [s if s > 1e-6 else 1.0 for s in stds]
    
    train_X_std = []
    for row in train_X_raw:
        train_X_std.append([(row[j] - means[j]) / stds[j] for j in range(n_feat)])
        
    # Fit logistic regression weights
    weights = fit_logistic_regression(train_X_std, train_y, l2_reg=0.05, lr=0.05, n_iter=1500)
    print("Fitted weights (intercept, cum_errors, cum_repeats, entropy_window, budget_consumption):")
    print([round(w, 4) for w in weights])
    
    # Calibrate decision threshold theta* on pilot trajectories via trajectory-level hazard monitoring
    best_theta = 0.5
    best_f1 = -1.0
    threshold_grid = [i / 100.0 for i in range(10, 91, 2)]
    
    for cand_theta in threshold_grid:
        preds = []
        gts = []
        for tr in calib_trajs:
            gt = 1 if tr["is_failure"] else 0
            # Online monitor: triggers alarm if any prefix step p_hat >= cand_theta
            alarmed = False
            for pf in tr["prefix_features"]:
                raw_x = [pf[fn] for fn in feat_names]
                std_x = [(raw_x[j] - means[j]) / stds[j] for j in range(n_feat)]
                prob = sigmoid(weights[0] + sum(weights[j+1] * std_x[j] for j in range(n_feat)))
                if prob >= cand_theta:
                    alarmed = True
                    break
            preds.append(1 if alarmed else 0)
            gts.append(gt)
            
        cm = compute_confusion_matrix(gts, preds)
        cur_f1 = cm["f1"] if cm["f1"] is not None else 0.0
        if cur_f1 > best_f1:
            best_f1 = cur_f1
            best_theta = cand_theta
            
    print(f"Optimal pilot decision threshold: theta* = {best_theta:.2f} (Pilot F1 = {best_f1:.4f})")
    
    # Calibrate Baseline single-feature thresholds on pilot set
    # Baseline 2: Budget consumption threshold
    best_theta_budget = 0.5
    best_f1_budget = -1.0
    for cand_t in range(1, 16):
        budget_cand = cand_t / 15.0
        preds = [1 if (tr["total_steps"] >= cand_t) else 0 for tr in calib_trajs]
        gts = [1 if tr["is_failure"] else 0 for tr in calib_trajs]
        cm = compute_confusion_matrix(gts, preds)
        if cm["f1"] is not None and cm["f1"] > best_f1_budget:
            best_f1_budget = cm["f1"]
            best_theta_budget = budget_cand
            best_step_budget = cand_t
            
    # Baseline 3: Cumulative error threshold (alarm if errors >= k)
    best_theta_err = 1
    best_f1_err = -1.0
    for cand_err in range(1, 10):
        preds = []
        gts = [1 if tr["is_failure"] else 0 for tr in calib_trajs]
        for tr in calib_trajs:
            alarmed = any(pf["cum_errors"] >= cand_err for pf in tr["prefix_features"])
            preds.append(1 if alarmed else 0)
        cm = compute_confusion_matrix(gts, preds)
        if cm["f1"] is not None and cm["f1"] > best_f1_err:
            best_f1_err = cm["f1"]
            best_theta_err = cand_err
            
    # Baseline 4: Cumulative repetition threshold (alarm if repeats >= k)
    best_theta_rep = 1
    best_f1_rep = -1.0
    for cand_rep in range(1, 10):
        preds = []
        gts = [1 if tr["is_failure"] else 0 for tr in calib_trajs]
        for tr in calib_trajs:
            alarmed = any(pf["cum_repeats"] >= cand_rep for pf in tr["prefix_features"])
            preds.append(1 if alarmed else 0)
        cm = compute_confusion_matrix(gts, preds)
        if cm["f1"] is not None and cm["f1"] > best_f1_rep:
            best_f1_rep = cm["f1"]
            best_theta_rep = cand_rep

    # Baseline 5: Phase 4.3 MOP Detector (theta_H=0.5, delta=0.2)
    # Check pilot performance
    mop_theta_h = 0.5
    mop_delta = 0.2

    calibration_package = {
        "features": feat_names,
        "standardization": {"means": means, "stds": stds},
        "weights": weights,
        "selected_theta": best_theta,
        "pilot_f1": best_f1,
        "baselines_calibrated": {
            "budget_threshold": best_theta_budget,
            "budget_step_trigger": best_step_budget,
            "error_threshold": best_theta_err,
            "repeat_threshold": best_theta_rep,
            "mop_theta_h": mop_theta_h,
            "mop_delta": mop_delta
        }
    }
    
    # ==============================================================================
    # 5. Out-of-Sample Evaluation on 310 Unseen Trajectories
    # ==============================================================================
    print("\n--- Evaluating Frozen Monitors on 310 Unseen Trajectories ---")
    
    def evaluate_model_on_dataset(trajectories, model_type="composite"):
        records = []
        y_true = []
        traj_scores = []
        binary_preds = []
        lead_times = []
        
        for tr in trajectories:
            gt = 1 if tr["is_failure"] else 0
            y_true.append(gt)
            total_steps = tr["total_steps"]
            
            # Sequential online prefix evaluation
            alarm_step = None
            max_hazard = 0.0
            
            for t_idx, pf in enumerate(tr["prefix_features"]):
                step_num = t_idx + 1
                
                if model_type == "composite":
                    raw_x = [pf[fn] for fn in feat_names]
                    std_x = [(raw_x[j] - means[j]) / stds[j] for j in range(n_feat)]
                    score = sigmoid(weights[0] + sum(weights[j+1] * std_x[j] for j in range(n_feat)))
                    is_alarm = (score >= best_theta)
                elif model_type == "budget_only":
                    score = pf["budget_consumption"]
                    is_alarm = (score >= best_theta_budget)
                elif model_type == "error_only":
                    score = pf["cum_errors"]
                    is_alarm = (pf["cum_errors"] >= best_theta_err)
                elif model_type == "repeat_only":
                    score = pf["cum_repeats"]
                    is_alarm = (pf["cum_repeats"] >= best_theta_rep)
                elif model_type == "mop_precursor":
                    score = pf["entropy_window"]
                    # MOP alarm: entropy_window > 0.5 and delta > 0.2
                    prev_ent = tr["prefix_features"][max(0, t_idx - 5)]["entropy_window"] if t_idx >= 5 else 0.0
                    is_alarm = (score > mop_theta_h and (score - prev_ent) > mop_delta)
                elif model_type == "prevalence_baseline":
                    score = calib_fails / len(calib_trajs) # constant 0.46
                    is_alarm = (score >= 0.5)
                else:
                    raise ValueError(f"Unknown model_type: {model_type}")
                    
                if score > max_hazard:
                    max_hazard = score
                    
                if is_alarm and alarm_step is None:
                    alarm_step = step_num
                    
            alarmed = (alarm_step is not None)
            binary_preds.append(1 if alarmed else 0)
            traj_scores.append(max_hazard)
            
            lead_time = (total_steps - alarm_step) if alarmed else None
            if alarmed and gt == 1:
                lead_times.append(lead_time)
                
            records.append({
                "trajectory_id": tr["trajectory_id"],
                "task_id": tr["task_id"],
                "difficulty": tr["difficulty"],
                "total_steps": total_steps,
                "is_failure": bool(gt),
                "alarmed": bool(alarmed),
                "alarm_step": alarm_step,
                "lead_time": lead_time,
                "max_hazard_score": round(max_hazard, 4)
            })
            
        cm = compute_confusion_matrix(y_true, binary_preds)
        auc = mann_whitney_auc(y_true, traj_scores)
        ap = pr_auc(y_true, traj_scores)
        
        avg_lead = (sum(lead_times) / len(lead_times)) if lead_times else None
        early_alarm_count = sum(1 for lt in lead_times if lt > 0)
        early_alarm_rate = (early_alarm_count / len(lead_times)) if lead_times else None
        
        # Confidence intervals
        prec_ci = wilson_ci(cm["tp"], cm["tp"] + cm["fp"]) if (cm["tp"] + cm["fp"]) > 0 else (None, None)
        rec_ci = wilson_ci(cm["tp"], cm["tp"] + cm["fn"]) if (cm["tp"] + cm["fn"]) > 0 else (None, None)
        acc_ci = wilson_ci(cm["tp"] + cm["tn"], len(y_true))
        fpr_ci = wilson_ci(cm["fp"], cm["fp"] + cm["tn"]) if (cm["fp"] + cm["tn"]) > 0 else (None, None)
        auc_se, auc_ci_low, auc_ci_high = hanley_mcneil_ci(auc, sum(y_true), len(y_true) - sum(y_true))
        
        return {
            "model_type": model_type,
            "sample_size": len(trajectories),
            "failures": sum(y_true),
            "successes": len(y_true) - sum(y_true),
            "prevalence": sum(y_true) / len(y_true),
            "confusion_matrix": cm,
            "auroc": auc,
            "auroc_se": auc_se,
            "auroc_95ci": (auc_ci_low, auc_ci_high),
            "pr_auc": ap,
            "precision_95ci": prec_ci,
            "recall_95ci": rec_ci,
            "accuracy_95ci": acc_ci,
            "fpr_95ci": fpr_ci,
            "avg_lead_time_tp": avg_lead,
            "early_alarm_rate_tp": early_alarm_rate,
            "tp_alarms_count": len(lead_times),
            "records": records
        }

    # Evaluate all models on the 310 unseen evaluation trajectories
    models_to_test = [
        ("composite", "Composite Observable Monitor (Calibrated Logistic)"),
        ("budget_only", "Step-Budget-Only Baseline (t/15)"),
        ("error_only", "Cumulative-Error-Only Baseline"),
        ("repeat_only", "Action-Repetition-Only Baseline"),
        ("mop_precursor", "Khanal26 MOP Detector Baseline"),
        ("prevalence_baseline", "Prevalence Constant Baseline (0.46)")
    ]
    
    benchmark_results = {}
    for m_key, m_desc in models_to_test:
        res = evaluate_model_on_dataset(eval_trajs, model_type=m_key)
        res["description"] = m_desc
        benchmark_results[m_key] = res
        cm = res["confusion_matrix"]
        print(f"\n[{m_desc}]")
        print(f"  AUROC: {res['auroc']:.4f} | PR-AUC: {res['pr_auc']:.4f}")
        print(f"  TP={cm['tp']} FP={cm['fp']} TN={cm['tn']} FN={cm['fn']}")
        prec_str = f"{cm['precision']*100:.1f}%" if cm['precision'] is not None else "N/A"
        rec_str = f"{cm['recall']*100:.1f}%" if cm['recall'] is not None else "N/A"
        f1_str = f"{cm['f1']:.4f}" if cm['f1'] is not None else "N/A"
        fpr_str = f"{cm['fpr']*100:.1f}%" if cm['fpr'] is not None else "N/A"
        print(f"  Precision: {prec_str} | Recall: {rec_str} | F1: {f1_str} | FPR: {fpr_str}")
        if res["avg_lead_time_tp"] is not None:
            print(f"  Avg Lead Time (TP): {res['avg_lead_time_tp']:.2f} steps (Early rate: {res['early_alarm_rate_tp']*100:.1f}%)")
            
    # ==============================================================================
    # 6. Fixed-Horizon Prefix Slices (Step-Stratified Evaluation on 310 Eval Trajs)
    # ==============================================================================
    print("\n--- Evaluating Fixed-Horizon Slices (t = 1, 2, 3, 5, 7, 10, 12, 15) ---")
    slice_steps = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    step_slice_results = {}
    
    for t_step in slice_steps:
        # Filter trajectories that reach at least t_step
        active_trajs = [tr for tr in eval_trajs if tr["total_steps"] >= t_step]
        if not active_trajs:
            continue
            
        y_true_slice = [1 if tr["is_failure"] else 0 for tr in active_trajs]
        n_pos = sum(y_true_slice)
        n_neg = len(y_true_slice) - n_pos
        
        # Compute composite model score at exactly step t_step
        scores_slice = []
        preds_slice = []
        for tr in active_trajs:
            pf = tr["prefix_features"][t_step - 1] # 0-indexed
            raw_x = [pf[fn] for fn in feat_names]
            std_x = [(raw_x[j] - means[j]) / stds[j] for j in range(n_feat)]
            score = sigmoid(weights[0] + sum(weights[j+1] * std_x[j] for j in range(n_feat)))
            scores_slice.append(score)
            preds_slice.append(1 if score >= best_theta else 0)
            
        cm_slice = compute_confusion_matrix(y_true_slice, preds_slice)
        auc_slice = mann_whitney_auc(y_true_slice, scores_slice)
        ap_slice = pr_auc(y_true_slice, scores_slice)
        
        step_slice_results[str(t_step)] = {
            "step": t_step,
            "active_trajectories": len(active_trajs),
            "failures": n_pos,
            "successes": n_neg,
            "prevalence": n_pos / len(active_trajs) if len(active_trajs) > 0 else 0.0,
            "auroc": auc_slice,
            "pr_auc": ap_slice,
            "confusion_matrix": cm_slice
        }
        
        auc_str = f"{auc_slice:.4f}" if auc_slice is not None else "N/A"
        ap_str = f"{ap_slice:.4f}" if ap_slice is not None else "N/A"
        f1_str = f"{cm_slice['f1']:.4f}" if cm_slice['f1'] is not None else "N/A"
        print(f"Step {t_step:2d} (N={len(active_trajs):3d}, Failures={n_pos:3d}): AUROC={auc_str} | PR-AUC={ap_str} | F1={f1_str}")

    # ==============================================================================
    # 7. Horizon / Difficulty Stratification
    # ==============================================================================
    print("\n--- Horizon Difficulty Stratification (H1 to H4) on Composite Monitor ---")
    diff_buckets = [1, 2, 3, 4]
    diff_labels = {
        1: "H1: Level 1 (1-3 planned steps)",
        2: "H2: Level 2 (4-6 planned steps)",
        3: "H3: Level 3 (7-9 planned steps)",
        4: "H4: Level 4 (10-12 planned steps)"
    }
    strat_results = {}
    
    for diff in diff_buckets:
        sub_trajs = [tr for tr in eval_trajs if tr["difficulty"] == diff]
        if not sub_trajs:
            continue
        sub_eval = evaluate_model_on_dataset(sub_trajs, model_type="composite")
        label = diff_labels.get(diff, f"Level {diff}")
        strat_results[f"level_{diff}"] = {
            "difficulty_level": diff,
            "label": label,
            "sample_size": len(sub_trajs),
            "failures": sub_eval["failures"],
            "prevalence": sub_eval["prevalence"],
            "auroc": sub_eval["auroc"],
            "auroc_se": sub_eval["auroc_se"],
            "auroc_95ci": sub_eval["auroc_95ci"],
            "pr_auc": sub_eval["pr_auc"],
            "confusion_matrix": sub_eval["confusion_matrix"],
            "precision_95ci": sub_eval["precision_95ci"],
            "recall_95ci": sub_eval["recall_95ci"],
            "accuracy_95ci": sub_eval["accuracy_95ci"],
            "fpr_95ci": sub_eval["fpr_95ci"],
            "avg_lead_time_tp": sub_eval["avg_lead_time_tp"],
            "early_alarm_rate_tp": sub_eval["early_alarm_rate_tp"]
        }
        cm = sub_eval["confusion_matrix"]
        f1_s = f"{cm['f1']:.4f}" if cm['f1'] is not None else "N/A"
        auc_s = f"{sub_eval['auroc']:.4f}" if sub_eval['auroc'] is not None else "N/A"
        print(f"[{label}] N={len(sub_trajs)} (Failures={sub_eval['failures']}): AUROC={auc_s} | F1={f1_s}")

    # Save full machine-readable JSON
    output_data = {
        "metadata": {
            "protocol": "Phase 4.4 Observable Prefix Failure Monitor Benchmark",
            "methodological_status": "Documented Methodological Adaptation (Causal Prefix Monitoring)",
            "ground_truth_target": "Terminal Task Failure (evaluator success == False)",
            "critical_disclosure": "Predicting terminal outcome from prefix tau_{1:t} is not the same as identifying the earliest irrecoverable failure point. Failure points are undetermined per Phase 3.7 audit.",
            "total_phase4_trajectories": 360,
            "calibration_sample_size": 50,
            "evaluation_sample_size": 310
        },
        "calibration": calibration_package,
        "eval_benchmark": {k: {m: v[m] for m in v if m != "records"} for k, v in benchmark_results.items()},
        "step_slices": step_slice_results,
        "difficulty_stratification": strat_results,
        "trajectory_predictions": benchmark_results["composite"]["records"]
    }
    
    out_json_path = "results/phase4/phase4_4_online_failure_evaluation.json"
    with open(out_json_path, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"\nSaved machine-readable results to {out_json_path}")

if __name__ == "__main__":
    main()
