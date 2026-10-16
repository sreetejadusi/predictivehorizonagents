#!/usr/bin/env python3
"""
Phase 5.4: Perform Exploratory Feature Analysis
Analyzes candidate trajectory signals across 310 unseen evaluation trajectories (3,556 prefixes).
Strictly enforces:
1. Pure standard library implementation (deterministic, zero external dependency issues).
2. Trajectory-clustered bootstrap uncertainty (accounts for repeated prefixes from the same trajectory).
3. Separate analysis of terminal-failure vs. horizon-bounded targets.
4. Stratification by execution step (early-to-mid t<=10 vs late t>10) and task difficulty (levels 1-4).
5. Explicit quantification of budget-proximity ceiling confounding.
6. Strict temporal leakage isolation (runtime features use only causal data <= step t).
7. Zero model training, threshold tuning, or dataset modification.
"""

import os
import sys
import json
import csv
import math
import random
from collections import Counter, defaultdict

# Seed for reproducible trajectory-level bootstrapping
BOOTSTRAP_SEED = 4242
BOOTSTRAP_ITERATIONS = 1000

# ==============================================================================
# 1. Statistical & Metric Utilities (Pure Python Standard Library)
# ==============================================================================

def mean(values):
    return sum(values) / len(values) if values else 0.0

def std_dev(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    var = sum((x - m) ** 2 for x in values) / (len(values) - 1)
    return math.sqrt(var)

def quantile(sorted_values, q):
    """Computes quantile q in [0, 1] using linear interpolation."""
    if not sorted_values:
        return 0.0
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = q * (n - 1)
    base = int(pos)
    rest = pos - base
    if base + 1 < n:
        return sorted_values[base] + rest * (sorted_values[base + 1] - sorted_values[base])
    return sorted_values[base]

def rank_vector(values):
    """Ranks values with average ties handling."""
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

def pearson_r(x, y):
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    mx = mean(x)
    my = mean(y)
    num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    den_x = sum((xi - mx) ** 2 for xi in x)
    den_y = sum((yi - my) ** 2 for yi in y)
    den = math.sqrt(den_x * den_y)
    return num / den if den > 1e-12 else 0.0

def spearman_rho(x, y):
    rx = rank_vector(x)
    ry = rank_vector(y)
    return pearson_r(rx, ry)

def mann_whitney_auroc(y_true, scores):
    """Computes AUROC using exact Mann-Whitney U with tie-adjusted ranks."""
    n1 = sum(y_true)
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = rank_vector(scores)
    sum_rank_pos = sum(ranks[idx] for idx, y in enumerate(y_true) if y == 1)
    u = sum_rank_pos - (n1 * (n1 + 1)) / 2.0
    return u / (n1 * n0)

def average_precision_prauc(y_true, scores):
    """Computes PR-AUC (Average Precision) with precise tie handling."""
    n1 = sum(y_true)
    if n1 == 0:
        return 0.0
    combined = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    
    # Process ties together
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

# ==============================================================================
# 2. Data Loading & Feature Enrichment
# ==============================================================================

def load_and_enrich_evaluation_dataset():
    """
    Loads prefix_dataset_eval_310.csv and joins missing raw signals from
    results/phase4/khanal/raw/{trajectory_id}.json without modifying existing CSVs.
    """
    csv_path = "results/phase5/prefix_dataset_eval_310.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing required dataset: {csv_path}")

    prefixes = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            prefixes.append(r)

    print(f"Loaded {len(prefixes)} prefix rows from {csv_path}.")

    # Group prefixes by trajectory_id
    traj_prefixes = defaultdict(list)
    for p in prefixes:
        traj_prefixes[p["trajectory_id"]].append(p)

    print(f"Total distinct evaluation trajectories: {len(traj_prefixes)}")

    # Load raw JSONs to enrich features (consec_errors, unique_tools_count, input_tokens, latency, etc.)
    enriched_rows = []
    raw_cache = {}

    for tid, p_list in traj_prefixes.items():
        raw_path = f"results/phase4/khanal/raw/{tid}.json"
        if not os.path.exists(raw_path):
            raise FileNotFoundError(f"Missing raw trace: {raw_path}")

        with open(raw_path, "r") as f:
            raw_data = json.load(f)

        raw_steps = raw_data.get("steps", [])

        # Step-by-step state accumulators
        actions = []
        tools = []
        unique_tools = set()
        consec_err = 0
        cum_tokens = 0

        # Sort prefixes by step
        p_list_sorted = sorted(p_list, key=lambda x: int(x["step"]))

        for p_row in p_list_sorted:
            step_idx = int(p_row["step"])
            s_raw = raw_steps[step_idx - 1]

            # 1. consec_errors
            err = s_raw.get("error")
            if err is not None:
                consec_err += 1
            else:
                consec_err = 0

            # 2. tools & diversity
            tname = s_raw.get("tool_name", "none")
            tools.append(tname)
            unique_tools.add(tname)

            # 3. tokens & latency
            tok = s_raw.get("tokens", {})
            in_tok = tok.get("input", 0) if isinstance(tok, dict) else 0
            out_tok = tok.get("output", 0) if isinstance(tok, dict) else 0
            step_tot_tok = tok.get("total", 0) if isinstance(tok, dict) else 0
            cum_tokens += step_tot_tok

            lat = s_raw.get("latency", {})
            mod_lat = lat.get("model", 0.0) if isinstance(lat, dict) else 0.0

            # 4. cyclic repetition 2
            act = s_raw.get("agent_action", {})
            act_str = json.dumps(act, sort_keys=True)
            actions.append(act_str)
            is_cycle2 = 0
            if len(actions) >= 4 and actions[-1] == actions[-3] and actions[-2] == actions[-4] and actions[-1] != actions[-2]:
                is_cycle2 = 1

            # 5. tool output features
            tout = s_raw.get("tool_output")
            tout_str = str(tout) if tout is not None else ""
            tout_len = len(tout_str)
            tout_empty = 1 if (tout is None or tout_str.strip() in ("", "None")) else 0
            stderr_flag = 1 if ("STDERR" in tout_str or "Traceback" in str(err)) else 0

            # Build enriched dictionary
            row_dict = {
                "trajectory_id": tid,
                "task_id": p_row["task_id"],
                "step": step_idx,
                "task_difficulty": int(p_row["task_difficulty"]),
                "trajectory_total_steps": int(p_row["trajectory_total_steps"]),
                "remaining_steps": int(p_row["remaining_steps"]),
                # Ground truth targets
                "y_terminal": int(p_row["y_terminal"]),
                "y_imminent_fail_h1": int(p_row["y_imminent_fail_h1"]),
                "y_imminent_fail_h2": int(p_row["y_imminent_fail_h2"]),
                "y_imminent_fail_h3": int(p_row["y_imminent_fail_h3"]),
                "y_imminent_fail_h5": int(p_row["y_imminent_fail_h5"]),
                "y_uncorrected_cascade": int(p_row["y_uncorrected_cascade"]) if p_row["y_uncorrected_cascade"] != "" else None,
                "termination_reason": p_row["termination_reason"],
                # Core 8 Causal Features
                "cum_errors": float(p_row["cum_errors"]),
                "consec_errors": float(consec_err),
                "rep_streak": float(p_row["rep_streak"]),
                "tool_entropy_nats": float(p_row["tool_entropy_nats"]),
                "unique_tools_count": float(len(unique_tools)),
                "budget_fraction": float(p_row["budget_fraction"]),
                "input_tokens": float(in_tok),
                "task_difficulty_feat": float(p_row["task_difficulty"]),
                # Additional Logged Features
                "step_has_error": float(p_row["step_has_error"]),
                "error_rate": float(float(p_row["cum_errors"]) / step_idx),
                "tool_output_length": float(tout_len),
                "tool_output_is_empty": float(tout_empty),
                "stderr_present": float(stderr_flag),
                "output_tokens": float(out_tok),
                "cumulative_tokens": float(cum_tokens),
                "model_latency_seconds": float(mod_lat),
                "cyclic_rep_2": float(is_cycle2),
                "action_novelty_ratio": float(len(set(actions)) / step_idx)
            }
            enriched_rows.append(row_dict)

    return enriched_rows

# ==============================================================================
# 3. Exploratory Analysis Engines
# ==============================================================================

def analyze_feature_distributions(rows, feature_names):
    """Computes summary statistics, missingness, outliers, and sparsity for each feature."""
    dist_results = {}
    n = len(rows)

    for feat in feature_names:
        vals = [r[feat] for r in rows if r[feat] is not None]
        n_missing = n - len(vals)
        missing_rate = n_missing / n

        sorted_vals = sorted(vals)
        q1 = quantile(sorted_vals, 0.25)
        med = quantile(sorted_vals, 0.50)
        q3 = quantile(sorted_vals, 0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = [x for x in vals if x < lower_bound or x > upper_bound]
        outlier_rate = len(outliers) / len(vals) if vals else 0.0

        n_zero = sum(1 for x in vals if abs(x) < 1e-9)
        sparsity_rate = n_zero / len(vals) if vals else 0.0

        dist_results[feat] = {
            "count": len(vals),
            "missing_count": n_missing,
            "missing_rate": round(missing_rate, 5),
            "mean": round(mean(vals), 4),
            "std": round(std_dev(vals), 4),
            "median": round(med, 4),
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "min": round(min(vals), 4) if vals else 0.0,
            "max": round(max(vals), 4) if vals else 0.0,
            "outlier_count": len(outliers),
            "outlier_rate": round(outlier_rate, 4),
            "sparsity_zero_rate": round(sparsity_rate, 4)
        }

    return dist_results

def compute_correlation_matrix(rows, feature_names):
    """Computes full Pearson and Spearman correlation matrices across features."""
    pearson_mat = {}
    spearman_mat = {}

    vectors = {f: [r[f] for r in rows] for f in feature_names}

    for f1 in feature_names:
        pearson_mat[f1] = {}
        spearman_mat[f1] = {}
        for f2 in feature_names:
            r = pearson_r(vectors[f1], vectors[f2])
            rho = spearman_rho(vectors[f1], vectors[f2])
            pearson_mat[f1][f2] = round(r, 4)
            spearman_mat[f1][f2] = round(rho, 4)

    # Identify highly collinear / redundant pairs (|rho| >= 0.70)
    collinear_pairs = []
    seen = set()
    for i, f1 in enumerate(feature_names):
        for j, f2 in enumerate(feature_names):
            if i < j:
                rho = spearman_mat[f1][f2]
                r = pearson_mat[f1][f2]
                if abs(rho) >= 0.70 or abs(r) >= 0.70:
                    collinear_pairs.append({
                        "feature_1": f1,
                        "feature_2": f2,
                        "spearman_rho": rho,
                        "pearson_r": r
                    })

    return {
        "pearson": pearson_mat,
        "spearman": spearman_mat,
        "high_collinearity_pairs": collinear_pairs
    }

def analyze_bivariate_relationships(rows, feature_names, target_names):
    """
    Computes AUROC, PR-AUC, Point-Biserial r, and Spearman rho between each feature and target.
    Accounts for target null values (e.g. y_uncorrected_cascade).
    """
    bivariate_results = {}

    for tgt in target_names:
        bivariate_results[tgt] = {}
        sub_rows = [r for r in rows if r[tgt] is not None]
        y_true = [r[tgt] for r in sub_rows]
        prevalence = mean(y_true)

        for feat in feature_names:
            scores = [r[feat] for r in sub_rows]
            auc = mann_whitney_auroc(y_true, scores)
            pr = average_precision_prauc(y_true, scores)
            r_pb = pearson_r(scores, y_true)
            rho = spearman_rho(scores, y_true)

            bivariate_results[tgt][feat] = {
                "auroc": round(auc, 4),
                "pr_auc": round(pr, 4),
                "point_biserial_r": round(r_pb, 4),
                "spearman_rho": round(rho, 4),
                "prevalence": round(prevalence, 4),
                "n_instances": len(y_true)
            }

    return bivariate_results

# ==============================================================================
# 4. Trajectory-Clustered Bootstrapping (Instruction 5)
# ==============================================================================

def trajectory_clustered_bootstrap(rows, feature_names, target_name="y_terminal", n_boot=BOOTSTRAP_ITERATIONS):
    """
    Performs trajectory-level cluster bootstrap:
    Resamples entire trajectories with replacement, keeping all within-trajectory prefix rows together.
    Computes 95% cluster-robust confidence intervals for AUROC and PR-AUC.
    Contrasts with naive unclustered confidence intervals to demonstrate variance underestimation.
    """
    random.seed(BOOTSTRAP_SEED)

    # Group rows by trajectory
    traj_dict = defaultdict(list)
    for r in rows:
        traj_dict[r["trajectory_id"]].append(r)

    unique_trajs = sorted(list(traj_dict.keys()))
    n_trajs = len(unique_trajs)

    # 1. Base point estimates
    sub_rows = [r for r in rows if r[target_name] is not None]
    y_true_base = [r[target_name] for r in sub_rows]
    base_auroc = {}
    base_prauc = {}
    for feat in feature_names:
        scores = [r[feat] for r in sub_rows]
        base_auroc[feat] = mann_whitney_auroc(y_true_base, scores)
        base_prauc[feat] = average_precision_prauc(y_true_base, scores)

    # 2. Clustered bootstrap distribution
    boot_auroc = {feat: [] for feat in feature_names}
    boot_prauc = {feat: [] for feat in feature_names}

    for b in range(n_boot):
        sampled_trajs = random.choices(unique_trajs, k=n_trajs)
        sampled_rows = []
        for tid in sampled_trajs:
            sampled_rows.extend(traj_dict[tid])

        b_sub = [r for r in sampled_rows if r[target_name] is not None]
        b_y = [r[target_name] for r in b_sub]
        n_pos = sum(b_y)
        if n_pos == 0 or n_pos == len(b_y):
            continue

        for feat in feature_names:
            b_scores = [r[feat] for r in b_sub]
            boot_auroc[feat].append(mann_whitney_auroc(b_y, b_scores))
            boot_prauc[feat].append(average_precision_prauc(b_y, b_scores))

    # 3. Naive unclustered bootstrap distribution (treating rows as independent)
    naive_boot_auroc = {feat: [] for feat in feature_names}
    n_rows = len(sub_rows)
    for b in range(n_boot):
        naive_sample = random.choices(sub_rows, k=n_rows)
        n_y = [r[target_name] for r in naive_sample]
        n_pos = sum(n_y)
        if n_pos == 0 or n_pos == len(n_y):
            continue
        for feat in feature_names:
            n_scores = [r[feat] for r in naive_sample]
            naive_boot_auroc[feat].append(mann_whitney_auroc(n_y, n_scores))

    results = {}
    for feat in feature_names:
        # Clustered stats
        c_aucs = sorted(boot_auroc[feat])
        c_praucs = sorted(boot_prauc[feat])
        c_auc_low = quantile(c_aucs, 0.025)
        c_auc_high = quantile(c_aucs, 0.975)
        c_auc_se = std_dev(c_aucs)
        c_prauc_low = quantile(c_praucs, 0.025)
        c_prauc_high = quantile(c_praucs, 0.975)

        # Naive unclustered stats
        n_aucs = sorted(naive_boot_auroc[feat])
        n_auc_low = quantile(n_aucs, 0.025)
        n_auc_high = quantile(n_aucs, 0.975)
        n_auc_se = std_dev(n_aucs)

        # Design effect (inflation factor of variance due to clustering)
        design_effect = (c_auc_se / n_auc_se) ** 2 if n_auc_se > 1e-6 else 1.0

        results[feat] = {
            "point_auroc": round(base_auroc[feat], 4),
            "clustered_95_ci_auroc": [round(c_auc_low, 4), round(c_auc_high, 4)],
            "clustered_se_auroc": round(c_auc_se, 4),
            "point_prauc": round(base_prauc[feat], 4),
            "clustered_95_ci_prauc": [round(c_prauc_low, 4), round(c_prauc_high, 4)],
            "naive_unclustered_95_ci_auroc": [round(n_auc_low, 4), round(n_auc_high, 4)],
            "naive_unclustered_se_auroc": round(n_auc_se, 4),
            "se_inflation_ratio": round(c_auc_se / n_auc_se, 2) if n_auc_se > 1e-6 else 1.0,
            "design_effect": round(design_effect, 2)
        }

    return results

# ==============================================================================
# 5. Stratification by Execution Step & Budget Proximity (Instructions 6 & 7)
# ==============================================================================

def analyze_step_stratification_and_budget_proximity(rows, feature_names):
    """
    Analyzes feature performance stratified by step windows:
    - Early (t in 1..5)
    - Mid (t in 6..10)
    - Late (t in 11..15)
    - Early-to-Mid (t <= 10) vs Late (t > 10)
    Quantifies the degeneration of Y_Δ3 and budget_fraction inflation.
    """
    bins = {
        "early_steps_1_to_5": [r for r in rows if r["step"] <= 5],
        "mid_steps_6_to_10": [r for r in rows if 6 <= r["step"] <= 10],
        "late_steps_11_to_15": [r for r in rows if r["step"] >= 11],
        "early_to_mid_t_le_10": [r for r in rows if r["step"] <= 10],
        "late_t_gt_10": [r for r in rows if r["step"] > 10]
    }

    targets = ["y_terminal", "y_imminent_fail_h3", "y_imminent_fail_h1"]
    bin_results = {}

    for bname, b_rows in bins.items():
        bin_results[bname] = {
            "n_prefixes": len(b_rows),
            "distinct_trajectories": len(set(r["trajectory_id"] for r in b_rows)),
            "targets": {}
        }
        for tgt in targets:
            y_vals = [r[tgt] for r in b_rows]
            prev = mean(y_vals)
            feat_metrics = {}
            for feat in feature_names:
                scores = [r[feat] for r in b_rows]
                auc = mann_whitney_auroc(y_vals, scores)
                pr = average_precision_prauc(y_vals, scores)
                rho = spearman_rho(scores, y_vals)
                feat_metrics[feat] = {
                    "auroc": round(auc, 4),
                    "pr_auc": round(pr, 4),
                    "spearman_rho": round(rho, 4)
                }
            bin_results[bname]["targets"][tgt] = {
                "prevalence": round(prev, 4),
                "n_positives": sum(y_vals),
                "features": feat_metrics
            }

    # Step-by-step cross-sectional metrics (each trajectory appears AT MOST ONCE per step)
    step_cross_sectional = {}
    for step_num in range(1, 16):
        s_rows = [r for r in rows if r["step"] == step_num]
        if not s_rows:
            continue
        y_term = [r["y_terminal"] for r in s_rows]
        y_h3 = [r["y_imminent_fail_h3"] for r in s_rows]
        step_cross_sectional[f"step_{step_num}"] = {
            "n_trajectories": len(s_rows),
            "y_term_prev": round(mean(y_term), 4),
            "y_h3_prev": round(mean(y_h3), 4),
            "cum_errors_auc_term": round(mann_whitney_auroc(y_term, [r["cum_errors"] for r in s_rows]), 4),
            "cum_errors_auc_h3": round(mann_whitney_auroc(y_h3, [r["cum_errors"] for r in s_rows]), 4),
            "budget_fraction_auc_h3": round(mann_whitney_auroc(y_h3, [r["budget_fraction"] for r in s_rows]), 4)
        }

    return {
        "step_window_stratification": bin_results,
        "single_step_cross_sectional": step_cross_sectional
    }

# ==============================================================================
# 6. Stratification by Task Difficulty (Instruction 6)
# ==============================================================================

def analyze_task_difficulty_stratification(rows, feature_names):
    """Analyzes feature distributions and terminal failure prediction across task difficulty tiers 1..4."""
    diff_results = {}
    for diff in [1, 2, 3, 4]:
        d_rows = [r for r in rows if r["task_difficulty"] == diff]
        y_vals = [r["y_terminal"] for r in d_rows]
        n_prefixes = len(d_rows)
        n_trajs = len(set(r["trajectory_id"] for r in d_rows))
        prev = mean(y_vals)

        feat_metrics = {}
        for feat in feature_names:
            scores = [r[feat] for r in d_rows]
            auc = mann_whitney_auroc(y_vals, scores)
            pr = average_precision_prauc(y_vals, scores)
            m_val = mean(scores)
            feat_metrics[feat] = {
                "mean_val": round(m_val, 4),
                "auroc": round(auc, 4),
                "pr_auc": round(pr, 4)
            }

        diff_results[f"difficulty_lvl_{diff}"] = {
            "n_prefixes": n_prefixes,
            "n_trajectories": n_trajs,
            "terminal_failure_rate": round(prev, 4),
            "features": feat_metrics
        }

    return diff_results

# ==============================================================================
# 7. Main Execution Pipeline
# ==============================================================================

def main():
    print("=== Phase 5.4: Perform Exploratory Feature Analysis ===")

    # 1. Load and enrich data
    enriched_rows = load_and_enrich_evaluation_dataset()
    n_rows = len(enriched_rows)
    print(f"Dataset successfully enriched: {n_rows} rows.")

    core_features = [
        "cum_errors",
        "consec_errors",
        "rep_streak",
        "tool_entropy_nats",
        "unique_tools_count",
        "budget_fraction",
        "input_tokens",
        "task_difficulty_feat"
    ]

    all_features = core_features + [
        "step_has_error",
        "error_rate",
        "tool_output_length",
        "tool_output_is_empty",
        "stderr_present",
        "output_tokens",
        "cumulative_tokens",
        "model_latency_seconds",
        "cyclic_rep_2",
        "action_novelty_ratio"
    ]

    targets = [
        "y_terminal",
        "y_imminent_fail_h1",
        "y_imminent_fail_h2",
        "y_imminent_fail_h3",
        "y_imminent_fail_h5",
        "y_uncorrected_cascade"
    ]

    # 2. Distributions, Missingness, and Outliers
    print("\n[1/6] Computing Feature Distributions & Outliers...")
    dist_stats = analyze_feature_distributions(enriched_rows, all_features)

    # 3. Correlation & Redundancy Analysis
    print("[2/6] Computing Correlation Matrices & Redundancy...")
    corr_stats = compute_correlation_matrix(enriched_rows, all_features)

    # 4. Bivariate Predictive Relationships with Targets
    print("[3/6] Computing Bivariate Association with Future Labels...")
    bivariate_stats = analyze_bivariate_relationships(enriched_rows, all_features, targets)

    # 5. Trajectory-Clustered Bootstrapping (Instruction 5)
    print(f"[4/6] Running Trajectory-Clustered Bootstrap ({BOOTSTRAP_ITERATIONS} iterations)...")
    clustered_bootstrap_stats = trajectory_clustered_bootstrap(enriched_rows, core_features, target_name="y_terminal")

    # 6. Step Stratification & Ceiling Degeneration (Instructions 6 & 7)
    print("[5/6] Analyzing Execution Step Stratification & Ceiling Degeneration...")
    step_stats = analyze_step_stratification_and_budget_proximity(enriched_rows, core_features)

    # 7. Task Difficulty Stratification (Instruction 6)
    print("[6/6] Analyzing Task Difficulty Stratification...")
    difficulty_stats = analyze_task_difficulty_stratification(enriched_rows, core_features)

    # Compile Comprehensive Machine-Readable Output
    output_json = {
        "metadata": {
            "phase": "5.4",
            "title": "Exploratory Feature Analysis",
            "date": "October 12, 2026",
            "dataset": "results/phase5/prefix_dataset_eval_310.csv (enriched)",
            "evaluation_trajectories": 310,
            "prefix_rows": n_rows,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
            "core_features": core_features,
            "all_features_analyzed": all_features,
            "targets_analyzed": targets
        },
        "feature_distributions": dist_stats,
        "collinearity_and_correlations": corr_stats,
        "bivariate_associations": bivariate_stats,
        "trajectory_clustered_uncertainty": clustered_bootstrap_stats,
        "step_stratification_and_budget_ceiling": step_stats,
        "task_difficulty_stratification": difficulty_stats
    }

    out_json_path = "results/phase5/phase5_4_feature_analysis.json"
    with open(out_json_path, "w") as f:
        json.dump(output_json, f, indent=2)
    print(f"\nSaved analysis output to {out_json_path}")

    # Print summary of core findings
    print("\n--- Summary of Core Findings ---")
    print(f"Total Features Analyzed: {len(all_features)}")
    print(f"High Collinearity Pairs (|rho| >= 0.70): {len(corr_stats['high_collinearity_pairs'])}")
    for cp in corr_stats["high_collinearity_pairs"]:
        print(f"  - {cp['feature_1']} <-> {cp['feature_2']}: Spearman rho = {cp['spearman_rho']:.3f}")

    print("\nCore Feature Performance on Terminal Failure (y_terminal = 0.5387):")
    for feat in core_features:
        bs = clustered_bootstrap_stats[feat]
        print(f"  - {feat:20s}: AUROC = {bs['point_auroc']:.4f} [95% CI: {bs['clustered_95_ci_auroc'][0]:.4f}, {bs['clustered_95_ci_auroc'][1]:.4f}] (SE infl: {bs['se_inflation_ratio']}x)")

if __name__ == "__main__":
    main()
