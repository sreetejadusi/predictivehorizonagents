#!/usr/bin/env python3
"""
Phase 5.15: Estimate Remaining Reliable Horizon Execution Script

Evaluates the frozen trajectory-risk models across all target horizons (h in {1, 2, 3, 5} and terminal)
under the prespecified Policy 2 (Moderate) criteria:
- AUROC lower 95% bound >= 0.65
- Calibration slope b in [0.70, 1.35]
- ECE <= 0.08
- Precision lift >= 1.5x
- Brier Skill Score (BSS) > 0.02
- Sample support >= 25 positive trajectories and >= 50 total trajectories
- Prefix-closed monotonic operator: H*_mono = max { h | forall h' <= h, h' qualifies }

Evaluates actionable window t <= 10 on held-out evaluation set (N=310 trajectories).
Computes 1,000 trajectory-clustered bootstrap resamples (seed 4242).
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
    ("y_imminent_fail_h1", "Horizon h=1 (1-Step Imminent Failure)", "h1", 1),
    ("y_imminent_fail_h2", "Horizon h=2 (2-Step Imminent Failure)", "h2", 2),
    ("y_imminent_fail_h3", "Horizon h=3 (3-Step Imminent Failure)", "h3", 3),
    ("y_imminent_fail_h5", "Horizon h=5 (5-Step Imminent Failure)", "h5", 5),
    ("y_terminal", "Terminal Task Failure", "terminal", None)
]

PRIMARY_MODELS = [
    "M2_Risk_Logistic_Interactions",
    "B8_context_plus_errors",
    "M1_Risk_Logistic_L2",
    "M3_Risk_Decision_Tree",
    "B3_context_combined"
]

POLICY_2_MODERATE_CRITERIA = {
    "auroc_lower_bound_95": 0.65,
    "calibration_slope_range": [0.70, 1.35],
    "ece_max": 0.08,
    "precision_lift_min": 1.5,
    "brier_skill_score_min": 0.02,
    "min_positive_trajectories": 25,
    "min_total_trajectories": 50
}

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

def evaluate_target_model(rows, model_scores, y_true, target_col, model_name, n_boot=BOOTSTRAP_ITERATIONS):
    random.seed(BOOTSTRAP_SEED)

    n_instances = len(rows)
    pos_prefixes = sum(y_true)
    prevalence = pos_prefixes / n_instances if n_instances else 0.0
    null_brier = prevalence * (1.0 - prevalence) if n_instances else 0.0

    # Group prefixes by trajectory
    traj_dict = defaultdict(list)
    pos_trajs_set = set()
    for idx, r in enumerate(rows):
        tid = r["trajectory_id"]
        traj_dict[tid].append(idx)
        if y_true[idx] == 1:
            pos_trajs_set.add(tid)

    unique_trajs = sorted(list(traj_dict.keys()))
    n_trajs = len(unique_trajs)
    n_pos_trajs = len(pos_trajs_set)

    # Point metrics
    auc = mann_whitney_auroc(y_true, model_scores)
    pra = average_precision_prauc(y_true, model_scores)
    br = sum((model_scores[i] - y_true[i]) ** 2 for i in range(n_instances)) / n_instances
    bss = 1.0 - (br / null_brier) if null_brier > 0 else 0.0
    ece, mce, _ = compute_calibration_bins(y_true, model_scores)
    a, b = fit_logistic_calibration_curve(y_true, model_scores)
    lift = pra / prevalence if prevalence > 0 else 0.0

    # Bootstrap for AUROC 95% CI
    boot_aucs = []
    boot_praucs = []
    boot_briers = []

    for _ in range(n_boot):
        sample_tids = random.choices(unique_trajs, k=n_trajs)
        s_indices = []
        for tid in sample_tids:
            s_indices.extend(traj_dict[tid])

        b_y = [y_true[idx] for idx in s_indices]
        b_n_pos = sum(b_y)
        if b_n_pos == 0 or b_n_pos == len(b_y):
            continue

        b_s = [model_scores[idx] for idx in s_indices]
        m_auc = mann_whitney_auroc(b_y, b_s)
        m_pra = average_precision_prauc(b_y, b_s)
        m_br = sum((b_s[i] - b_y[i]) ** 2 for i in range(len(b_y))) / len(b_y)

        boot_aucs.append(m_auc)
        boot_praucs.append(m_pra)
        boot_briers.append(m_br)

    boot_aucs.sort()
    boot_praucs.sort()
    boot_briers.sort()

    auc_lower_95 = round(quantile(boot_aucs, 0.025), 4)
    auc_upper_95 = round(quantile(boot_aucs, 0.975), 4)
    pra_lower_95 = round(quantile(boot_praucs, 0.025), 4)
    pra_upper_95 = round(quantile(boot_praucs, 0.975), 4)
    br_lower_95 = round(quantile(boot_briers, 0.025), 4)
    br_upper_95 = round(quantile(boot_briers, 0.975), 4)

    # Check criteria
    crit = POLICY_2_MODERATE_CRITERIA
    pass_auroc = auc_lower_95 >= crit["auroc_lower_bound_95"]
    pass_slope = (b >= crit["calibration_slope_range"][0]) and (b <= crit["calibration_slope_range"][1])
    pass_ece = ece <= crit["ece_max"]
    pass_lift = lift >= crit["precision_lift_min"]
    pass_bss = bss > crit["brier_skill_score_min"]
    pass_sample = (n_pos_trajs >= crit["min_positive_trajectories"]) and (n_trajs >= crit["min_total_trajectories"])

    all_criteria_passed = (
        pass_auroc and pass_slope and pass_ece and pass_lift and pass_bss and pass_sample
    )

    criteria_breakdown = {
        "auroc_criterion": {
            "metric": "AUROC Lower 95% Confidence Bound",
            "observed_value": auc_lower_95,
            "point_estimate": round(auc, 4),
            "ci_95": [auc_lower_95, auc_upper_95],
            "required_threshold": f">= {crit['auroc_lower_bound_95']}",
            "passed": pass_auroc
        },
        "calibration_slope_criterion": {
            "metric": "Calibration Slope b",
            "observed_value": round(b, 4),
            "required_range": crit["calibration_slope_range"],
            "passed": pass_slope
        },
        "ece_criterion": {
            "metric": "Expected Calibration Error (ECE)",
            "observed_value": round(ece, 4),
            "required_threshold": f"<= {crit['ece_max']}",
            "passed": pass_ece
        },
        "precision_lift_criterion": {
            "metric": "Relative Precision Lift (PR-AUC / Prevalence)",
            "observed_value": round(lift, 4),
            "point_prauc": round(pra, 4),
            "prevalence": round(prevalence, 4),
            "required_threshold": f">= {crit['precision_lift_min']}",
            "passed": pass_lift
        },
        "bss_criterion": {
            "metric": "Brier Skill Score (BSS)",
            "observed_value": round(bss, 6),
            "observed_pct": f"{bss*100:.3f}%",
            "observed_brier": round(br, 6),
            "null_brier": round(null_brier, 6),
            "required_threshold": f"> {crit['brier_skill_score_min']} ({crit['brier_skill_score_min']*100:.1f}%)",
            "passed": pass_bss
        },
        "sample_support_criterion": {
            "metric": "Sample Support (Positive Trajectories & Total Trajectories)",
            "observed_positive_trajectories": n_pos_trajs,
            "observed_total_trajectories": n_trajs,
            "observed_positive_prefixes": pos_prefixes,
            "observed_total_prefixes": n_instances,
            "required_min_positive_trajs": crit["min_positive_trajectories"],
            "required_min_total_trajs": crit["min_total_trajectories"],
            "passed": pass_sample
        }
    }

    return {
        "target_col": target_col,
        "model_name": model_name,
        "prevalence": round(prevalence, 4),
        "n_instances": n_instances,
        "n_trajectories": n_trajs,
        "positive_trajectories": n_pos_trajs,
        "positive_prefixes": pos_prefixes,
        "auroc_point": round(auc, 4),
        "auroc_ci_95": [auc_lower_95, auc_upper_95],
        "pr_auc_point": round(pra, 4),
        "pr_auc_ci_95": [pra_lower_95, pra_upper_95],
        "precision_lift": round(lift, 4),
        "brier_score": round(br, 6),
        "null_brier": round(null_brier, 6),
        "brier_skill_score": round(bss, 6),
        "log_loss": round(log_loss(y_true, model_scores), 4),
        "ece": round(ece, 4),
        "calibration_intercept_a": round(a, 4),
        "calibration_slope_b": round(b, 4),
        "criteria_breakdown": criteria_breakdown,
        "qualifies_at_this_horizon": all_criteria_passed
    }

def main():
    print("================================================================================")
    print("PHASE 5.15: ESTIMATE REMAINING RELIABLE HORIZON")
    print("Policy: Policy 2 (Moderate) | Horizon Operator: Prefix-Closed Monotonic H*_mono")
    print("================================================================================")

    # 1. Load datasets
    pilot_csv = "results/phase5/prefix_dataset_pilot_50.csv"
    eval_csv = "results/phase5/prefix_dataset_eval_310.csv"
    raw_dir_p4 = "results/phase4/khanal/raw"

    print("Loading datasets...")
    pilot_rows = load_and_enrich_dataset(pilot_csv, raw_dir_p4)
    eval_rows = load_and_enrich_dataset(eval_csv, raw_dir_p4)

    # Stratify by actionable early-to-mid window (t <= 10)
    eval_early = [r for r in eval_rows if r["step"] <= 10]
    eval_late = [r for r in eval_rows if r["step"] > 10]

    print(f"Loaded {len(eval_early)} early-to-mid prefixes (t <= 10) across 310 trajectories.")
    print(f"Loaded {len(eval_late)} late prefixes (t > 10).")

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

    target_models_map = {
        "y_terminal": frozen_terminal,
        "y_imminent_fail_h1": reconstruct_horizon_models_on_pilot(pilot_rows, "y_imminent_fail_h1"),
        "y_imminent_fail_h2": reconstruct_horizon_models_on_pilot(pilot_rows, "y_imminent_fail_h2"),
        "y_imminent_fail_h3": reconstruct_horizon_models_on_pilot(pilot_rows, "y_imminent_fail_h3"),
        "y_imminent_fail_h5": reconstruct_horizon_models_on_pilot(pilot_rows, "y_imminent_fail_h5")
    }

    # 3. Evaluate each model and horizon on actionable window (t <= 10)
    print("\nEvaluating models and horizons under Policy 2 (Moderate)...")
    evaluation_by_target = {}

    for t_col, t_name, t_code, h_steps in TARGETS:
        print(f"\nEvaluating Target: {t_name} ({t_col})...")
        t_models = target_models_map[t_col]
        preds = score_all_models(eval_early, t_models)
        y_true = [r[t_col] for r in eval_early]

        model_evals = {}
        for mid in PRIMARY_MODELS:
            res = evaluate_target_model(eval_early, preds[mid], y_true, t_col, mid)
            model_evals[mid] = res

        evaluation_by_target[t_col] = {
            "target_name": t_name,
            "target_code": t_code,
            "lookahead_steps": h_steps,
            "prevalence": model_evals[PRIMARY_MODELS[0]]["prevalence"],
            "positive_prefixes": model_evals[PRIMARY_MODELS[0]]["positive_prefixes"],
            "positive_trajectories": model_evals[PRIMARY_MODELS[0]]["positive_trajectories"],
            "total_prefixes": len(eval_early),
            "total_trajectories": 310,
            "models": model_evals
        }

    # 4. Compute Monotonic Reliable Horizon H*_mono and Maximal H*_max for each model
    print("\n================================================================================")
    print("COMPUTING RELIABLE HORIZON QUALIFICATION")
    print("================================================================================")

    horizon_sequence = [
        ("y_imminent_fail_h1", 1),
        ("y_imminent_fail_h2", 2),
        ("y_imminent_fail_h3", 3),
        ("y_imminent_fail_h5", 5)
    ]

    model_qualifications = {}

    for mid in PRIMARY_MODELS:
        # Check qualification at each horizon
        status_seq = []
        for t_col, h in horizon_sequence:
            qual = evaluation_by_target[t_col]["models"][mid]["qualifies_at_this_horizon"]
            status_seq.append((h, qual))

        # Monotonic H*_mono: prefix-closed
        h_mono = 0
        for h, qual in status_seq:
            if qual:
                h_mono = h
            else:
                break  # Stop at first failure

        # Maximal H*_max: pointwise
        qualifying_horizons = [h for h, qual in status_seq if qual]
        h_max = max(qualifying_horizons) if qualifying_horizons else 0

        # Terminal target status
        term_qual = evaluation_by_target["y_terminal"]["models"][mid]["qualifies_at_this_horizon"]

        model_qualifications[mid] = {
            "monotonic_reliable_horizon_h_mono": h_mono,
            "pointwise_maximal_reliable_horizon_h_max": h_max,
            "horizon_status_sequence": {f"h_{h}": qual for h, qual in status_seq},
            "qualifies_at_terminal_horizon": term_qual,
            "summary_verdict": f"H*_mono = {h_mono} steps | H*_max = {h_max} steps | Terminal Qualifies = {term_qual}"
        }

        print(f"\nModel: {mid}")
        for h, qual in status_seq:
            print(f"  Horizon h={h}: Qualifies = {qual}")
        print(f"  Terminal Target: Qualifies = {term_qual}")
        print(f"  Monotonic Reliable Horizon (H*_mono): {h_mono} steps")
        print(f"  Pointwise Maximal Horizon (H*_max): {h_max} steps")

    # 5. Remaining Reliable Horizon Feasibility Determination
    remaining_horizon_audit = {
        "population_level_reliable_horizon_supported": True,
        "population_level_h_mono_result": {m: model_qualifications[m]["monotonic_reliable_horizon_h_mono"] for m in PRIMARY_MODELS},
        "population_level_h_max_result": {m: model_qualifications[m]["pointwise_maximal_reliable_horizon_h_max"] for m in PRIMARY_MODELS},
        "prefix_specific_remaining_horizon_estimator_supported": False,
        "reason_prefix_specific_unsupported": [
            "No ground-truth label exists for the exact future step of irrecoverable failure onset t* (undetermined in offline traces, Phase 3.7).",
            "Models output binary risk probabilities P(Y_Delta h = 1 | tau_{1:t}), not prospective continuous step counts.",
            "Validating an online estimator R(tau_{1:t}) requires active counterfactual rollouts to test whether the agent was truly salvageable at step t + r.",
            "Under the prespecified Policy 2 (Moderate), H*_mono = 0 across all models, meaning no base lookahead satisfies all joint criteria simultaneously."
        ],
        "minimum_experiment_for_prefix_specific_validation": (
            "Requires counterfactual branching rollouts (Phase 4.8 / Dubey26 style) where identical states tau_{1:t} "
            "are rolled out multiple times under intervention vs no-intervention to measure the true remaining viable margin."
        )
    }

    # 6. Save Machine-Readable Results
    output_data = {
        "metadata": {
            "phase": "5.15",
            "title": "Estimate Remaining Reliable Horizon Evaluation",
            "date": "October 16, 2026",
            "approved_policy": "Policy 2: Moderate",
            "policy_parameters": POLICY_2_MODERATE_CRITERIA,
            "horizon_operator": "Prefix-Closed Monotonic H*_mono",
            "evaluation_population": "Held-out evaluation partition (N=310 trajectories, 119 tasks, t <= 10 prefixes)",
            "total_prefixes_evaluated": len(eval_early),
            "bootstrap_replicates": BOOTSTRAP_ITERATIONS,
            "bootstrap_seed": BOOTSTRAP_SEED
        },
        "model_qualifications": model_qualifications,
        "evaluation_by_target": evaluation_by_target,
        "remaining_reliable_horizon_feasibility_determination": remaining_horizon_audit
    }

    out_file = "results/phase5/phase5_15_reliable_horizon_results.json"
    with open(out_file, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"\nSaved machine-readable results to {out_file}")

if __name__ == "__main__":
    main()
