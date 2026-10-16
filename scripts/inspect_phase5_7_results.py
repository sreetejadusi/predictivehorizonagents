#!/usr/bin/env python3
import json

with open("results/phase5/phase5_7_risk_models_results.json", "r") as f:
    d = json.load(f)

print("=== 1. FITTED MODEL PARAMETERS & CV SELECTIONS ===")
print("CV Selections:")
print(json.dumps(d["hyperparameter_selection_5fold_task_cv"], indent=2))
print("\nModel Parameters:")
print("M1 Weights (Bias + 8 features):", d["fitted_model_parameters"]["M1_Risk_Logistic_L2"]["weights"])
print("Features:", d["fitted_model_parameters"]["M1_Risk_Logistic_L2"]["features"])
print("M2 Weights (Bias + 11 features):", d["fitted_model_parameters"]["M2_Risk_Logistic_Interactions"]["weights"])
print("Features:", d["fitted_model_parameters"]["M2_Risk_Logistic_Interactions"]["features"])
print("M3 Tree Structure:", json.dumps(d["fitted_model_parameters"]["M3_Risk_Decision_Tree"]["tree_structure"], indent=2))

print("\n=== 2. PRIMARY TERMINAL FAILURE EVALUATION ACROSS PARTITIONS ===")
for part_name, part_label in [
    ("full_unseen_trajectories_eval_310", "Full Unseen Trajectories (N=310, M=3556)"),
    ("strictly_unseen_tasks_eval_234", "Strictly Unseen Tasks (N=234, M=2693, 78 tasks)"),
    ("seen_tasks_unseen_trajectories_eval_76", "Seen Tasks / Unseen Trajectories (N=76, M=863, 41 tasks)"),
    ("early_to_mid_steps_t_le_10", "Early-to-Mid Steps (t <= 10, M=2744)"),
    ("late_steps_t_gt_10", "Late Steps (t > 10, M=812)"),
    ("out_of_distribution_phase3_120", "Phase 3 Out-of-Distribution (N=120, M=1358)")
]:
    pdata = d["primary_terminal_failure_benchmark"][part_name]
    print(f"\n--- {part_label} (Prev={pdata['prevalence']:.4f}) ---")
    print(f"{'Model':30s} | {'AUROC':7s} | {'95% CI':18s} | {'PR-AUC':7s} | {'Brier':7s} | {'W-AUC':7s} | {'Traj-AUC':8s} | {'Δ vs B3':16s} | {'Δ vs B8':16s}")
    print("-" * 130)
    for mid, minfo in pdata["models"].items():
        if mid in ["B1_difficulty", "B3_context_combined", "B4_cum_errors", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
            auc = minfo["auroc"]
            auc_ci = str(minfo["auroc_ci_95"])
            pr = minfo["pr_auc"]
            brier = minfo["brier_score"]
            w_auc = minfo["weighted_auroc"]
            t_auc = minfo["trajectory_level_auroc"]
            d_b3 = f"{minfo['paired_delta_vs_B3']['delta_auroc']:+.3f} {minfo['paired_delta_vs_B3']['ci_95']}"
            d_b8 = f"{minfo['paired_delta_vs_B8']['delta_auroc']:+.3f} {minfo['paired_delta_vs_B8']['ci_95']}"
            print(f"{mid:30s} | {auc:7.4f} | {auc_ci:18s} | {pr:7.4f} | {brier:7.4f} | {w_auc:7.4f} | {t_auc:8.4f} | {d_b3:16s} | {d_b8:16s}")

print("\n=== 3. FIXED-STEP CROSS-SECTIONAL METRICS ===")
for skey, sdata in d["fixed_step_cross_sectional_evaluation"].items():
    print(f"\n--- {skey} (N={sdata['n_trajectories']}, FailRate={sdata['failure_rate']:.3f}) ---")
    for mid in ["B1_difficulty", "B3_context_combined", "B4_cum_errors", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
        print(f"  {mid:30s}: AUROC={sdata['models'][mid]['auroc']:.4f}, PR-AUC={sdata['models'][mid]['pr_auc']:.4f}, Brier={sdata['models'][mid]['brier']:.4f}")

print("\n=== 4. TASK DIFFICULTY BREAKDOWN ===")
for lkey, ldata in d["task_difficulty_breakdown"].items():
    print(f"\n--- {lkey} (N_trajs={ldata['n_trajectories']}, N_pref={ldata['n_prefixes']}, FailRate={ldata['failure_rate']:.3f}) ---")
    for mid in ["B3_context_combined", "B4_cum_errors", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
        print(f"  {mid:30s}: AUROC={ldata['models'][mid]['auroc']:.4f}, PR-AUC={ldata['models'][mid]['pr_auc']:.4f}, Brier={ldata['models'][mid]['brier']:.4f}")

print("\n=== 5. SECONDARY HORIZON TARGETS (Y_Δ1, Y_Δ3) ===")
for h_target in ["y_imminent_fail_h1", "y_imminent_fail_h3"]:
    hdata = d["secondary_horizon_targets_benchmark"][h_target]
    print(f"\n>>> Target: {h_target} <<<")
    for s_name, s_label in [("full_eval", "Full Eval"), ("early_to_mid_t_le_10", "Early-to-Mid (t <= 10)"), ("late_t_gt_10", "Late (t > 10)")]:
        sub = hdata[s_name]
        print(f"--- {s_label} (Prev={sub['prevalence']:.4f}) ---")
        for mid in ["B2_budget_fraction", "B4_cum_errors", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
            m = sub["models"][mid]
            print(f"  {mid:30s}: AUROC={m['auroc']:.4f} {m['auroc_ci_95']} | PR-AUC={m['pr_auc']:.4f} | Brier={m['brier_score']:.4f}")
