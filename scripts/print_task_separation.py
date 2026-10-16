#!/usr/bin/env python3
import json

with open("results/phase5/phase5_7_risk_models_results.json", "r") as f:
    d = json.load(f)

print("==========================================================================================")
print("TASK-LEVEL SEPARATION AUDIT: UNSEEN TASKS vs SEEN TASKS vs PHASE 3")
print("==========================================================================================")
for part_name, part_label in [
    ("strictly_unseen_tasks_eval_234", "Strictly Unseen Tasks (N=234, M=2696, 78 tasks)"),
    ("seen_tasks_unseen_trajectories_eval_76", "Seen Tasks / Unseen Trajectories (N=76, M=860, 41 tasks)"),
    ("full_unseen_trajectories_eval_310", "Full Unseen Trajectories (N=310, M=3556, 119 tasks)"),
    ("out_of_distribution_phase3_120", "Phase 3 Out-of-Distribution (N=120, M=1358, 120 tasks)")
]:
    pdata = d["primary_terminal_failure_benchmark"][part_name]
    print(f"\n--- {part_label} (Prev={pdata['prevalence']:.4f}) ---")
    print(f"{'Model':30s} | {'AUROC':7s} | {'95% CI':18s} | {'PR-AUC':7s} | {'Brier':7s} | {'W-AUC':7s} | {'Traj-AUC':8s}")
    print("-" * 105)
    for mid in ["B1_difficulty", "B3_context_combined", "B4_cum_errors", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
        minfo = pdata["models"][mid]
        auc = minfo["auroc"]
        auc_ci = str(minfo["auroc_ci_95"])
        pr = minfo["pr_auc"]
        brier = minfo["brier_score"]
        w_auc = minfo["weighted_auroc"]
        t_auc = minfo["trajectory_level_auroc"]
        print(f"{mid:30s} | {auc:7.4f} | {auc_ci:18s} | {pr:7.4f} | {brier:7.4f} | {w_auc:7.4f} | {t_auc:8.4f}")
