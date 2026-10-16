#!/usr/bin/env python3
import json

with open("results/phase5/phase5_8_future_failure_evaluation.json", "r") as f:
    d = json.load(f)

print("=== Phase 5.8 Machine-Readable Evaluation Overview ===")
print("Keys:", list(d.keys()))

print("\n--- 1. Primary Terminal Failure Target (eval_310) ---")
prim = d["primary_terminal_failure_evaluation"]
for part in ["full_evaluation_310", "actionable_early_to_mid_t_le_10", "late_steps_t_gt_10", "phase3_generalization_120"]:
    sub = prim[part]
    print(f"\nPartition: {part} (N={sub['n_instances']}, Trajs={sub['n_trajectories']}, Prev={sub['prevalence']:.4f})")
    for mid in ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
        m = sub["methods"][mid]
        print(f"  {mid:30s}: AUROC={m['auroc']:.4f} {m['auroc_ci_95']} | PR-AUC={m['pr_auc']:.4f} | Brier={m['brier_score']:.4f} | W-AUC={m['weighted_auroc']:.4f} | Traj-AUC={m['trajectory_level_auroc']:.4f}")

print("\n--- 2. Secondary Horizon Targets Evaluation ---")
horiz = d["secondary_horizon_targets_evaluation"]
for h in ["y_imminent_fail_h1", "y_imminent_fail_h2", "y_imminent_fail_h3", "y_imminent_fail_h5"]:
    print(f"\nHorizon: {h}")
    for split in ["full_eval", "early_to_mid_t_le_10", "late_t_gt_10"]:
        sub = horiz[h][split]
        print(f"  Split: {split:25s} (N={sub['n_instances']}, Prev={sub['prevalence']:.4f})")
        for mid in ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
            m = sub["methods"][mid]
            print(f"    {mid:30s}: AUROC={m['auroc']:.4f} {m['auroc_ci_95']} | PR-AUC={m['pr_auc']:.4f} | Brier={m['brier_score']:.4f}")

print("\n--- 3. Fixed Step Milestones ---")
fs = d["fixed_step_cross_sectional_evaluation"]
for step, sdata in fs.items():
    print(f"{step} (N={sdata['n_trajectories']}, FailRate={sdata['failure_rate']:.3f}):")
    for mid in ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
        m = sdata["methods"][mid]
        print(f"  {mid:30s}: AUROC={m['auroc']:.4f}, PR-AUC={m['pr_auc']:.4f}, Brier={m['brier']:.4f}")

print("\n--- 4. Task Difficulty Breakdown ---")
td = d["task_difficulty_breakdown"]
for lvl, ldata in td.items():
    print(f"{lvl} (N_pref={ldata['n_prefixes']}, N_trajs={ldata['n_trajectories']}, FailRate={ldata['failure_rate']:.3f}):")
    for mid in ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
        m = ldata["methods"][mid]
        print(f"  {mid:30s}: AUROC={m['auroc']:.4f}, PR-AUC={m['pr_auc']:.4f}, Brier={m['brier']:.4f}")
