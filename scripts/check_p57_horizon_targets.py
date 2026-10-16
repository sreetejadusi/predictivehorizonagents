#!/usr/bin/env python3
import json

with open("results/phase5/phase5_7_risk_models_results.json", "r") as f:
    d = json.load(f)

print("Top keys:", list(d.keys()))
print("Secondary horizon targets:", list(d.get("secondary_horizon_targets_benchmark", {}).keys()))

for h in ["y_imminent_fail_h1", "y_imminent_fail_h2", "y_imminent_fail_h3", "y_imminent_fail_h5"]:
    h_data = d["secondary_horizon_targets_benchmark"][h]
    print(f"\nTarget {h}:")
    for split in ["full_eval", "early_to_mid_t_le_10", "late_t_gt_10"]:
        sub = h_data[split]
        print(f"  Split: {split:25s} | N={sub['n_instances']:4d} | Prev={sub['prevalence']:.4f}")
        for mid in ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
            if mid in sub["models"]:
                m = sub["models"][mid]
                print(f"    {mid:30s}: AUROC={m['auroc']:.4f} {m['auroc_ci_95']} | PR-AUC={m['pr_auc']:.4f}")
