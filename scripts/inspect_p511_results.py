#!/usr/bin/env python3
import json

with open("results/phase5/phase5_11_horizon_evaluation_results.json") as f:
    d = json.load(f)

targets = [
    ("y_terminal", "Terminal Failure"),
    ("y_imminent_fail_h1", "Horizon h=1"),
    ("y_imminent_fail_h2", "Horizon h=2"),
    ("y_imminent_fail_h3", "Horizon h=3"),
    ("y_imminent_fail_h5", "Horizon h=5")
]

models = [
    "B3_context_combined",
    "B8_context_plus_errors",
    "M1_Risk_Logistic_L2",
    "M2_Risk_Logistic_Interactions",
    "M3_Risk_Decision_Tree"
]

print("=== 1. Primary Benchmark (Eval N=310, Early-to-Mid Steps t <= 10, M=2,744) ===")
for t_col, t_name in targets:
    t_res = d["primary_evaluation_partition_310"][t_col]["early_to_mid_t_le_10"]
    print(f"\n--- Target: {t_name} ({t_col}) | Prev: {t_res['prevalence']:.4f} ({t_res['positive_count']}/{t_res['n_instances']}) ---")
    hdr = f"{'Model':<30} | {'AUROC [95% CI]':<22} | {'PR-AUC [95% CI]':<22} | {'Brier':<8} | {'ECE':<8} | {'Slope b':<8} | {'M2-B8 Delta [CI]':<24}"
    print(hdr)
    print("-" * len(hdr))
    for m in models:
        mr = t_res["models"][m]
        auc_str = f"{mr['auroc']:.4f} [{mr['auroc_ci_95'][0]:.4f}, {mr['auroc_ci_95'][1]:.4f}]"
        pra_str = f"{mr['pr_auc']:.4f} [{mr['pr_auc_ci_95'][0]:.4f}, {mr['pr_auc_ci_95'][1]:.4f}]"
        br = f"{mr['brier_score']:.4f}"
        ec = f"{mr['ece']:.4f}"
        sl = f"{mr['calibration_slope_b']:.4f}"
        d_b8 = mr["paired_delta_vs_B8"]
        d_str = f"{d_b8['delta_auroc']:+.4f} [{d_b8['auroc_ci_95'][0]:+.4f}, {d_b8['auroc_ci_95'][1]:+.4f}]"
        print(f"{m:<30} | {auc_str:<22} | {pra_str:<22} | {br:<8} | {ec:<8} | {sl:<8} | {d_str:<24}")

print("\n=== 2. Late Prefix Window (Eval N=310, t > 10, M=812) ===")
for t_col, t_name in targets:
    t_res = d["primary_evaluation_partition_310"][t_col]["late_t_gt_10"]
    deg = t_res["degeneration"]
    print(f"\n--- Target: {t_name} | Prev: {t_res['prevalence']:.4f} | Match Terminal: {deg['matches_terminal_pct']:.1f}% | Cap Binding: {deg['cap_binding_pct']:.1f}% ---")
    for m in ["B3_context_combined", "B8_context_plus_errors", "M2_Risk_Logistic_Interactions"]:
        mr = t_res["models"][m]
        print(f"  {m:<30} | AUROC: {mr['auroc']:.4f} [{mr['auroc_ci_95'][0]:.4f}, {mr['auroc_ci_95'][1]:.4f}] | PR-AUC: {mr['pr_auc']:.4f} | Brier: {mr['brier_score']:.4f}")

print("\n=== 3. Generalization Benchmark on Phase 3 (N=120, Early-to-Mid Steps t <= 10, M=1,033) ===")
for t_col, t_name in targets:
    t_res = d["generalization_benchmark_phase3_120"][t_col]["early_to_mid_t_le_10"]
    print(f"\n--- Target: {t_name} ({t_col}) | Prev: {t_res['prevalence']:.4f} ({t_res['positive_count']}/{t_res['n_instances']}) ---")
    for m in ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions"]:
        mr = t_res["models"][m]
        print(f"  {m:<30} | AUROC: {mr['auroc']:.4f} [{mr['auroc_ci_95'][0]:.4f}, {mr['auroc_ci_95'][1]:.4f}] | PR-AUC: {mr['pr_auc']:.4f} | Brier: {mr['brier_score']:.4f}")
