#!/usr/bin/env python3
import json

with open("results/phase5/phase5_6_baseline_results.json", "r") as f:
    data = json.load(f)

print("================================================================================")
print("PHASE 5.6 BASELINE RESULTS INSPECTION")
print("================================================================================")

benchmarks = data["target_benchmarks"]

for tgt in ["y_terminal", "y_imminent_fail_h3", "y_imminent_fail_h1"]:
    tb = benchmarks[tgt]
    print(f"\n>>> TARGET: {tgt} <<<")
    for part_name, part_label in [
        ("eval_full_t_1_to_15", "Full Eval (t in 1..15)"),
        ("eval_early_to_mid_t_le_10", "Early-to-Mid (t <= 10)"),
        ("eval_late_t_gt_10", "Late Steps (t > 10)"),
        ("generalization_phase3_120", "Phase 3 Benchmark (N=120)")
    ]:
        part_data = tb[part_name]
        print(f"\n--- Partition: {part_label} (N_trajs={part_data['n_trajectories']}, N_pref={part_data['n_prefixes']}, Prev={part_data['prevalence']:.4f}) ---")
        print(f"{'Baseline':25s} | {'AUROC':7s} | {'95% CI':18s} | {'PR-AUC':7s} | {'95% CI':18s} | {'Brier':7s}")
        print("-" * 88)
        for bid, binfo in part_data["baselines"].items():
            if bid in ["B0_prevalence", "B1_difficulty", "B2_budget_fraction", "B3_context_combined", "B4_cum_errors", "B8_context_plus_errors", "B9_context_plus_all_errors"]:
                auc = binfo["auroc"]
                auc_ci = str(binfo["auroc_ci_95"])
                pr = binfo["pr_auc"]
                pr_ci = str(binfo["pr_auc_ci_95"])
                brier = binfo["brier_score"]
                print(f"{bid:25s} | {auc:7.4f} | {auc_ci:18s} | {pr:7.4f} | {pr_ci:18s} | {brier:7.4f}")
        
        pair = part_data["paired_behavioral_incremental_test"]
        print(f"Paired ΔAUROC (B8 - B3): {pair['delta_auroc']:+.4f} {pair['delta_auroc_ci_95']} (p<0.05: {pair['statistically_significant_at_p05']})")
