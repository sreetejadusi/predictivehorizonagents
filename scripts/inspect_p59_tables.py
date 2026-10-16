#!/usr/bin/env python3
import json

with open("results/phase5/phase5_9_calibration_results.json") as f:
    d = json.load(f)

methods = ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]

print("\n=== Platt Recalibration Assessment on Eval (N=310) ===")
hdr = f"{'Model':<30} | {'Raw Brier':<10} | {'Recal Brier':<12} | {'Raw ECE':<8} | {'Recal ECE':<10} | {'Raw Slope':<10} | {'Recal Slope':<12}"
print(hdr)
print("-" * len(hdr))
for m in methods:
    raw = d["primary_benchmark_eval_310"]["methods"][m]
    rec = d["recalibration_assessment"]["evaluation_set_recalibrated"][m]
    print(f"{m:<30} | {raw['brier_score']:10.4f} | {rec['brier_score']:12.4f} | {raw['ece']:8.4f} | {rec['ece']:10.4f} | {raw['calibration_slope_b']:10.4f} | {rec['calibration_slope_b']:12.4f}")

print("\n=== Platt Recalibration Assessment on Phase 3 (N=120) ===")
print(hdr)
print("-" * len(hdr))
for m in methods:
    raw = d["generalization_benchmark_phase3_120"]["methods"][m]
    rec = d["recalibration_assessment"]["phase3_benchmark_recalibrated"][m]
    print(f"{m:<30} | {raw['brier_score']:10.4f} | {rec['brier_score']:12.4f} | {raw['ece']:8.4f} | {rec['ece']:10.4f} | {raw['calibration_slope_b']:10.4f} | {rec['calibration_slope_b']:12.4f}")

print("\n=== Stratification: Early-to-Mid (t <= 10) vs Late (t > 10) ===")
hdr_strat = f"{'Model':<30} | {'Early Brier':<12} | {'Early ECE':<10} | {'Early Slope':<12} | {'Late Brier':<12} | {'Late ECE':<10} | {'Late Slope':<12}"
print(hdr_strat)
print("-" * len(hdr_strat))
for m in methods:
    e_res = d["stratification_early_mid_t_le_10"]["methods"][m]
    l_res = d["stratification_late_t_gt_10"]["methods"][m]
    print(f"{m:<30} | {e_res['brier_score']:12.4f} | {e_res['ece']:10.4f} | {e_res['calibration_slope_b']:12.4f} | {l_res['brier_score']:12.4f} | {l_res['ece']:10.4f} | {l_res['calibration_slope_b']:12.4f}")

print("\n=== Task Difficulty Breakdown on Eval (N=310) ===")
hdr_diff = f"{'Model':<30} | {'L1 Brier':<9} | {'L1 ECE':<8} | {'L2 Brier':<9} | {'L2 ECE':<8} | {'L3 Brier':<9} | {'L3 ECE':<8} | {'L4 Brier':<9} | {'L4 ECE':<8}"
print(hdr_diff)
print("-" * len(hdr_diff))
for m in methods:
    l1 = d["stratification_task_difficulty"]["level_1"]["methods"][m]
    l2 = d["stratification_task_difficulty"]["level_2"]["methods"][m]
    l3 = d["stratification_task_difficulty"]["level_3"]["methods"][m]
    l4 = d["stratification_task_difficulty"]["level_4"]["methods"][m]
    print(f"{m:<30} | {l1['brier_score']:9.4f} | {l1['ece']:8.4f} | {l2['brier_score']:9.4f} | {l2['ece']:8.4f} | {l3['brier_score']:9.4f} | {l3['ece']:8.4f} | {l4['brier_score']:9.4f} | {l4['ece']:8.4f}")

print("\n=== Horizon Targets Calibration (t <= 10): Horizon Models vs Naive Cross-Target Transfer ===")
for h in ["y_imminent_fail_h1", "y_imminent_fail_h2", "y_imminent_fail_h3", "y_imminent_fail_h5"]:
    h_cal = d["horizon_bounded_calibration_t_le_10"][h]
    h_cross = d["horizon_cross_target_transfer_naive_t_le_10"][h]
    print(f"\n--- Target: {h} (t <= 10, Prevalence = {h_cal['prevalence']:.4f}) ---")
    hdr_h = f"{'Model':<30} | {'Trained Brier':<14} | {'Trained ECE':<12} | {'Trained Slope':<14} | {'Naive Brier':<12} | {'Naive ECE':<10}"
    print(hdr_h)
    print("-" * len(hdr_h))
    for m in methods:
        t_m = h_cal["methods"][m]
        n_m = h_cross["methods"][m]
        print(f"{m:<30} | {t_m['brier_score']:14.4f} | {t_m['ece']:12.4f} | {t_m['calibration_slope_b']:14.4f} | {n_m['brier_score']:12.4f} | {n_m['ece']:10.4f}")
