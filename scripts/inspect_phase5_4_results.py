#!/usr/bin/env python3
import json

with open("results/phase5/phase5_4_feature_analysis.json", "r") as f:
    d = json.load(f)

print("=== 1. FEATURE DISTRIBUTIONS ===")
print(f"{'Feature':22s} | {'Mean':7s} | {'Std':7s} | {'Median':7s} | {'IQR':7s} | {'Min':5s} | {'Max':5s} | {'Outlier%':8s} | {'Zero%':6s}")
print("-" * 90)
for feat, stats in d["feature_distributions"].items():
    print(f"{feat:22s} | {stats['mean']:7.2f} | {stats['std']:7.2f} | {stats['median']:7.2f} | {stats['iqr']:7.2f} | {stats['min']:5.1f} | {stats['max']:5.1f} | {stats['outlier_rate']*100:7.1f}% | {stats['sparsity_zero_rate']*100:5.1f}%")

print("\n=== 2. BIVARIATE ASSOCIATIONS WITH TARGETS ===")
targets = d["metadata"]["targets_analyzed"]
core_feats = d["metadata"]["core_features"]
print(f"{'Feature':22s} | {'Y_term AUC':10s} | {'Y_h1 AUC':9s} | {'Y_h3 AUC':9s} | {'Y_h5 AUC':9s} | {'Y_casc AUC':10s}")
print("-" * 80)
for feat in core_feats:
    y_term = d["bivariate_associations"]["y_terminal"][feat]["auroc"]
    y_h1 = d["bivariate_associations"]["y_imminent_fail_h1"][feat]["auroc"]
    y_h3 = d["bivariate_associations"]["y_imminent_fail_h3"][feat]["auroc"]
    y_h5 = d["bivariate_associations"]["y_imminent_fail_h5"][feat]["auroc"]
    y_casc = d["bivariate_associations"]["y_uncorrected_cascade"][feat]["auroc"]
    print(f"{feat:22s} | {y_term:10.4f} | {y_h1:9.4f} | {y_h3:9.4f} | {y_h5:9.4f} | {y_casc:10.4f}")

print("\n=== 3. STEP WINDOW STRATIFICATION (t <= 10 vs t > 10) ===")
bins = d["step_stratification_and_budget_ceiling"]["step_window_stratification"]
print("Target: Y_imminent_fail_h3")
print(f"{'Feature':22s} | {'Early-to-Mid (t<=10) AUC':24s} | {'Late (t>10) AUC':16s} | {'Full Dataset AUC':16s}")
print("-" * 85)
for feat in core_feats:
    auc_early = bins["early_to_mid_t_le_10"]["targets"]["y_imminent_fail_h3"]["features"][feat]["auroc"]
    auc_late = bins["late_t_gt_10"]["targets"]["y_imminent_fail_h3"]["features"][feat]["auroc"]
    auc_full = d["bivariate_associations"]["y_imminent_fail_h3"][feat]["auroc"]
    print(f"{feat:22s} | {auc_early:24.4f} | {auc_late:16.4f} | {auc_full:16.4f}")

print("\nTarget: Y_terminal")
print(f"{'Feature':22s} | {'Early (1-5) AUC':16s} | {'Mid (6-10) AUC':15s} | {'Late (11-15) AUC':17s}")
print("-" * 75)
for feat in core_feats:
    auc_e = bins["early_steps_1_to_5"]["targets"]["y_terminal"]["features"][feat]["auroc"]
    auc_m = bins["mid_steps_6_to_10"]["targets"]["y_terminal"]["features"][feat]["auroc"]
    auc_l = bins["late_steps_11_to_15"]["targets"]["y_terminal"]["features"][feat]["auroc"]
    print(f"{feat:22s} | {auc_e:16.4f} | {auc_m:15.4f} | {auc_l:17.4f}")

print("\n=== 4. SINGLE STEP CROSS-SECTIONAL MILESTONES ===")
cross = d["step_stratification_and_budget_ceiling"]["single_step_cross_sectional"]
for s in [2, 4, 6, 8, 10, 12, 14]:
    skey = f"step_{s}"
    sdata = cross[skey]
    print(f"Step {s:2d} (N={sdata['n_trajectories']:3d}): Y_term prev={sdata['y_term_prev']:.3f}, Y_h3 prev={sdata['y_h3_prev']:.3f} | cum_errors AUC(term)={sdata['cum_errors_auc_term']:.4f}, AUC(h3)={sdata['cum_errors_auc_h3']:.4f}")

print("\n=== 5. TASK DIFFICULTY STRATIFICATION ===")
diff = d["task_difficulty_stratification"]
for lvl in [1, 2, 3, 4]:
    dkey = f"difficulty_lvl_{lvl}"
    ddata = diff[dkey]
    print(f"Difficulty Level {lvl}: N_trajs={ddata['n_trajectories']}, N_prefixes={ddata['n_prefixes']}, FailRate={ddata['terminal_failure_rate']:.3f}")
    for f in ["cum_errors", "rep_streak", "input_tokens"]:
        print(f"   {f:18s}: mean={ddata['features'][f]['mean_val']:.2f}, AUC={ddata['features'][f]['auroc']:.4f}")
