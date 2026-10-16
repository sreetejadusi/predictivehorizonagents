#!/usr/bin/env python3
import json

with open("results/phase5/phase5_12_task_generalization_results.json") as f:
    d = json.load(f)

print("=== 1. Task Separation Audit ===")
for k, v in d["task_separation_audit"].items():
    print(f"  {k}: {v}")

print("\n=== 2. Detailed Performance on Strictly Unseen Tasks (Eval N=234, t <= 10, M=2,084) ===")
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

for t_col, t_name in targets:
    u_res = d["strictly_unseen_tasks_benchmark"][t_col]["early_to_mid_t_le_10"]
    s_res = d["seen_tasks_benchmark"][t_col]["early_to_mid_t_le_10"]
    print(f"\n--- Target: {t_name} | Unseen Prev: {u_res['prevalence']:.1%} ({u_res['positive_count']}/{u_res['n_instances']}) | Seen Prev: {s_res['prevalence']:.1%} ({s_res['positive_count']}/{s_res['n_instances']}) ---")
    hdr = f"{'Model':<30} | {'Unseen AUROC [95% CI]':<24} | {'Seen AUROC [95% CI]':<24} | {'AUROC Gap':<10} | {'Unseen PR-AUC':<14} | {'Unseen Brier':<12}"
    print(hdr)
    print("-" * len(hdr))
    for m in models:
        um = u_res["models"][m]
        sm = s_res["models"][m]
        u_auc = f"{um['auroc']:.4f} [{um['auroc_ci_95'][0]:.4f}, {um['auroc_ci_95'][1]:.4f}]"
        s_auc = f"{sm['auroc']:.4f} [{sm['auroc_ci_95'][0]:.4f}, {sm['auroc_ci_95'][1]:.4f}]"
        gap = f"{um['auroc'] - sm['auroc']:+.4f}"
        pra = f"{um['pr_auc']:.4f}"
        br = f"{um['brier_score']:.4f}"
        print(f"{m:<30} | {u_auc:<24} | {s_auc:<24} | {gap:<10} | {pra:<14} | {br:<12}")

print("\n=== 3. Paired Differences on Strictly Unseen Tasks (t <= 10) ===")
for t_col, t_name in targets:
    u_res = d["strictly_unseen_tasks_benchmark"][t_col]["early_to_mid_t_le_10"]
    print(f"\n--- Target: {t_name} (Unseen N=234) ---")
    for m in ["M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]:
        um = u_res["models"][m]
        d_b8 = um["paired_delta_vs_B8"]
        d_b3 = um["paired_delta_vs_B3"]
        print(f"  {m:<30} | vs B8 Delta: {d_b8['delta_auroc']:+.4f} [{d_b8['ci_95'][0]:+.4f}, {d_b8['ci_95'][1]:+.4f}] (Sig: {d_b8['statistically_significant']}) | vs B3 Delta: {d_b3['delta_auroc']:+.4f} [{d_b3['ci_95'][0]:+.4f}, {d_b3['ci_95'][1]:+.4f}] (Sig: {d_b3['statistically_significant']})")

print("\n=== 4. Difficulty-Controlled Generalization (Y_terminal, t <= 10) ===")
for lvl in [1, 2, 3, 4]:
    diff_data = d["difficulty_controlled_unseen_evaluation"][f"level_{lvl}"]
    u_lvl = diff_data["unseen"]
    s_lvl = diff_data["seen"]
    print(f"\n--- Difficulty Level {lvl} ---")
    print(f"  Unseen: N_trajs={u_lvl['n_trajectories']}, N_pref={u_lvl['n_instances']}, Prev={u_lvl['prevalence']:.1%}")
    print(f"  Seen:   N_trajs={s_lvl['n_trajectories']}, N_pref={s_lvl['n_instances']}, Prev={s_lvl['prevalence']:.1%}")
    for m in ["B8_context_plus_errors", "M2_Risk_Logistic_Interactions"]:
        u_m = u_lvl["models"].get(m, {})
        s_m = s_lvl["models"].get(m, {})
        u_auc = f"{u_m.get('auroc', 0.0):.4f}" if u_m else "N/A"
        s_auc = f"{s_m.get('auroc', 0.0):.4f}" if s_m else "N/A"
        print(f"    {m:<30}: Unseen AUROC={u_auc} | Seen AUROC={s_auc}")
