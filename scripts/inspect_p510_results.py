#!/usr/bin/env python3
import json

with open("results/phase5/phase5_10_lead_time_results.json") as f:
    d = json.load(f)

models = ["B3_context_combined", "B8_context_plus_errors", "M1_Risk_Logistic_L2", "M2_Risk_Logistic_Interactions", "M3_Risk_Decision_Tree"]

print("=== 1. Primary Benchmark Lead Time at Canonical tau = 0.50 (Eval N=310, Fail=167, Succ=143) ===")
hdr = f"{'Model':<30} | {'Warned Fail':<12} | {'Actionable':<12} | {'Missed Fail':<12} | {'False Alarm':<12} | {'Mean Lead (st)':<14} | {'Med Lead (st)':<14} | {'Mean Lead (s)':<14}"
print(hdr)
print("-" * len(hdr))
for m in models:
    s = d["primary_benchmark_lead_time_tau_050"][m]
    wf = f"{s['warned_failed_count']}/167 ({s['warning_coverage_failed_pct']:.1f}%)"
    act = f"{s['actionable_warned_before_term_count']}/167 ({s['actionable_coverage_pct']:.1f}%)"
    mf = f"{s['missed_failed_count']}/167 ({s['missed_failed_pct']:.1f}%)"
    fa = f"{s['false_warning_count_succ']}/143 ({s['false_warning_rate_pct']:.1f}%)"
    ml = f"{s['lead_time_steps']['mean']:.2f} [{s['bootstrap_ci_95']['mean_lead_steps_ci_95'][0]:.2f}, {s['bootstrap_ci_95']['mean_lead_steps_ci_95'][1]:.2f}]"
    medl = f"{s['lead_time_steps']['median']:.1f} (IQR {s['lead_time_steps']['iqr']:.1f})"
    mls = f"{s['lead_time_seconds']['mean']:.1f}s"
    print(f"{m:<30} | {wf:<12} | {act:<12} | {mf:<12} | {fa:<12} | {ml:<14} | {medl:<14} | {mls:<14}")

print("\n=== 2. Paired Clustered Comparisons vs B3 and vs B8 (tau = 0.50) ===")
for m in models:
    b = d["primary_benchmark_lead_time_tau_050"][m]["bootstrap_ci_95"]
    db3 = b["paired_delta_lead_vs_B3"]
    db8 = b["paired_delta_lead_vs_B8"]
    print(f"{m:<30} | Delta Lead vs B3: {db3['mean_delta']:+.2f} st [{db3['ci_95'][0]:+.2f}, {db3['ci_95'][1]:+.2f}] | Delta Lead vs B8: {db8['mean_delta']:+.2f} st [{db8['ci_95'][0]:+.2f}, {db8['ci_95'][1]:+.2f}]")

print("\n=== 3. First Warning Step Stats (tau = 0.50) ===")
for m in models:
    fw = d["primary_benchmark_lead_time_tau_050"][m]["first_warning_step_stats"]
    hist = d["primary_benchmark_lead_time_tau_050"][m]["first_warning_step_histogram"]
    print(f"{m:<30} | Mean Step: {fw['mean']:.2f} | Med Step: {fw['median']:.1f} | Q25: {fw['q25']:.1f} | Q75: {fw['q75']:.1f} | Step 1 Count: {hist['1']} | Step 2 Count: {hist['2']} | Step 3-5: {sum(hist[str(i)] for i in range(3,6))}")

print("\n=== 4. Secondary Benchmark at Phase 4 tau = 0.56 ===")
for m in models:
    s = d["secondary_benchmark_lead_time_tau_056"][m]
    print(f"{m:<30} | Coverage: {s['warning_coverage_failed_pct']:.1f}% | False Alarm: {s['false_warning_rate_pct']:.1f}% | Mean Lead: {s['lead_time_steps']['mean']:.2f} st | Med Lead: {s['lead_time_steps']['median']:.1f} st")

print("\n=== 5. Reactive Error Baselines (f_err >= 3, f_err >= 1) ===")
for rk in ["cum_errors_gte_1", "cum_errors_gte_3"]:
    s = d["reactive_error_baselines"][rk]
    print(f"{rk:<30} | Coverage: {s['warning_coverage_failed_pct']:.1f}% | False Alarm: {s['false_warning_rate_pct']:.1f}% | Mean Lead: {s['lead_time_steps']['mean']:.2f} st | Med Lead: {s['lead_time_steps']['median']:.1f} st | Mean Secs: {s['lead_time_seconds']['mean']:.1f}s")

print("\n=== 6. Horizon-Specific Proximity Warnings (tau = 0.50) ===")
for hk in ["h1_M2", "h1_B8", "h3_M2", "h3_B8", "h5_M2", "h5_B8"]:
    s = d["horizon_proximity_warnings_tau_050"][hk]
    print(f"{hk:<30} | Coverage: {s['warning_coverage_failed_pct']:.1f}% | False Alarm: {s['false_warning_rate_pct']:.1f}% | Mean Lead: {s['lead_time_steps']['mean']:.2f} st | Med Lead: {s['lead_time_steps']['median']:.1f} st | Mean Secs: {s['lead_time_seconds']['mean']:.1f}s")

print("\n=== 7. Stratification by Termination Reason (Failures Only) ===")
for reason in ["budget_exhausted", "finished", "agent_error"]:
    if reason in d["stratification_termination_reason"]:
        s_dict = d["stratification_termination_reason"][reason]
        n_tot = s_dict["failed_trajectories"]
        print(f"\n--- Reason: {reason} (N = {n_tot}) ---")
        for m in ["B8_context_plus_errors", "M2_Risk_Logistic_Interactions"]:
            sm = s_dict["models"][m]
            print(f"  {m:<30} | Warned: {sm['warned_failed_count']}/{n_tot} ({sm['warning_coverage_failed_pct']:.1f}%) | Mean Lead: {sm['lead_time_steps']['mean']:.2f} st | Med Lead: {sm['lead_time_steps']['median']:.1f} st | Mean Secs: {sm['lead_time_seconds']['mean']:.1f}s")

print("\n=== 8. Stratification by Task Difficulty (tau = 0.50) ===")
for lvl in [1, 2, 3, 4]:
    s_lvl = d["stratification_task_difficulty"][f"level_{lvl}"]
    nf = s_lvl["failed_trajectories"]
    ns = s_lvl["successful_trajectories"]
    print(f"\n--- Difficulty Level {lvl} (Fail={nf}, Succ={ns}) ---")
    for m in ["B8_context_plus_errors", "M2_Risk_Logistic_Interactions"]:
        sm = s_lvl["models"][m]
        print(f"  {m:<30} | Coverage: {sm['warning_coverage_failed_pct']:.1f}% ({sm['warned_failed_count']}/{nf}) | False Alarm: {sm['false_warning_rate_pct']:.1f}% ({sm['false_warning_count_succ']}/{ns}) | Mean Lead: {sm['lead_time_steps']['mean']:.2f} st")

print("\n=== 9. Fixed Milestone Prefix Early Warning (Steps 2, 4, 6, 8, 10) ===")
for s_mile in [2, 4, 6, 8, 10]:
    sm = d["fixed_milestone_analysis"][f"step_{s_mile}"]
    print(f"Step {s_mile:2d} (Active: {sm['active_trajectories']}, Fail: {sm['active_failures']}, Succ: {sm['active_successes']}):")
    for m in ["B8_context_plus_errors", "M2_Risk_Logistic_Interactions"]:
        m_data = sm["models"][m]
        print(f"  {m:<30} | Fail Warned: {m_data['active_failures_warned_pct']:.1f}% | Succ False Warned: {m_data['active_successes_false_warned_pct']:.1f}% | Fail Score: {m_data['mean_score_active_failures']:.4f} | Succ Score: {m_data['mean_score_active_successes']:.4f} | Gap: {m_data['score_separation_gap']:+.4f}")

print("\n=== 10. Generalization Benchmark on Phase 3 (N=120, Fail=69, Succ=51, tau = 0.50) ===")
for m in models:
    s = d["generalization_benchmark_phase3_tau_050"][m]
    print(f"{m:<30} | Coverage: {s['warning_coverage_failed_pct']:.1f}% | False Alarm: {s['false_warning_rate_pct']:.1f}% | Mean Lead: {s['lead_time_steps']['mean']:.2f} st | Med Lead: {s['lead_time_steps']['median']:.1f} st | Mean Secs: {s['lead_time_seconds']['mean']:.1f}s")
