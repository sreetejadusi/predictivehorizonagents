#!/usr/bin/env python3
"""
Targeted Label Validation Audit for Phase 5.2 Horizon-Bounded Labels
Audits:
1. Operational definition of Y_terminal, Y_Δ1, Y_Δ2, Y_Δ3, Y_Δ5, Y_cascade.
2. Boundary behavior at steps 12-15 and near the 15-step hard cap.
3. Why Y_Δ3 positive counts at steps 12-15 match remaining terminal failure counts (123, 115, 110, 105).
4. Labeling consistency across early success, premature omission, budget exhaustion, and infrastructure failures.
5. Risk of learning proximity to administrative termination vs. early warning.
"""

import csv
import json
from collections import defaultdict

def audit_partition(csv_path, partition_name):
    print(f"\n==========================================")
    print(f"Auditing Partition: {partition_name} ({csv_path})")
    print(f"==========================================")
    
    rows = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
            
    print(f"Total rows loaded: {len(rows)}")
    
    # Group by trajectory
    traj_rows = defaultdict(list)
    for r in rows:
        traj_rows[r["trajectory_id"]].append(r)
        
    print(f"Total trajectories: {len(traj_rows)}")
    
    # 1. Trajectory lengths distribution
    lengths = {}
    term_reasons = {}
    term_successes = {}
    for tid, t_list in traj_rows.items():
        T = len(t_list)
        lengths[tid] = T
        # Check consistency of trajectory_total_steps in rows
        for r in t_list:
            assert int(r["trajectory_total_steps"]) == T, f"Mismatch in T for {tid}"
            assert int(r["remaining_steps"]) == T - int(r["step"]), f"Mismatch in remaining_steps for {tid}"
        term_reasons[tid] = t_list[0]["termination_reason"]
        term_successes[tid] = int(t_list[0]["y_terminal"])
        
    # Check max length
    max_T = max(lengths.values())
    min_T = min(lengths.values())
    print(f"Trajectory length range: [{min_T}, {max_T}]")
    
    # 2. Inspect step 12-15 behavior
    print("\n--- Step-by-Step Breakdown (Steps 10-15) ---")
    for step in range(10, 16):
        step_rows = [r for r in rows if int(r["step"]) == step]
        if not step_rows:
            continue
        n_prefixes = len(step_rows)
        n_term_fail = sum(1 for r in step_rows if int(r["y_terminal"]) == 1)
        n_h1 = sum(1 for r in step_rows if int(r["y_imminent_fail_h1"]) == 1)
        n_h2 = sum(1 for r in step_rows if int(r["y_imminent_fail_h2"]) == 1)
        n_h3 = sum(1 for r in step_rows if int(r["y_imminent_fail_h3"]) == 1)
        n_h5 = sum(1 for r in step_rows if int(r["y_imminent_fail_h5"]) == 1)
        
        # Check trajectories surviving at this step
        t_values_for_failures = [int(r["trajectory_total_steps"]) for r in step_rows if int(r["y_terminal"]) == 1]
        
        print(f"Step {step:2d}: N={n_prefixes:3d} | TermFail={n_term_fail:3d} | h1={n_h1:3d} | h2={n_h2:3d} | h3={n_h3:3d} | h5={n_h5:3d}")
        print(f"         Failures T values (min={min(t_values_for_failures)}, max={max(t_values_for_failures)}): {dict(defaultdict(int, {x: t_values_for_failures.count(x) for x in set(t_values_for_failures)}))}")

    # 3. Check mathematical definitions on all rows
    print("\n--- Verifying Label Invariants on ALL rows ---")
    invariants_passed = True
    for r in rows:
        step = int(r["step"])
        T = int(r["trajectory_total_steps"])
        y_term = int(r["y_terminal"])
        y_h1 = int(r["y_imminent_fail_h1"])
        y_h2 = int(r["y_imminent_fail_h2"])
        y_h3 = int(r["y_imminent_fail_h3"])
        y_h5 = int(r["y_imminent_fail_h5"])
        
        # Invariant 1: If y_term == 0, then ALL y_h must be 0!
        if y_term == 0:
            if y_h1 != 0 or y_h2 != 0 or y_h3 != 0 or y_h5 != 0:
                print(f"ERROR: Nonzero horizon label for successful trajectory! {r['trajectory_id']} at step {step}")
                invariants_passed = False
                
        # Invariant 2: y_h = 1 iff y_term == 1 and T <= step + h
        for h, y_h in [(1, y_h1), (2, y_h2), (3, y_h3), (5, y_h5)]:
            expected = 1 if (y_term == 1 and T <= step + h) else 0
            if y_h != expected:
                print(f"ERROR: Label mismatch for h={h}! {r['trajectory_id']} step={step}, T={T}, y_term={y_term}, got {y_h}, expected {expected}")
                invariants_passed = False
                
        # Invariant 3: Monotonicity in horizon window: y_h1 <= y_h2 <= y_h3 <= y_h5
        if not (y_h1 <= y_h2 <= y_h3 <= y_h5):
            print(f"ERROR: Horizon monotonicity violated! {r['trajectory_id']} step={step}: h1={y_h1}, h2={y_h2}, h3={y_h3}, h5={y_h5}")
            invariants_passed = False
            
    if invariants_passed:
        print("All mathematical invariants PASSED for all rows!")
    else:
        print("SOME INVARIANTS FAILED!")
        
    # 4. Check breakdown by termination reason
    print("\n--- Outcome Consistency by Termination Reason ---")
    reasons = set(term_reasons.values())
    for reason in sorted(reasons):
        tids = [tid for tid, res in term_reasons.items() if res == reason]
        n_tids = len(tids)
        n_succ = sum(1 for tid in tids if term_successes[tid] == 0)
        n_fail = sum(1 for tid in tids if term_successes[tid] == 1)
        t_lens = [lengths[tid] for tid in tids]
        print(f"Reason: {reason:20s} | N={n_tids:3d} (Succ={n_succ:3d}, Fail={n_fail:3d}) | Lengths: min={min(t_lens)}, max={max(t_lens)}, mean={sum(t_lens)/len(t_lens):.1f}")
        
    return {
        "partition": partition_name,
        "total_rows": len(rows),
        "trajectories": len(traj_rows),
        "invariants_passed": invariants_passed
    }

if __name__ == "__main__":
    audit_partition("results/phase5/prefix_dataset_eval_310.csv", "Phase 4 Evaluation (310)")
    audit_partition("results/phase5/prefix_dataset_pilot_50.csv", "Phase 4 Pilot (50)")
    audit_partition("results/phase5/prefix_dataset_baseline_p3_120.csv", "Phase 3 Baseline (120)")
