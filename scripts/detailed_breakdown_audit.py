#!/usr/bin/env python3
import csv
from collections import defaultdict

def detailed_breakdown(csv_path):
    rows = []
    with open(csv_path, "r") as f:
        rows = list(csv.DictReader(f))
        
    print(f"\n--- Detailed Breakdown: {csv_path} ---")
    print(f"Step | N_prefixes | TermFail | Y_Δ1 | Y_Δ2 | Y_Δ3 | Y_Δ5 | Y_Δ3 by reason (budget_exhausted / finished / agent_error)")
    print("-" * 90)
    for s in range(1, 16):
        s_rows = [r for r in rows if int(r["step"]) == s]
        if not s_rows: continue
        n = len(s_rows)
        tf = sum(1 for r in s_rows if int(r["y_terminal"]) == 1)
        h1 = sum(1 for r in s_rows if int(r["y_imminent_fail_h1"]) == 1)
        h2 = sum(1 for r in s_rows if int(r["y_imminent_fail_h2"]) == 1)
        h3 = sum(1 for r in s_rows if int(r["y_imminent_fail_h3"]) == 1)
        h5 = sum(1 for r in s_rows if int(r["y_imminent_fail_h5"]) == 1)
        
        # breakdown of h3 positives
        h3_pos = [r for r in s_rows if int(r["y_imminent_fail_h3"]) == 1]
        reasons = defaultdict(int)
        for r in h3_pos:
            reasons[r["termination_reason"]] += 1
            
        r_str = f"budget={reasons['budget_exhausted']}, finished={reasons['finished']}, err={reasons['agent_error']}"
        print(f"{s:4d} | {n:10d} | {tf:8d} | {h1:4d} | {h2:4d} | {h3:4d} | {h5:4d} | {r_str}")

detailed_breakdown("results/phase5/prefix_dataset_eval_310.csv")
detailed_breakdown("results/phase5/prefix_dataset_pilot_50.csv")
detailed_breakdown("results/phase5/prefix_dataset_baseline_p3_120.csv")
