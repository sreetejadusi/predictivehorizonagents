import csv
import os
import json
from collections import defaultdict

def analyze():
    in_file = "results/baseline/processed/outcome_labels.csv"
    out_dir = "results/baseline/processed"
    
    with open(in_file, "r") as f:
        reader = csv.DictReader(f)
        data = list(reader)
        
    horizon_counts = defaultdict(lambda: {"success": 0, "failure": 0})
    
    for row in data:
        steps = int(row["total_steps"])
        succ = int(row["success"]) == 1
        
        if succ:
            horizon_counts[steps]["success"] += 1
        else:
            horizon_counts[steps]["failure"] += 1
            
    summary = {}
    total_success_so_far = 0
    total_failure_so_far = 0
    
    # Sort horizons
    for step in sorted(horizon_counts.keys()):
        s = horizon_counts[step]["success"]
        f = horizon_counts[step]["failure"]
        total_success_so_far += s
        total_failure_so_far += f
        total = s + f
        rate = round((s / total) * 100, 1) if total > 0 else 0.0
        
        summary[step] = {
            "success": s,
            "failure": f,
            "total_at_horizon": total,
            "success_rate_at_horizon": rate,
            "cumulative_success": total_success_so_far,
            "cumulative_failure": total_failure_so_far
        }
        
    out_file = os.path.join(out_dir, "reliability_vs_horizon.json")
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
        
    print("=== Phase 3.10 Reliability vs Horizon ===")
    print("Step | Total | Success | Failure | Success %")
    print("-" * 50)
    for step in range(1, 16):
        if step in summary:
            d = summary[step]
            print(f"{step:4d} | {d['total_at_horizon']:5d} | {d['success']:7d} | {d['failure']:7d} | {d['success_rate_at_horizon']:7.1f}%")

if __name__ == "__main__":
    analyze()
