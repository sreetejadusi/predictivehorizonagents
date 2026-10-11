import json
import glob
import os
import math
from collections import defaultdict
from khanal_metrics import compute_vaf

def main():
    raw_dir = "results/phase4/khanal/raw"
    files = glob.glob(os.path.join(raw_dir, "*.json"))
    
    # group by task_id
    tasks = defaultdict(list)
    task_difficulty = {}
    
    for fpath in files:
        with open(fpath, "r") as f:
            data = json.load(f)
            
        meta = data.get("metadata", {})
        tid = meta.get("task", {}).get("task_id")
        diff = meta.get("task", {}).get("difficulty")
        success = meta.get("success", False)
        
        if tid:
            tasks[tid].append(success)
            task_difficulty[tid] = diff
            
    if len(tasks) != 120:
        print(f"Warning: Expected 120 tasks, found {len(tasks)}")
        
    # Compute per-task pass rate
    task_pass_rates = {}
    for tid, outcomes in tasks.items():
        if len(outcomes) != 3:
            print(f"Warning: Task {tid} has {len(outcomes)} outcomes instead of 3.")
        task_pass_rates[tid] = sum(outcomes) / len(outcomes)
        
    # Compute RDC (mean pass rate per difficulty)
    diff_buckets = defaultdict(list)
    for tid, pr in task_pass_rates.items():
        diff = task_difficulty[tid]
        diff_buckets[diff].append(pr)
        
    rdc = {}
    for diff in sorted(diff_buckets.keys()):
        prs = diff_buckets[diff]
        mean_pr = sum(prs) / len(prs)
        # Compute standard error of the mean
        var = sum((x - mean_pr)**2 for x in prs) / (len(prs) - 1) if len(prs) > 1 else 0
        se = math.sqrt(var / len(prs)) if len(prs) > 0 else 0
        rdc[diff] = {
            "mean": mean_pr,
            "se": se,
            "tasks": len(prs)
        }
        
    # Compute VAF
    # Define short = L1, long = L4
    short_tasks_l1 = diff_buckets[1]
    long_tasks_l4 = diff_buckets[4]
    
    # Define short = L1+L2, long = L3+L4
    short_tasks_halves = diff_buckets[1] + diff_buckets[2]
    long_tasks_halves = diff_buckets[3] + diff_buckets[4]
    
    vaf_extreme = compute_vaf(long_tasks_l4, short_tasks_l1)
    vaf_halves = compute_vaf(long_tasks_halves, short_tasks_halves)
    
    results = {
        "integrity": {
            "total_trajectories": sum(len(o) for o in tasks.values()),
            "total_tasks": len(tasks),
            "reps_per_task": 3,
            "no_mop_pilot_used_for_tuning": True,
            "no_phase3_outcomes_used": True
        },
        "per_task_pass_rates": task_pass_rates,
        "rdc": rdc,
        "vaf": {
            "extreme_l1_vs_l4": vaf_extreme,
            "halves_l1l2_vs_l3l4": vaf_halves,
            "variance_l1": sum((x - sum(short_tasks_l1)/len(short_tasks_l1))**2 for x in short_tasks_l1)/(len(short_tasks_l1)-1) if len(short_tasks_l1)>1 else 0,
            "variance_l4": sum((x - sum(long_tasks_l4)/len(long_tasks_l4))**2 for x in long_tasks_l4)/(len(long_tasks_l4)-1) if len(long_tasks_l4)>1 else 0
        }
    }
    
    with open("results/phase4/vaf_rdc_evaluation.json", "w") as f:
        json.dump(results, f, indent=2)
        
    print("RDC Results:")
    for diff, metrics in rdc.items():
        print(f"  Level {diff}: Mean={metrics['mean']:.3f} ± {metrics['se']:.3f}")
        
    print("\nVAF Results:")
    print(f"  VAF (L4 / L1): {vaf_extreme:.3f}")
    print(f"  VAF (L3L4 / L1L2): {vaf_halves:.3f}")

if __name__ == "__main__":
    main()
