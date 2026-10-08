import csv
import os
import statistics
from collections import defaultdict

def analyze():
    in_file = "results/baseline/processed/outcome_labels.csv"
    out_dir = "results/baseline/processed"
    
    with open(in_file, "r") as f:
        reader = csv.DictReader(f)
        data = list(reader)
        
    all_lengths = []
    success_lengths = []
    failure_lengths = []
    
    diff_lengths = defaultdict(list)
    cat_lengths = defaultdict(list)
    term_lengths = defaultdict(list)
    
    budget_exhausted_count = 0
    max_budget = 15
    
    for row in data:
        steps = int(row["total_steps"])
        succ = int(row["success"]) == 1
        diff = row["difficulty"]
        cat = row["category"]
        term = row["termination_reason"]
        
        all_lengths.append(steps)
        if succ:
            success_lengths.append(steps)
        else:
            failure_lengths.append(steps)
            
        diff_lengths[diff].append(steps)
        cat_lengths[cat].append(steps)
        term_lengths[term].append(steps)
        
        if steps == max_budget:
            budget_exhausted_count += 1
            
    def compute_stats(lst):
        if not lst: return {}
        return {
            "count": len(lst),
            "mean": round(statistics.mean(lst), 2),
            "median": statistics.median(lst),
            "stdev": round(statistics.stdev(lst), 2) if len(lst) > 1 else 0.0,
            "min": min(lst),
            "max": max(lst)
        }
        
    overall = compute_stats(all_lengths)
    by_success = {
        "Success": compute_stats(success_lengths),
        "Failure": compute_stats(failure_lengths)
    }
    by_diff = {k: compute_stats(v) for k, v in diff_lengths.items()}
    by_cat = {k: compute_stats(v) for k, v in cat_lengths.items()}
    by_term = {k: compute_stats(v) for k, v in term_lengths.items()}
    
    summary = {
        "overall": overall,
        "by_success": by_success,
        "by_difficulty": by_diff,
        "by_category": by_cat,
        "by_termination": by_term,
        "budget_limit_count": budget_exhausted_count,
        "budget_limit_pct": round(budget_exhausted_count / len(all_lengths) * 100, 1)
    }
    
    import json
    out_file = os.path.join(out_dir, "trajectory_lengths_summary.json")
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
        
    print("=== Phase 3.9 Trajectory Length Analysis ===")
    print(f"Overall: {overall}")
    print("\nBy Success:")
    for k,v in by_success.items(): print(f"  {k}: {v}")
    print("\nBy Difficulty:")
    for k in sorted(by_diff.keys()): print(f"  L{k}: {by_diff[k]}")
    print("\nBy Category:")
    for k,v in by_cat.items(): print(f"  {k}: {v}")
    print("\nBy Termination Reason:")
    for k,v in by_term.items(): print(f"  {k}: {v}")
    
    print(f"\nCeiling/Censoring Effects:")
    print(f"{budget_exhausted_count} trajectories ({summary['budget_limit_pct']}%) reached the exact {max_budget}-step budget.")
    print("This indicates a right-censoring effect where many failure lengths are artificially capped at 15.")

if __name__ == "__main__":
    analyze()
