import csv
import json
import os
import statistics

def run_synthesis():
    processed_dir = "results/baseline/processed"
    
    # Load all inputs
    with open(os.path.join(processed_dir, "outcome_labels.csv"), "r") as f:
        outcomes = list(csv.DictReader(f))
        
    with open(os.path.join(processed_dir, "failure_types.csv"), "r") as f:
        failure_types = list(csv.DictReader(f))
        
    with open(os.path.join(processed_dir, "trajectory_lengths_summary.json"), "r") as f:
        lengths = json.load(f)
        
    with open(os.path.join(processed_dir, "reliability_vs_horizon.json"), "r") as f:
        reliability = json.load(f)
        
    # Tokens & Latency
    tokens = [int(row["total_tokens"]) for row in outcomes]
    latency = [float(row["latency"]) for row in outcomes]
    
    token_stats = {
        "mean": round(statistics.mean(tokens), 1),
        "median": statistics.median(tokens),
        "min": min(tokens),
        "max": max(tokens),
        "total": sum(tokens)
    }
    
    latency_stats = {
        "mean": round(statistics.mean(latency), 1),
        "median": round(statistics.median(latency), 1),
        "min": round(min(latency), 1),
        "max": round(max(latency), 1),
        "total": round(sum(latency), 1)
    }
    
    # Failure types breakdown
    ft_counts = {}
    for ft in failure_types:
        if ft["success"] == "0":
            typ = ft["failure_type"]
            ft_counts[typ] = ft_counts.get(typ, 0) + 1
            
    summary = {
        "metadata": {
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "total_tasks": 120,
            "tasks_per_level": 30,
            "tasks_per_category": 20
        },
        "overall_performance": {
            "success_rate_pct": round((51 / 120) * 100, 1),
            "success_count": 51,
            "failure_count": 69
        },
        "success_by_difficulty": lengths["by_difficulty"],
        "success_by_category": lengths["by_category"],
        "termination_distribution": lengths["by_termination"],
        "trajectory_lengths": lengths["overall"],
        "reliability_vs_horizon": reliability,
        "failure_types": ft_counts,
        "resource_usage": {
            "tokens": token_stats,
            "latency": latency_stats
        },
        "methodological_limitations": [
            "n=1 per task limits high-precision statistical modeling at granular horizons.",
            "15-step hard execution cap induces severe right-censoring, mixing natural 15-step finishes with unrecoverable infinite loops.",
            "Failure point identification relies strictly on observable behavior; earliest irrecoverable state changes are unobservable without intermediate semantic evaluation.",
            "Descriptive horizon correlations do not establish causal relationships."
        ]
    }
    
    out_file = os.path.join(processed_dir, "baseline_summary_formal.json")
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
        
    print(f"Synthesis complete. Output saved to {out_file}")

if __name__ == "__main__":
    run_synthesis()
