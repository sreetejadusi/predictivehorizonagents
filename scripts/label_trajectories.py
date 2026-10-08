import os
import json
import glob
import csv
import sys

def label_trajectories():
    raw_dir = "results/baseline/raw"
    processed_dir = "results/baseline/processed"
    os.makedirs(processed_dir, exist_ok=True)
    
    files = glob.glob(os.path.join(raw_dir, "*.json"))
    
    if len(files) != 120:
        print(f"ERROR: Expected 120 trajectories, found {len(files)}")
        sys.exit(1)
        
    labels = []
    traj_ids = set()
    
    success_count = 0
    failure_count = 0
    finished_count = 0
    budget_count = 0
    
    for f in files:
        with open(f, "r") as file:
            try:
                data = json.load(file)
            except Exception as e:
                print(f"ERROR: Failed to load {f}: {e}")
                sys.exit(1)
                
        meta = data["metadata"]
        task = meta["task"]
        
        traj_id = meta["trajectory_id"]
        if traj_id in traj_ids:
            print(f"ERROR: Duplicate trajectory ID: {traj_id}")
            sys.exit(1)
        traj_ids.add(traj_id)
        
        # Authoritative success label
        success_bool = meta.get("evaluator_result", {}).get("success", None)
        if success_bool is None:
            # Fallback to metadata success if evaluator_result is somehow structured differently
            success_bool = meta.get("success")
            
        if success_bool is None:
            print(f"ERROR: Missing success outcome for {traj_id}")
            sys.exit(1)
            
        success_int = 1 if success_bool else 0
        
        if success_int == 1:
            success_count += 1
        else:
            failure_count += 1
            
        term_reason = meta.get("termination_reason", "unknown")
        if term_reason == "finished":
            finished_count += 1
        elif term_reason == "budget_exhausted":
            budget_count += 1
            
        # Partial completion
        partial = meta.get("evaluator_result", {}).get("partial_completion")
        if partial is None:
            partial = meta.get("partial_completion")
            
        if partial is None:
            partial_str = "unavailable"
        else:
            partial_str = "1" if partial else "0"
            
        # Step and Token values
        total_steps = meta.get("total_steps", 0)
        total_tool_calls = meta.get("total_tool_calls", 0)
        total_tokens = meta.get("total_tokens", {}).get("total", 0)
        latency = meta.get("total_latency", {}).get("total", 0.0)
        
        if total_steps < 0 or total_tokens < 0 or latency < 0:
            print(f"ERROR: Impossible metric values in {traj_id}")
            sys.exit(1)
            
        labels.append({
            "task_id": task["task_id"],
            "trajectory_id": traj_id,
            "model": meta.get("model", "unknown"),
            "category": task["category"],
            "difficulty": task["difficulty"],
            "success": success_int,
            "termination_reason": term_reason,
            "total_steps": total_steps,
            "total_tool_calls": total_tool_calls,
            "total_tokens": total_tokens,
            "latency": round(latency, 2),
            "partial_completion": partial_str
        })
        
    # Sort by task_id for neatness
    labels.sort(key=lambda x: (x["category"], x["difficulty"], x["task_id"]))
    
    out_file = os.path.join(processed_dir, "outcome_labels.csv")
    fields = [
        "task_id", "trajectory_id", "model", "category", "difficulty",
        "success", "termination_reason", "total_steps", "total_tool_calls",
        "total_tokens", "latency", "partial_completion"
    ]
    
    with open(out_file, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fields)
        writer.writeheader()
        for row in labels:
            writer.writerow(row)
            
    print("=== Phase 3.6 Label Validation ===")
    print(f"Trajectories processed: {len(labels)}")
    print(f"Unique trajectory IDs: {len(traj_ids)}")
    print(f"Successes: {success_count} (Expected: 51)")
    print(f"Failures: {failure_count} (Expected: 69)")
    print(f"Termination 'finished': {finished_count} (Expected: 64)")
    print(f"Termination 'budget_exhausted': {budget_count} (Expected: 56)")
    print(f"Output saved to: {out_file}")
    
    if success_count == 51 and failure_count == 69 and finished_count == 64 and budget_count == 56:
        print("VALIDATION PASSED: All reported metrics reproduce perfectly.")
    else:
        print("VALIDATION FAILED: Mismatch in reported metrics.")

if __name__ == "__main__":
    label_trajectories()
