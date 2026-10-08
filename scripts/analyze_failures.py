import json
import glob
import csv
import os

def analyze():
    raw_dir = "results/baseline/raw"
    processed_dir = "results/baseline/processed"
    
    files = glob.glob(os.path.join(raw_dir, "*.json"))
    
    results = []
    
    identified_count = 0
    undetermined_count = 0
    not_applicable = 0
    
    distribution = {}
    
    for f in files:
        with open(f, "r") as file:
            data = json.load(file)
            
        meta = data["metadata"]
        traj_id = meta["trajectory_id"]
        task_id = meta["task"]["task_id"]
        success = meta.get("evaluator_result", {}).get("success")
        if success is None:
            success = meta.get("success")
            
        term = meta.get("termination_reason", "unknown")
        total_steps = meta.get("total_steps", len(data.get("steps", [])))
        
        if success:
            not_applicable += 1
            results.append({
                "task_id": task_id,
                "trajectory_id": traj_id,
                "success": 1,
                "termination_reason": term,
                "total_steps": total_steps,
                "failure_step": "N/A",
                "failure_point_status": "not_applicable",
                "reason": "Trajectory was successful"
            })
            continue
            
        # Analyze failed trajectory
        steps = data.get("steps", [])
        failure_step = None
        reason = ""
        status = "undetermined"
        
        # Heuristic 1: If it finished, the failure is usually the finish step because it confidently concluded incorrectly.
        # BUT wait! If it wrote a bad file just before finish, the write_file step is the irrecoverable point?
        # Actually, it can overwrite the file! So it's only irrecoverable when it calls finish().
        
        # Let's detect infinite loops.
        # An infinite loop is when the same action/kwargs is repeated until budget exhausted.
        # Or parse_error repeating.
        loop_start = -1
        if term == "budget_exhausted":
            # Check for repeating actions
            # Look at the last 5 steps. If they are identical, find where this identical sequence started.
            if len(steps) >= 3:
                last_action = steps[-1].get("agent_action")
                second_last = steps[-2].get("agent_action")
                third_last = steps[-3].get("agent_action")
                
                if last_action == second_last == third_last:
                    # Find where it started
                    for i in range(len(steps)):
                        if steps[i].get("agent_action") == last_action:
                            loop_start = i + 1
                            break
                            
        if loop_start != -1:
            failure_step = loop_start
            status = "identified"
            reason = "Agent entered an irrecoverable infinite loop of identical actions"
        elif term == "finished":
            # The agent terminated the run voluntarily despite incomplete state
            failure_step = total_steps
            status = "identified"
            reason = "Premature or incorrect finish() call sealed the final state"
        else:
            status = "undetermined"
            reason = "Trajectory exhausted budget without a clear repetitive loop or terminal mistake"
            
        if status == "identified":
            identified_count += 1
            distribution[failure_step] = distribution.get(failure_step, 0) + 1
        else:
            undetermined_count += 1
            
        results.append({
            "task_id": task_id,
            "trajectory_id": traj_id,
            "success": 0,
            "termination_reason": term,
            "total_steps": total_steps,
            "failure_step": failure_step if failure_step else "N/A",
            "failure_point_status": status,
            "reason": reason
        })
        
    results.sort(key=lambda x: (x["success"], x["failure_point_status"], x["task_id"]))
    
    out_file = os.path.join(processed_dir, "failure_points.csv")
    fields = [
        "task_id", "trajectory_id", "success", "termination_reason", "total_steps",
        "failure_step", "failure_point_status", "reason"
    ]
    with open(out_file, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow(row)
            
    print("=== Phase 3.7 Failure Point Analysis ===")
    print(f"Total Trajectories: {len(results)}")
    print(f"Not Applicable (Success): {not_applicable}")
    print(f"Identified Failures: {identified_count}")
    print(f"Undetermined Failures: {undetermined_count}")
    print(f"Total Failures Assessed: {identified_count + undetermined_count}")
    print(f"\nDistribution of identified failure steps: {dict(sorted(distribution.items()))}")
    
    # Validation checks
    assert len(results) == 120, "Must be 120 trajectories"
    assert not_applicable == 51, "Must be 51 successes"
    assert identified_count + undetermined_count == 69, "Must be 69 failures"
    
if __name__ == "__main__":
    analyze()
