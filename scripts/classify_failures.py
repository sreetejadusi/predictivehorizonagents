import json
import glob
import csv
import os

def classify():
    raw_dir = "results/baseline/raw"
    processed_dir = "results/baseline/processed"
    
    files = glob.glob(os.path.join(raw_dir, "*.json"))
    
    results = []
    
    type_counts = {
        "planning": 0, "reasoning": 0, "tool-use": 0, "execution": 0,
        "state-management": 0, "dependency": 0, "verification": 0,
        "loop/repetition": 0, "resource": 0, "environment/API": 0,
        "undetermined": 0, "not_applicable": 0
    }
    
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
            type_counts["not_applicable"] += 1
            results.append({
                "task_id": task_id,
                "trajectory_id": traj_id,
                "success": 1,
                "termination_reason": term,
                "failure_type": "not_applicable",
                "evidence": "Trajectory was successful"
            })
            continue
            
        steps = data.get("steps", [])
        failure_type = "undetermined"
        evidence = ""
        
        # Check for loop/repetition
        if term == "budget_exhausted" and len(steps) >= 3:
            last_action = steps[-1].get("agent_action")
            if last_action == steps[-2].get("agent_action") == steps[-3].get("agent_action"):
                failure_type = "loop/repetition"
                evidence = f"Agent repeated identical action '{last_action.get('name')}' for multiple steps until budget exhausted."
        
        # Check for tool-use errors at termination
        if failure_type == "undetermined" and len(steps) > 0:
            last_tool_error = steps[-1].get("error")
            last_tool_name = steps[-1].get("tool_name")
            if last_tool_name in ["parse_error"] or (last_tool_error and "Unknown tool" in last_tool_error):
                failure_type = "tool-use"
                evidence = f"Terminal step failed with structural tool interface error: {last_tool_error or last_tool_name}."
                
        # Check for execution errors (Python/bash crashes)
        if failure_type == "undetermined" and len(steps) > 0:
            last_error = steps[-1].get("error")
            last_output = str(steps[-1].get("tool_output", ""))
            if last_error and ("Python execution failed" in last_error or "Command execution failed" in last_error):
                failure_type = "execution"
                evidence = f"Terminal step threw a runtime execution exception: {last_error}"
                
        # Check for environment/API errors
        if failure_type == "undetermined" and len(steps) > 0:
            last_error = steps[-1].get("error")
            if last_error and "Not Found" in last_error:
                failure_type = "environment/API"
                evidence = "Terminal step encountered a mock API/environment resolution failure."
        
        # Anything else (e.g. calling finish() with wrong file contents, which could be reasoning, planning, or state management)
        # Without an oracle, we cannot distinguish. So it must be undetermined.
        if failure_type == "undetermined":
            if term == "finished":
                evidence = "Agent called finish() voluntarily but failed semantic evaluation. Without an oracle, distinguishing between reasoning, planning, or state-management is impossible."
            elif term == "budget_exhausted":
                evidence = "Agent exhausted budget without forming a tight loop or throwing a terminal execution error. Too ambiguous to classify strictly."
            else:
                evidence = "Insufficient evidence to classify."
                
        type_counts[failure_type] += 1
        
        results.append({
            "task_id": task_id,
            "trajectory_id": traj_id,
            "success": 0,
            "termination_reason": term,
            "failure_type": failure_type,
            "evidence": evidence
        })
        
    results.sort(key=lambda x: (x["success"], x["failure_type"], x["task_id"]))
    
    out_file = os.path.join(processed_dir, "failure_types.csv")
    fields = [
        "task_id", "trajectory_id", "success", "termination_reason", "failure_type", "evidence"
    ]
    with open(out_file, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow(row)
            
    print("=== Phase 3.8 Failure Type Classification ===")
    print(f"Total Trajectories: {len(results)}")
    print(f"Not Applicable (Success): {type_counts['not_applicable']}")
    
    for k, v in type_counts.items():
        if k != "not_applicable" and v > 0:
            print(f"- {k}: {v}")
            
    # Validation checks
    assert len(results) == 120
    assert type_counts["not_applicable"] == 51
    assert sum(v for k, v in type_counts.items() if k != "not_applicable") == 69
    
if __name__ == "__main__":
    classify()
