import json
import glob
import os
import csv
from khanal_metrics import compute_mop_entropy, detect_mop

def main():
    # Load frozen parameters
    with open("results/phase4/mop_calibration.json", "r") as f:
        calib = json.load(f)
    
    theta_H = calib["selected_theta_H"]
    delta = calib["selected_delta"]
    w = calib["w"]
    
    # Load pilot IDs to exclude
    pilot_ids = set()
    with open("results/phase4/mop_pilot_labels.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pilot_ids.add(row["trajectory_id"])
            
    if len(pilot_ids) != 50:
        raise ValueError(f"Expected 50 pilot IDs, found {len(pilot_ids)}")
        
    raw_dir = "results/phase4/khanal/raw"
    files = glob.glob(os.path.join(raw_dir, "*.json"))
    
    eval_mops = []
    
    for fpath in files:
        with open(fpath, "r") as f:
            data = json.load(f)
            
        tid = data.get("metadata", {}).get("trajectory_id")
        if not tid:
            continue
            
        if tid in pilot_ids:
            continue
            
        traj_tools = []
        for step in data.get("steps", []):
            action = step.get("agent_action") or {}
            tool = action.get("name", "unknown")
            traj_tools.append(tool)
            
        ents = compute_mop_entropy(traj_tools, w)
        mop_idx = detect_mop(ents, theta_H, delta, w)
        
        eval_mops.append({
            "trajectory_id": tid,
            "mop_step": mop_idx + 1 if mop_idx != -1 else -1, # 1-indexed step, -1 means none
            "total_steps": len(traj_tools)
        })
        
    total_eval = len(eval_mops)
    if total_eval != 310:
        raise ValueError(f"Expected 310 eval trajectories, found {total_eval}")
        
    # Calculate metrics
    mop_detected_count = sum(1 for m in eval_mops if m["mop_step"] != -1)
    mop_percentage = mop_detected_count / total_eval * 100 if total_eval > 0 else 0
    
    mop_steps = [m["mop_step"] for m in eval_mops if m["mop_step"] != -1]
    avg_mop_step = sum(mop_steps) / len(mop_steps) if mop_steps else 0
    
    results = {
        "integrity": {
            "total_files_processed": total_eval + 50,
            "pilot_excluded_count": len(pilot_ids),
            "eval_sample_size": total_eval,
            "frozen_theta_H_used": theta_H,
            "frozen_delta_used": delta,
            "no_phase3_outcomes_used": True,
            "no_retuning_done": True
        },
        "metrics": {
            "mop_detected_count": mop_detected_count,
            "mop_detected_percentage": mop_percentage,
            "avg_mop_step": avg_mop_step
        },
        "details": eval_mops
    }
    
    with open("results/phase4/mop_final_evaluation.json", "w") as f:
        json.dump(results, f, indent=2)
        
    print(f"Eval complete: {mop_detected_count}/{total_eval} ({mop_percentage:.1f}%) exhibited MOP.")
    print(f"Average MOP step (when occurred): {avg_mop_step:.2f}")

if __name__ == "__main__":
    main()
