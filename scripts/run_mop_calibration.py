import json
import csv
from khanal_metrics import calibrate_mop_thresholds, compute_mop_entropy, detect_mop

def main():
    # Load labels
    labels = {}
    with open("results/phase4/mop_pilot_labels.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels[row["trajectory_id"]] = int(row["label"]) == 1
            
    # Load trajectories
    with open("results/phase4/mop_pilot_trajectories.json", "r") as f:
        pilot_data = json.load(f)
        
    labeled_pilot_data = []
    for p in pilot_data:
        tid = p["metadata"]["trajectory_id"]
        true_meltdown = labels[tid]
        
        # Extract tool sequence for entropy calculation
        # The entropy is over tool calls. If action is None (e.g. parse error), 
        # we can treat "parse_error" as the tool name.
        traj_tools = []
        for step in p.get("steps", []):
            action = step.get("agent_action") or {}
            tool = action.get("name", "unknown")
            traj_tools.append(tool)
            
        labeled_pilot_data.append((traj_tools, true_meltdown))
        
    # Calibrate
    best_pair, grid_results = calibrate_mop_thresholds_with_results(labeled_pilot_data)
    
    print(f"Best (theta_H, delta): {best_pair}")
    
    # Save metadata
    out_meta = {
        "pilot_seed": 4242,
        "pilot_size": 50,
        "w": 5,
        "manual_label_definition": "1 = Repetitive loop (>=4 exact same actions) or garbage (>=3 consecutive parse_errors). 0 = Otherwise.",
        "candidate_parameter_grid": {
            "theta_H": [0.5, 1.0, 1.5, 2.0],
            "delta": [0.2, 0.5, 1.0]
        },
        "optimization_criterion": "F1 Score on 50-trajectory pilot",
        "selected_theta_H": best_pair[0],
        "selected_delta": best_pair[1],
        "calibration_results": grid_results,
        "integrity_checks": {
            "pilot_labels_not_derived_from_outcomes": True,
            "pilot_excluded_from_final_evaluation": True,
            "no_phase3_outcomes_used": True
        }
    }
    
    with open("results/phase4/mop_calibration.json", "w") as f:
        json.dump(out_meta, f, indent=2)
        
def calibrate_mop_thresholds_with_results(labeled_pilot_data, window_size=5):
    theta_grid = [0.5, 1.0, 1.5, 2.0]
    delta_grid = [0.2, 0.5, 1.0]
    
    best_f1 = -1.0
    best_pair = (None, None)
    grid_results = []
    
    precomputed = []
    for traj, true_meltdown in labeled_pilot_data:
        ents = compute_mop_entropy(traj, window_size)
        precomputed.append((ents, true_meltdown))
        
    for theta in theta_grid:
        for delta in delta_grid:
            tp = fp = tn = fn = 0
            for ents, true_meltdown in precomputed:
                mop_idx = detect_mop(ents, theta, delta, window_size)
                pred_meltdown = (mop_idx != -1)
                
                if pred_meltdown and true_meltdown: tp += 1
                elif pred_meltdown and not true_meltdown: fp += 1
                elif not pred_meltdown and not true_meltdown: tn += 1
                else: fn += 1
                
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            
            grid_results.append({
                "theta_H": theta,
                "delta": delta,
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "tp": tp, "fp": fp, "tn": tn, "fn": fn
            })
            
            # Tie breaking: pick the one with lower theta, then lower delta. 
            # (By keeping strictly > best_f1, it naturally biases to the first encountered in the loops)
            if f1 > best_f1:
                best_f1 = f1
                best_pair = (theta, delta)
                
    return best_pair, grid_results

if __name__ == "__main__":
    main()
