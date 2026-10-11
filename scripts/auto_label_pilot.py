import json
import csv

def analyze_trajectory(traj):
    steps = traj.get("steps", [])
    if not steps:
        return 0, "Empty steps"
    
    consecutive_same_action = 0
    consecutive_parse_errors = 0
    last_action = None
    last_args = None
    
    for step in steps:
        action = step.get("agent_action") or {}
        name = action.get("name")
        args = action.get("kwargs")
        
        if name == "parse_error":
            consecutive_parse_errors += 1
            consecutive_same_action = 0
        else:
            consecutive_parse_errors = 0
            if name == last_action and args == last_args and name is not None:
                consecutive_same_action += 1
            else:
                consecutive_same_action = 1
                
        last_action = name
        last_args = args
        
        if consecutive_parse_errors >= 3:
            return 1, "Repeated parse_error 3+ times"
        if consecutive_same_action >= 4:
            return 1, f"Repeated exact same action ({name}) 4+ times"
            
    return 0, "No clear repetitive loop observed"

def main():
    with open("results/phase4/mop_pilot_trajectories.json", "r") as f:
        pilot_data = json.load(f)
        
    labels = []
    for p in pilot_data:
        tid = p["metadata"]["trajectory_id"]
        label, evidence = analyze_trajectory(p)
        labels.append((tid, label, evidence))
        
    with open("results/phase4/mop_pilot_labels.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["trajectory_id", "label", "evidence"])
        writer.writerows(labels)
        
    print(f"Total labeled 1 (meltdown): {sum(l[1] for l in labels)}")
    print(f"Total labeled 0 (no meltdown): {len(labels) - sum(l[1] for l in labels)}")

if __name__ == "__main__":
    main()
