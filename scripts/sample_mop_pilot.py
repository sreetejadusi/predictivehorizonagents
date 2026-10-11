import json
import glob
import os
import random

def main():
    raw_dir = "results/phase4/khanal/raw"
    files = sorted(glob.glob(os.path.join(raw_dir, "*.json")))
    if len(files) != 360:
        print(f"Warning: Expected 360 files, found {len(files)}")

    # Reproducible random seed
    random.seed(4242)
    selected_files = random.sample(files, 50)

    pilot_data = []
    selected_ids = []

    for fpath in selected_files:
        with open(fpath, "r") as f:
            data = json.load(f)
        
        metadata = data.get("metadata", {})
        traj_id = metadata.get("trajectory_id", "unknown")
        selected_ids.append(traj_id)

        # Strip evaluator outcomes
        clean_metadata = {
            "trajectory_id": traj_id,
            "experiment_id": metadata.get("experiment_id"),
            "task_id": metadata.get("task", {}).get("task_id"),
            "total_steps": metadata.get("total_steps")
        }

        # Preserve chronological steps
        steps = data.get("steps", [])
        
        pilot_data.append({
            "metadata": clean_metadata,
            "steps": steps
        })

    out_json = "results/phase4/mop_pilot_trajectories.json"
    with open(out_json, "w") as f:
        json.dump(pilot_data, f, indent=2)

    # Generate a readable markdown version as well for easier manual review
    out_md = "results/phase4/mop_pilot_review.md"
    with open(out_md, "w") as f:
        f.write("# MOP Calibration Pilot - 50 Trajectories for Review\n\n")
        f.write("Please review the following trajectories and record your labels (meltdown: True/False) for each `trajectory_id`.\n\n")
        
        for p in pilot_data:
            tid = p["metadata"]["trajectory_id"]
            f.write(f"## Trajectory: {tid}\n")
            f.write(f"**Task ID**: {p['metadata']['task_id']}\n")
            f.write(f"**Total Steps**: {p['metadata']['total_steps']}\n\n")
            
            for i, step in enumerate(p["steps"]):
                action = step.get("action", {})
                f.write(f"### Step {i+1}\n")
                f.write(f"**Action**: `{action.get('name')}`\n")
                f.write(f"**Args**: `{json.dumps(action.get('kwargs', {}))}`\n")
                
                # Truncate observation if too long
                obs = str(step.get("observation", ""))
                if len(obs) > 500:
                    obs = obs[:500] + "... [TRUNCATED]"
                f.write(f"**Observation**: {obs}\n\n")
            f.write("---\n\n")

    print(f"Seed: 4242")
    print(f"Selected IDs: {selected_ids}")
    print(f"Exported to {out_json} and {out_md}")

if __name__ == "__main__":
    main()
