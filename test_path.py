import os
import uuid
import json

output_dir = os.path.normpath(os.path.abspath("results/phase4/khanal"))
raw_dir = os.path.join(output_dir, "raw")
os.makedirs(raw_dir, exist_ok=True)
tid = "api_workflows_lvl3_01"
trajectory_id = f"traj_{tid}_rep1_{uuid.uuid4().hex[:4]}"
filepath = os.path.join(raw_dir, f"{trajectory_id}.json")
print("Path:", filepath)
try:
    with open(filepath, "w") as f:
        json.dump({"test": 1}, f)
    print("Success")
except Exception as e:
    print(f"Error: {e}")
