#!/usr/bin/env python3
import json
import glob

files = glob.glob("results/phase4/khanal/raw/*.json")
if files:
    with open(files[0], "r") as f:
        data = json.load(f)
    print("Metadata keys:", list(data.get("metadata", {}).keys()))
    steps = data.get("steps", [])
    print(f"Total steps: {len(steps)}")
    if steps:
        print("Step 0 keys:", list(steps[0].keys()))
        print("Sample step 0 action:", steps[0].get("agent_action"))
        print("Sample step 0 tool_name:", steps[0].get("tool_name"))
        print("Sample step 0 error:", steps[0].get("error"))
        print("Sample step 0 observation preview:", str(steps[0].get("observation"))[:200])
