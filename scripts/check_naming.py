#!/usr/bin/env python3
import os
import glob
import json

raw_files = glob.glob("results/phase4/khanal/raw/*.json")
with open(raw_files[0], "r") as f:
    d = json.load(f)
tid = d["metadata"]["trajectory_id"]
expected_file = f"results/phase4/khanal/raw/{tid}.json"
print("TID:", tid)
print("Expected file exists?", os.path.exists(expected_file))
