#!/usr/bin/env python3
import csv
import os

with open("results/phase5/prefix_dataset_pilot_50.csv", "r") as f:
    pilot_rows = list(csv.DictReader(f))

pilot_tids = set(r["trajectory_id"] for r in pilot_rows)
print(f"Pilot trajectories: {len(pilot_tids)}, prefixes: {len(pilot_rows)}")
missing = [tid for tid in pilot_tids if not os.path.exists(f"results/phase4/khanal/raw/{tid}.json")]
print(f"Missing pilot raw files: {len(missing)}")
