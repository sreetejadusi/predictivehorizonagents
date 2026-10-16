#!/usr/bin/env python3
import csv
from collections import defaultdict, Counter

def load_csv(path):
    with open(path, "r") as f:
        return list(csv.DictReader(f))

pilot = load_csv("results/phase5/prefix_dataset_pilot_50.csv")
eval_data = load_csv("results/phase5/prefix_dataset_eval_310.csv")
p3 = load_csv("results/phase5/prefix_dataset_baseline_p3_120.csv")

def get_trajs_and_tasks(data):
    trajs = {}
    tasks = defaultdict(list)
    for r in data:
        tid = r["trajectory_id"]
        task_id = r["task_id"]
        if tid not in trajs:
            trajs[tid] = {
                "task_id": task_id,
                "y_terminal": int(r["y_terminal"]),
                "difficulty": int(r["task_difficulty"])
            }
            tasks[task_id].append(tid)
    return trajs, tasks

p_trajs, p_tasks = get_trajs_and_tasks(pilot)
e_trajs, e_tasks = get_trajs_and_tasks(eval_data)
p3_trajs, p3_tasks = get_trajs_and_tasks(p3)

print(f"Pilot: {len(p_trajs)} trajectories across {len(p_tasks)} tasks.")
print(f"Eval: {len(e_trajs)} trajectories across {len(e_tasks)} tasks.")
print(f"Phase 3: {len(p3_trajs)} trajectories across {len(p3_tasks)} tasks.")

# Overlap of tasks
overlap_p_e = set(p_tasks.keys()).intersection(set(e_tasks.keys()))
print(f"Task overlap between Pilot and Eval: {len(overlap_p_e)} tasks.")

# Disjoint tasks?
only_pilot_tasks = set(p_tasks.keys()) - set(e_tasks.keys())
only_eval_tasks = set(e_tasks.keys()) - set(p_tasks.keys())
print(f"Tasks strictly in Pilot: {len(only_pilot_tasks)}")
print(f"Tasks strictly in Eval: {len(only_eval_tasks)}")

# Task counts in eval
eval_reps_per_task = [len(tids) for tids in e_tasks.values()]
print(f"Eval trajectories per task: Counter: {Counter(eval_reps_per_task)}")

pilot_reps_per_task = [len(tids) for tids in p_tasks.values()]
print(f"Pilot trajectories per task: Counter: {Counter(pilot_reps_per_task)}")

# Overlap between Phase 4 (pilot + eval) and Phase 3
p4_tasks = set(p_tasks.keys()).union(set(e_tasks.keys()))
overlap_p4_p3 = p4_tasks.intersection(set(p3_tasks.keys()))
print(f"Phase 4 vs Phase 3 task overlap: {len(overlap_p4_p3)} tasks.")
print(f"Phase 3 total tasks: {len(p3_tasks)}")
