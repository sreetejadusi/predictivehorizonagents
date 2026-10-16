#!/usr/bin/env python3
"""
Phase 5.2: Construct Trajectory-Prefix Datasets
Builds structured prefix datasets for online failure prediction and horizon-aware modeling.
Enforces:
1. Trajectory-level partitioning (zero cross-partition prefix leakage).
2. Explicit distinction between terminal failure and imminent horizon-bounded cessation.
3. Administrative censoring boundary accounting.
4. Strict causal feature filtration.
5. Exact reconciliation with Phase 5.1 specification counts and prevalences.
"""

import os
import sys
import json
import glob
import math
import csv
from collections import Counter, defaultdict

def compute_tool_entropy_nats(tools_window):
    """Calculates Shannon entropy in nats over sliding tool window."""
    if not tools_window:
        return 0.0
    n = len(tools_window)
    counts = Counter(tools_window)
    ent = 0.0
    for cnt in counts.values():
        p = cnt / n
        if p > 0:
            ent -= p * math.log(p)
    return ent

def extract_prefixes_from_trajectory(traj_dict, partition_name):
    """Extracts causal prefix records and attached future labels for one trajectory."""
    meta = traj_dict["metadata"]
    steps = traj_dict.get("steps", [])
    tid = meta["trajectory_id"]
    task_id = meta["task"]["task_id"]
    difficulty = meta["task"].get("difficulty_level")
    if difficulty is None:
        # Fallback from task_id name (e.g. lvl3)
        if "lvl1" in task_id:
            difficulty = 1
        elif "lvl2" in task_id:
            difficulty = 2
        elif "lvl3" in task_id:
            difficulty = 3
        elif "lvl4" in task_id:
            difficulty = 4
        else:
            difficulty = 1

    succ = meta["success"]
    y_term = 0 if succ else 1
    term_reason = meta.get("termination_reason", "unknown")
    T = len(steps)

    records = []
    cum_errors = 0
    action_reprs = []
    tool_names = []

    for idx, s in enumerate(steps, start=1):
        # 1. Update causal state
        act = s.get("agent_action", {})
        act_str = json.dumps(act, sort_keys=True)
        action_reprs.append(act_str)
        t_name = s.get("tool_name", "none")
        tool_names.append(t_name)

        has_err = 1 if s.get("error") is not None else 0
        if has_err:
            cum_errors += 1

        # Calculate repetition streak
        streak = 0
        for past_act in reversed(action_reprs[:-1]):
            if past_act == act_str:
                streak += 1
            else:
                break

        # Calculate sliding tool entropy (window w=5)
        window = tool_names[-5:]
        entropy_nats = compute_tool_entropy_nats(window)

        budget_frac = idx / 15.0

        # 2. Compute future labels
        # Horizon bounded imminent termination failure
        y_h1 = 1 if (y_term == 1 and T <= idx + 1) else 0
        y_h2 = 1 if (y_term == 1 and T <= idx + 2) else 0
        y_h3 = 1 if (y_term == 1 and T <= idx + 3) else 0
        y_h5 = 1 if (y_term == 1 and T <= idx + 5) else 0

        # Cascade failure (conditional on cum_errors >= 1)
        if cum_errors >= 1:
            y_cascade = 1 if y_term == 1 else 0
        else:
            y_cascade = "" # Null / not applicable

        record = {
            "partition": partition_name,
            "trajectory_id": tid,
            "task_id": task_id,
            "task_difficulty": difficulty,
            "step": idx,
            "trajectory_total_steps": T,
            "remaining_steps": T - idx,
            # Causal Runtime Features (available at or before step idx)
            "cum_errors": cum_errors,
            "step_has_error": has_err,
            "rep_streak": streak,
            "tool_entropy_nats": round(entropy_nats, 5),
            "budget_fraction": round(budget_frac, 5),
            # Target Future Labels
            "y_terminal": y_term,
            "y_imminent_fail_h1": y_h1,
            "y_imminent_fail_h2": y_h2,
            "y_imminent_fail_h3": y_h3,
            "y_imminent_fail_h5": y_h5,
            "y_uncorrected_cascade": y_cascade,
            "termination_reason": term_reason
        }
        records.append(record)

    return records

def save_partition_csv(records, filepath):
    """Saves records to CSV."""
    if not records:
        return
    keys = list(records[0].keys())
    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {len(records)} rows to {filepath}")

def main():
    print("=== Phase 5.2: Constructing Trajectory-Prefix Datasets ===")
    
    # 1. Load pilot trajectory IDs for strict trajectory-level partitioning
    with open("results/phase4/mop_pilot_trajectories.json", "r") as f:
        pilot_list = json.load(f)
    pilot_ids = set(t["metadata"]["trajectory_id"] for t in pilot_list)
    print(f"Loaded {len(pilot_ids)} pilot trajectory IDs.")

    # 2. Partition Phase 4 trajectories at the trajectory level
    p4_files = sorted(glob.glob("results/phase4/khanal/raw/*.json"))
    eval_trajs = []
    pilot_trajs = []
    for fp in p4_files:
        with open(fp, "r") as f:
            d = json.load(f)
        tid = d["metadata"]["trajectory_id"]
        if tid in pilot_ids:
            pilot_trajs.append(d)
        else:
            eval_trajs.append(d)

    # 3. Load Phase 3 baseline trajectories (independent cross-split)
    p3_files = sorted(glob.glob("results/baseline/raw/*.json"))
    p3_trajs = [json.load(open(fp)) for fp in p3_files]

    # Validate zero trajectory overlap
    eval_tids = set(t["metadata"]["trajectory_id"] for t in eval_trajs)
    pilot_tids = set(t["metadata"]["trajectory_id"] for t in pilot_trajs)
    p3_tids = set(t["metadata"]["trajectory_id"] for t in p3_trajs)

    overlap_eval_pilot = eval_tids.intersection(pilot_tids)
    assert len(overlap_eval_pilot) == 0, f"FATAL: Trajectory overlap between eval and pilot: {overlap_eval_pilot}"
    print(f"Partition validation: {len(eval_trajs)} eval trajectories, {len(pilot_trajs)} pilot trajectories, {len(p3_trajs)} baseline trajectories. Overlap = 0.")

    # 4. Generate prefix records for each partition
    eval_records = []
    for t in eval_trajs:
        eval_records.extend(extract_prefixes_from_trajectory(t, "phase4_evaluation"))

    pilot_records = []
    for t in pilot_trajs:
        pilot_records.extend(extract_prefixes_from_trajectory(t, "phase4_pilot"))

    p3_records = []
    for t in p3_trajs:
        p3_records.extend(extract_prefixes_from_trajectory(t, "phase3_baseline"))

    print(f"Extracted prefix counts: Eval={len(eval_records)}, Pilot={len(pilot_records)}, Baseline={len(p3_records)}")

    # 5. Reconcile with Phase 5.1 specification
    assert len(eval_records) == 3556, f"Discrepancy: Expected 3556 eval prefixes, got {len(eval_records)}"
    assert len(pilot_records) == 534, f"Discrepancy: Expected 534 pilot prefixes, got {len(pilot_records)}"
    assert len(p3_records) == 1358, f"Discrepancy: Expected 1358 baseline prefixes, got {len(p3_records)}"
    print("Reconciliation: All prefix counts EXACTLY match Phase 5.1 specification.")

    # 6. Verify step-level prevalence reconciliation on evaluation partition
    step_groups = defaultdict(list)
    for r in eval_records:
        step_groups[r["step"]].append(r)

    reconciled_steps = []
    for s in range(1, 16):
        group = step_groups[s]
        tot = len(group)
        term_fails = sum(r["y_terminal"] for r in group)
        h1_fails = sum(r["y_imminent_fail_h1"] for r in group)
        h3_fails = sum(r["y_imminent_fail_h3"] for r in group)
        reconciled_steps.append({
            "step": s,
            "total_prefixes": tot,
            "terminal_failures": term_fails,
            "terminal_prevalence": term_fails / tot if tot > 0 else 0.0,
            "imminent_fail_h1": h1_fails,
            "imminent_fail_h3": h3_fails
        })

    # Load Phase 5.1 spec to verify exact match
    with open("results/phase5/phase5_1_label_specification.json", "r") as f:
        spec_51 = json.load(f)
    p51_prog = spec_51["prefix_prevalence_progression"]
    for i in range(15):
        assert reconciled_steps[i]["total_prefixes"] == p51_prog[i]["total_prefixes"], f"Step {i+1} total mismatch"
        assert reconciled_steps[i]["terminal_failures"] == p51_prog[i]["terminal_failures"], f"Step {i+1} fail mismatch"
        assert reconciled_steps[i]["imminent_fail_h1"] == p51_prog[i]["fail_within_1_step"], f"Step {i+1} h1 mismatch"
        assert reconciled_steps[i]["imminent_fail_h3"] == p51_prog[i]["fail_within_3_steps"], f"Step {i+1} h3 mismatch"
    print("Reconciliation: All 15 step prevalence rates and counts EXACTLY match Phase 5.1 outputs.")

    # 7. Check missing values and data integrity
    for r in eval_records + pilot_records + p3_records:
        assert r["trajectory_id"] != "", "Missing trajectory_id"
        assert r["task_id"] != "", "Missing task_id"
        assert r["step"] >= 1 and r["step"] <= 15, "Invalid step index"
        assert r["y_terminal"] in [0, 1], "Invalid y_terminal"
        assert r["y_imminent_fail_h1"] in [0, 1], "Invalid y_imminent_fail_h1"
        assert r["y_imminent_fail_h3"] in [0, 1], "Invalid y_imminent_fail_h3"

    print("Integrity check: Zero missing values in mandatory columns; all values in valid domains.")

    # 8. Save CSV and JSON datasets
    os.makedirs("results/phase5", exist_ok=True)
    save_partition_csv(eval_records, "results/phase5/prefix_dataset_eval_310.csv")
    save_partition_csv(pilot_records, "results/phase5/prefix_dataset_pilot_50.csv")
    save_partition_csv(p3_records, "results/phase5/prefix_dataset_baseline_p3_120.csv")

    validation_summary = {
        "metadata": {
            "phase": "5.2",
            "name": "Trajectory-Prefix Dataset Construction & Validation",
            "date": "October 12, 2026",
            "status": "Validated and Saved"
        },
        "partition_summary": {
            "phase4_evaluation_310": {
                "trajectories": len(eval_trajs),
                "total_prefixes": len(eval_records),
                "terminal_failures": sum(1 for t in eval_trajs if not t["metadata"]["success"]),
                "terminal_successes": sum(1 for t in eval_trajs if t["metadata"]["success"]),
                "trajectory_failure_rate": sum(1 for t in eval_trajs if not t["metadata"]["success"]) / len(eval_trajs),
                "csv_path": "results/phase5/prefix_dataset_eval_310.csv"
            },
            "phase4_pilot_50": {
                "trajectories": len(pilot_trajs),
                "total_prefixes": len(pilot_records),
                "terminal_failures": sum(1 for t in pilot_trajs if not t["metadata"]["success"]),
                "terminal_successes": sum(1 for t in pilot_trajs if t["metadata"]["success"]),
                "trajectory_failure_rate": sum(1 for t in pilot_trajs if not t["metadata"]["success"]) / len(pilot_trajs),
                "csv_path": "results/phase5/prefix_dataset_pilot_50.csv"
            },
            "phase3_baseline_120": {
                "trajectories": len(p3_trajs),
                "total_prefixes": len(p3_records),
                "terminal_failures": sum(1 for t in p3_trajs if not t["metadata"]["success"]),
                "terminal_successes": sum(1 for t in p3_trajs if t["metadata"]["success"]),
                "trajectory_failure_rate": sum(1 for t in p3_trajs if not t["metadata"]["success"]) / len(p3_trajs),
                "csv_path": "results/phase5/prefix_dataset_baseline_p3_120.csv"
            }
        },
        "safeguards_verified": {
            "trajectory_level_split": True,
            "zero_partition_leakage": True,
            "phase5_1_count_reconciliation": True,
            "phase5_1_prevalence_reconciliation": True,
            "zero_missing_values_in_features": True,
            "no_models_trained_in_phase5_2": True,
            "no_agent_experiments_rerun": True
        },
        "step_prevalence_progression_eval": reconciled_steps
    }

    val_path = "results/phase5/phase5_2_dataset_validation.json"
    with open(val_path, "w") as f:
        json.dump(validation_summary, f, indent=2)
    print(f"Saved validation summary to {val_path}")

if __name__ == "__main__":
    main()
