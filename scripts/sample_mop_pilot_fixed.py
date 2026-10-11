import json
import glob
import os

def main():
    expected_ids = [
        "traj_file_manipulation_lvl3_01_rep3_5460", "traj_composite_lvl1_03_rep2_3510", 
        "traj_api_workflows_lvl1_05_rep3_047f", "traj_programming_debugging_lvl2_01_rep1_1e3b", 
        "traj_file_manipulation_lvl2_02_rep2_d27f", "traj_file_manipulation_lvl1_05_rep3_1bd9", 
        "traj_data_processing_lvl3_05_rep3_c21b", "traj_data_processing_lvl2_02_rep3_1a0a", 
        "traj_composite_lvl3_02_rep2_fdb4", "traj_multi_step_analysis_lvl2_03_rep3_a41a", 
        "traj_multi_step_analysis_lvl1_05_rep1_db4a", "traj_api_workflows_lvl1_05_rep1_f587", 
        "traj_multi_step_analysis_lvl1_01_rep1_b53f", "traj_composite_lvl2_02_rep3_a7f7", 
        "traj_composite_lvl2_02_rep2_ed95", "traj_multi_step_analysis_lvl4_03_rep3_ed82", 
        "traj_programming_debugging_lvl3_05_rep3_3332", "traj_multi_step_analysis_lvl1_02_rep1_4c5f", 
        "traj_composite_lvl1_01_rep2_8dc6", "traj_api_workflows_lvl1_05_rep2_64e2", 
        "traj_composite_lvl1_02_rep2_6024", "traj_multi_step_analysis_lvl2_02_rep1_18c2", 
        "traj_composite_lvl1_05_rep1_1efb", "traj_composite_lvl3_01_rep3_b44f", 
        "traj_data_processing_lvl4_03_rep2_cf4d", "traj_composite_lvl1_01_rep3_a0c8", 
        "traj_composite_lvl2_05_rep1_45ac", "traj_data_processing_lvl1_01_rep2_492a", 
        "traj_programming_debugging_lvl4_03_rep2_8340", "traj_multi_step_analysis_lvl4_03_rep1_1df3", 
        "traj_programming_debugging_lvl3_05_rep1_fbe0", "traj_programming_debugging_lvl2_03_rep2_c402", 
        "traj_composite_lvl4_05_rep3_4440", "traj_file_manipulation_lvl4_02_rep1_b2f5", 
        "traj_api_workflows_lvl3_01_rep2_9c35", "traj_api_workflows_lvl1_01_rep3_23fc", 
        "traj_data_processing_lvl3_05_rep2_67b9", "traj_composite_lvl2_04_rep3_e8dc", 
        "traj_multi_step_analysis_lvl2_04_rep1_1c52", "traj_file_manipulation_lvl1_01_rep3_8a32", 
        "traj_programming_debugging_lvl1_04_rep2_3954", "traj_file_manipulation_lvl2_03_rep1_bcaf", 
        "traj_file_manipulation_lvl2_04_rep3_f094", "traj_data_processing_lvl3_03_rep2_538b", 
        "traj_composite_lvl2_04_rep2_844a", "traj_data_processing_lvl4_04_rep3_702a", 
        "traj_programming_debugging_lvl1_03_rep2_222c", "traj_multi_step_analysis_lvl4_01_rep2_9e27", 
        "traj_multi_step_analysis_lvl1_03_rep3_f6a5", "traj_data_processing_lvl2_01_rep3_36e8"
    ]

    raw_dir = "results/phase4/khanal/raw"
    pilot_data = []
    
    total_non_empty_actions = 0
    total_non_empty_obs = 0

    for tid in expected_ids:
        fpath = os.path.join(raw_dir, f"{tid}.json")
        with open(fpath, "r") as f:
            data = json.load(f)
        
        metadata = data.get("metadata", {})
        
        # Strip evaluator outcomes
        clean_metadata = {
            "trajectory_id": tid,
            "experiment_id": metadata.get("experiment_id"),
            "task_id": metadata.get("task", {}).get("task_id"),
            "total_steps": metadata.get("total_steps")
        }

        # Preserve chronological steps accurately
        clean_steps = []
        for step in data.get("steps", []):
            action = step.get("agent_action")
            obs = step.get("tool_output")
            err = step.get("error")
            
            if action is not None:
                total_non_empty_actions += 1
            if obs is not None or err is not None:
                total_non_empty_obs += 1

            clean_step = {
                "step_number": step.get("step_number"),
                "agent_action": action,
                "tool_output": obs,
                "error": err
            }
            clean_steps.append(clean_step)
        
        pilot_data.append({
            "metadata": clean_metadata,
            "steps": clean_steps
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
                action = step.get("agent_action") or {}
                f.write(f"### Step {step.get('step_number', i+1)}\n")
                f.write(f"**Action**: `{action.get('name')}`\n")
                f.write(f"**Args**: `{json.dumps(action.get('kwargs', {}))}`\n")
                
                # Truncate observation if too long
                obs = str(step.get("tool_output") or "")
                err = str(step.get("error") or "")
                
                full_obs = obs + ("\nError: " + err if err else "")
                
                if len(full_obs) > 500:
                    full_obs = full_obs[:500] + "... [TRUNCATED]"
                f.write(f"**Observation**: {full_obs}\n\n")
            f.write("---\n\n")

    print(f"Verified Trajectories: {len(pilot_data)}")
    print(f"Total Non-Empty Actions: {total_non_empty_actions}")
    print(f"Total Non-Empty Observations: {total_non_empty_obs}")

if __name__ == "__main__":
    main()
