import json
import os
import hashlib
import uuid
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from configs.config import ExperimentConfig
from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from agents.loop import run_agent_loop
from trajectories.logger import TrajectoryLogger
from evaluation.evaluator import Evaluator
from experiments.model_bridge import AgentModel

def hash_corpus(tasks_dir="tasks"):
    hasher = hashlib.sha256()
    # Sort files to ensure stable hash
    all_files = []
    for root, _, files in os.walk(tasks_dir):
        for f in files:
            if f.endswith(".json"):
                all_files.append(os.path.join(root, f))
    
    for f in sorted(all_files):
        with open(f, "rb") as file_data:
            hasher.update(file_data.read())
            
    return hasher.hexdigest(), len(all_files)

class BaselineAgent:
    def __init__(self, model_id: str):
        self.model = AgentModel(model_id)
        self.model.load()
        self.reset()

    def reset(self):
        self.history = ""
        self.step_num = 1

    def step(self, task, observation):
        self.history += f"Step {self.step_num} Observation: {observation}\n"
        raw_output, stats = self.model.generate(task, self.history)
        self.history += f"Step {self.step_num} Action: {raw_output}\n"
        self.step_num += 1
        
        try:
            parsed = self.model.parse_action(raw_output)
            return {
                "action": parsed["action"],
                "tokens": stats
            }
        except Exception as e:
            # If parse fails, still return stats but no action
            return {
                "action": {"name": "parse_error", "kwargs": {"error": str(e), "raw": raw_output}},
                "tokens": stats
            }

def run_pilot():
    corpus_hash, total_tasks = hash_corpus()
    print(f"Corpus Hash: {corpus_hash} | Total Tasks: {total_tasks}")
    
    # 6 tasks representing the matrix for the pilot
    pilot_tasks_paths = [
        "tasks/file_manipulation/file_manipulation_lvl1_01.json",
        "tasks/data_processing/data_processing_lvl2_01.json",
        "tasks/programming_debugging/programming_debugging_lvl3_01.json",
        "tasks/multi_step_analysis/multi_step_analysis_lvl4_01.json",
        "tasks/api_workflows/api_workflows_lvl1_01.json",
        "tasks/composite/composite_lvl2_01.json"
    ]
    
    tasks = []
    for p in pilot_tasks_paths:
        with open(p, "r") as f:
            tasks.append(json.load(f))
            
    config = ExperimentConfig(
        model="Qwen/Qwen2.5-7B-Instruct",
        output_dir="results/pilot",
        execution_budget=15
    )
    
    # Write experiment metadata
    os.makedirs(config.output_dir, exist_ok=True)
    exp_metadata = {
        "experiment_id": f"exp_pilot_{uuid.uuid4().hex[:8]}",
        "corpus_hash": corpus_hash,
        "total_corpus_tasks": total_tasks,
        "pilot_tasks": [t["task_id"] for t in tasks],
        "methodology_version": "3.5_baseline_v1",
        "model": config.model
    }
    with open(os.path.join(config.output_dir, "metadata.json"), "w") as f:
        json.dump(exp_metadata, f, indent=2)
        
    logger = TrajectoryLogger(config.output_dir)
    evaluator = Evaluator(config.evaluator_configuration)
    workspace = ControlledWorkspace(config.workspace_template)
    
    agent = BaselineAgent(config.model)
    
    for task in tasks:
        print(f"\n--- Running Task: {task['task_id']} ---")
        trajectory_id = f"traj_{uuid.uuid4().hex[:8]}"
        
        # Reset env & agent
        workspace.reset()
        workspace.initialize()
        for k, v in task.get("initial_workspace_state", {}).get("files", {}).items():
            full = workspace.get_path(k)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w") as f:
                f.write(v)
                
        tools = Tools(workspace)
        agent.reset()
        
        logger.start_trajectory(exp_metadata["experiment_id"], trajectory_id, task, config.model)
        
        termination_reason = run_agent_loop(
            task=task,
            tools=tools,
            logger=logger,
            agent_step_fn=agent.step,
            budget=config.execution_budget
        )
        
        eval_result = evaluator.evaluate(task, workspace)
        logger.finish_trajectory(eval_result, termination_reason, final_env_state="state_snapshot_not_implemented")
        logger.save()
        
        print(f"Task finished. Termination: {termination_reason}. Success: {eval_result.get('success', False)}")
        
        workspace.cleanup()
        
if __name__ == "__main__":
    run_pilot()
