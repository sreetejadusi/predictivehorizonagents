import json
import os
import hashlib
import uuid
import sys
import time
from datetime import datetime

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
    all_files = []
    for root, _, files in os.walk(tasks_dir):
        for f in files:
            if f.endswith(".json"):
                all_files.append(os.path.join(root, f))
    
    for f in sorted(all_files):
        with open(f, "rb") as file_data:
            hasher.update(file_data.read())
            
    return hasher.hexdigest(), len(all_files), sorted(all_files)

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
            return {
                "action": {"name": "parse_error", "kwargs": {"error": str(e), "raw": raw_output}},
                "tokens": stats
            }

def run_baseline():
    corpus_hash, total_tasks, all_files = hash_corpus()
    print(f"Corpus Hash: {corpus_hash} | Total Tasks: {total_tasks}")
    
    if total_tasks != 120:
        print("ERROR: Total tasks is not 120!")
        sys.exit(1)
        
    tasks = []
    for p in all_files:
        with open(p, "r") as f:
            tasks.append(json.load(f))
            
    config = ExperimentConfig(
        model="Qwen/Qwen2.5-7B-Instruct",
        output_dir="results/baseline",
        execution_budget=15
    )
    
    os.makedirs(config.output_dir, exist_ok=True)
    exp_metadata = {
        "experiment_id": f"exp_baseline_{uuid.uuid4().hex[:8]}",
        "corpus_hash": corpus_hash,
        "total_corpus_tasks": total_tasks,
        "methodology_version": "3.5_baseline_v1",
        "model": config.model,
        "repetitions_per_task": 1
    }
    with open(os.path.join(config.output_dir, "metadata.json"), "w") as f:
        json.dump(exp_metadata, f, indent=2)
        
    logger = TrajectoryLogger(config.output_dir)
    evaluator = Evaluator(config.evaluator_configuration)
    workspace = ControlledWorkspace(config.workspace_template)
    
    agent = BaselineAgent(config.model)
    
    start_time = time.time()
    
    import glob
    existing_trajectories = glob.glob(os.path.join(config.output_dir, "raw", "traj_*.json"))
    completed_task_ids = set()
    for tr in existing_trajectories:
        try:
            with open(tr, "r") as tr_file:
                tr_data = json.load(tr_file)
                completed_task_ids.add(tr_data["metadata"]["task"]["task_id"])
        except:
            pass

    for i, task in enumerate(tasks):
        if task['task_id'] in completed_task_ids:
            print(f"\n[{i+1}/{total_tasks}] SKIPPING Task: {task['task_id']} (Already completed)")
            continue
            
        print(f"\n[{i+1}/{total_tasks}] Running Task: {task['task_id']}")
        trajectory_id = f"traj_{task['task_id']}_{uuid.uuid4().hex[:4]}"
        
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
        logger.finish_trajectory(eval_result, termination_reason, final_env_state=None)
        logger.save()
        
        print(f"Task finished. Termination: {termination_reason}. Success: {eval_result.get('success', False)}")
        workspace.cleanup()
        
    end_time = time.time()
    print(f"\nAll 120 tasks completed in {(end_time - start_time) / 60:.2f} minutes.")
        
if __name__ == "__main__":
    run_baseline()
