import json
import os
import hashlib
import uuid
import sys
import time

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

class KhanalPhase4Agent:
    def __init__(self, model_id: str, temperature: float = 0.7):
        self.model = AgentModel(model_id)
        self.model.load()
        self.temperature = temperature
        self.reset()

    def reset(self):
        self.history = ""
        self.step_num = 1

    def step(self, task, observation):
        self.history += f"Step {self.step_num} Observation: {observation}\n"
        raw_output, stats = self.model.generate(
            task, 
            self.history, 
            do_sample=True, 
            temperature=self.temperature
        )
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

# --- Cross-Platform Windows & Google Drive Fixes ---
original_fetch_api = Tools.fetch_api
def patched_fetch_api(self, url: str) -> str:
    # Replace illegal Windows filename characters that appear in mock URIs
    safe_url = url.replace('?', '_Q_').replace(':', '_C_')
    return original_fetch_api(self, safe_url)
Tools.fetch_api = patched_fetch_api

original_save = TrajectoryLogger.save
def patched_save(self):
    import time
    # Google Drive sync on Windows can temporarily lock directories, causing Errno 22 or 13.
    for attempt in range(5):
        try:
            # Also normalize path to avoid mixed slashes issues
            if self.metadata.get("trajectory_id"):
                filepath = os.path.join(self.raw_dir, f"{self.metadata['trajectory_id']}.json")
                filepath = os.path.normpath(os.path.abspath(filepath))
                data = {"metadata": self.metadata, "steps": self.steps}
                with open(filepath, "w") as f:
                    json.dump(data, f, indent=2)
            break
        except OSError as e:
            if attempt == 4:
                raise e
            print(f"\n[Warning] File system locked (Drive sync?). Retrying save in 2s... ({e})")
            time.sleep(2)
TrajectoryLogger.save = patched_save
# --------------------------------

def run_phase4_collection():
    corpus_hash, total_tasks, all_files = hash_corpus()
    
    if total_tasks != 120:
        print("ERROR: Total tasks is not 120!")
        sys.exit(1)
        
    tasks = []
    for p in all_files:
        with open(p, "r") as f:
            tasks.append(json.load(f))
            
    config = ExperimentConfig(
        model="Qwen/Qwen2.5-7B-Instruct",
        output_dir="results/phase4/khanal",
        execution_budget=15
    )
    
    # K=3 per protocol
    K_REPEATS = 3
    TEMPERATURE = 0.7
    
    os.makedirs(os.path.join(config.output_dir, "raw"), exist_ok=True)
    exp_metadata = {
        "experiment_id": f"exp_phase4_khanal_{uuid.uuid4().hex[:8]}",
        "corpus_hash": corpus_hash,
        "total_corpus_tasks": total_tasks,
        "methodology_version": "phase4_khanal_k3",
        "model": config.model,
        "repetitions_per_task": K_REPEATS,
        "temperature": TEMPERATURE
    }
    with open(os.path.join(config.output_dir, "metadata.json"), "w") as f:
        json.dump(exp_metadata, f, indent=2)
        
    logger = TrajectoryLogger(config.output_dir)
    evaluator = Evaluator(config.evaluator_configuration)
    workspace = ControlledWorkspace(config.workspace_template)
    
    agent = KhanalPhase4Agent(config.model, temperature=TEMPERATURE)
    
    import glob
    existing_trajectories = glob.glob(os.path.join(config.output_dir, "raw", "traj_*.json"))
    completed_task_counts = {}
    for tr in existing_trajectories:
        try:
            with open(tr, "r") as tr_file:
                tr_data = json.load(tr_file)
                tid = tr_data["metadata"]["task"]["task_id"]
                completed_task_counts[tid] = completed_task_counts.get(tid, 0) + 1
        except:
            pass

    for i, task in enumerate(tasks):
        tid = task['task_id']
        current_runs = completed_task_counts.get(tid, 0)
        
        while current_runs < K_REPEATS:
            print(f"\n[{i+1}/{total_tasks}] Running Task: {tid} (Repeat {current_runs+1}/{K_REPEATS})")
            trajectory_id = f"traj_{tid}_rep{current_runs+1}_{uuid.uuid4().hex[:4]}"
            
            workspace.reset()
            workspace.initialize()
            for k, v in task.get("initial_workspace_state", {}).get("files", {}).items():
                safe_k = k.replace('?', '_Q_').replace(':', '_C_')
                full = workspace.get_path(safe_k)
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
            current_runs += 1

            # Auto-sync to GitHub
            try:
                import subprocess
                subprocess.run(["git", "add", "-f", "results/phase4/khanal/raw/"], check=False)
                subprocess.run(["git", "commit", "-m", f"Auto-save: {trajectory_id}"], check=False)
                subprocess.run(["git", "push"], check=False)
            except Exception as e:
                print(f"[Warning] Failed to auto-push to GitHub: {e}")

if __name__ == "__main__":
    run_phase4_collection()
