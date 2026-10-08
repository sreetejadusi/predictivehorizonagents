import json
import os
from typing import Dict, Any, List
from datetime import datetime

class TrajectoryLogger:
    def __init__(self, output_dir: str):
        self.raw_dir = os.path.join(output_dir, "raw")
        os.makedirs(self.raw_dir, exist_ok=True)
        self.steps = []
        self.metadata = {}

    def start_trajectory(self, experiment_id: str, trajectory_id: str, task: Dict[str, Any], model: str):
        self.metadata = {
            "experiment_id": experiment_id,
            "trajectory_id": trajectory_id,
            "task": task,
            "model": model,
            "total_steps": 0,
            "total_tool_calls": 0,
            "total_tokens": {"input": 0, "output": 0, "total": 0},
            "total_latency": {"model": 0.0, "tool": 0.0, "total": 0.0},
            "termination_reason": None,
            "success": False,
            "partial_completion": False,
            "failure_step": None,
            "evaluator_result": None,
            "final_environment_state": None
        }
        self.steps = []

    def log_step(self, step_data: Dict[str, Any]):
        self.steps.append(step_data)
        self.metadata["total_steps"] += 1
        if step_data.get("tool_name"):
            self.metadata["total_tool_calls"] += 1
            
        tokens = step_data.get("tokens", {})
        self.metadata["total_tokens"]["input"] += tokens.get("input", 0)
        self.metadata["total_tokens"]["output"] += tokens.get("output", 0)
        self.metadata["total_tokens"]["total"] += tokens.get("total", 0)
        
        latency = step_data.get("latency", {})
        self.metadata["total_latency"]["model"] += latency.get("model", 0.0)
        self.metadata["total_latency"]["tool"] += latency.get("tool", 0.0)
        self.metadata["total_latency"]["total"] += latency.get("total", 0.0)

    def finish_trajectory(self, evaluator_result: Dict[str, Any], termination_reason: str, final_env_state: Any):
        self.metadata["evaluator_result"] = evaluator_result
        self.metadata["termination_reason"] = termination_reason
        self.metadata["success"] = evaluator_result.get("success", False)
        self.metadata["partial_completion"] = evaluator_result.get("partial_completion", False)
        self.metadata["failure_step"] = evaluator_result.get("failure_step", None)
        self.metadata["final_environment_state"] = final_env_state

    def save(self):
        if not self.metadata.get("trajectory_id"):
            return
        filepath = os.path.join(self.raw_dir, f"{self.metadata['trajectory_id']}.json")
        data = {
            "metadata": self.metadata,
            "steps": self.steps
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
