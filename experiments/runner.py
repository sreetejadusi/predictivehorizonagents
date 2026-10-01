import uuid
import json
import os
from typing import Dict, Any, Callable
from configs.config import ExperimentConfig
from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from agents.loop import run_agent_loop
from trajectories.logger import TrajectoryLogger
from evaluation.evaluator import Evaluator

class ExperimentRunner:
    def __init__(self, config: ExperimentConfig, agent_fn: Callable):
        self.config = config
        self.agent_fn = agent_fn
        self.experiment_id = f"exp_{uuid.uuid4().hex[:8]}"
        self.logger = TrajectoryLogger(self.config.output_dir)
        self.evaluator = Evaluator(self.config.evaluator_configuration)
        self.workspace = ControlledWorkspace(self.config.workspace_template)

    def run(self):
        # Load tasks
        tasks = [{"id": "task_1", "target_file": "output.txt"}]
        if os.path.exists(self.config.task_source):
            with open(self.config.task_source, "r") as f:
                tasks = json.load(f)
                
        for task in tasks:
            trajectory_id = f"traj_{uuid.uuid4().hex[:8]}"
            
            # Reset environment
            self.workspace.reset()
            tools = Tools(self.workspace)
            
            # Logger start
            self.logger.start_trajectory(self.experiment_id, trajectory_id, task, self.config.model)
            
            # Run loop
            termination_reason = run_agent_loop(
                task=task,
                tools=tools,
                logger=self.logger,
                agent_step_fn=self.agent_fn,
                budget=self.config.execution_budget
            )
            
            # Evaluate
            eval_result = self.evaluator.evaluate(task, self.workspace)
            
            # Logger finish
            self.logger.finish_trajectory(eval_result, termination_reason, final_env_state="state_snapshot_not_implemented_yet")
            self.logger.save()
            
            # Cleanup
            self.workspace.cleanup()
