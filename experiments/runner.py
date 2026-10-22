import uuid
import json
import os
from typing import Dict, Any, Callable, Optional
from configs.config import ExperimentConfig
from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from agents.loop import run_agent_loop
from trajectories.logger import TrajectoryLogger
from evaluation.evaluator import Evaluator
from agents.interventions import (
    InterventionHandler,
    RiskGatedSupervisoryController
)

class ExperimentRunner:
    def __init__(
        self,
        config: ExperimentConfig,
        agent_fn: Callable,
        intervention_handler: Optional[InterventionHandler] = None
    ):
        self.config = config
        self.agent_fn = agent_fn
        self.intervention_handler = intervention_handler

        # Connect supervisory controller if enabled in config and no explicit handler provided
        if self.intervention_handler is None:
            if getattr(self.config, "supervisory_control", False) or getattr(self.config, "controller_type", None) == "risk_gated":
                ctrl_cfg = getattr(self.config, "controller_configuration", {}) or {}
                try:
                    self.intervention_handler = RiskGatedSupervisoryController(**ctrl_cfg)
                except Exception:
                    # Fail-open principle: controller construction failure fails open to unassisted baseline
                    self.intervention_handler = None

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
            
            # Reset environment and populate initial workspace state if specified
            self.workspace.reset()
            if isinstance(task, dict) and "initial_workspace_state" in task:
                for k, v in task.get("initial_workspace_state", {}).get("files", {}).items():
                    full_p = self.workspace.get_path(k)
                    os.makedirs(os.path.dirname(full_p), exist_ok=True)
                    with open(full_p, "w", encoding="utf-8") as f:
                        f.write(v)
            tools = Tools(self.workspace)

            # Reset controller state between trajectories to prevent cross-trajectory leakage
            if self.intervention_handler is not None and hasattr(self.intervention_handler, "reset"):
                self.intervention_handler.reset()
            
            # Logger start
            self.logger.start_trajectory(self.experiment_id, trajectory_id, task, self.config.model)
            if self.intervention_handler is not None:
                self.logger.metadata["supervisory_control"] = True
                self.logger.metadata["controller_type"] = self.intervention_handler.__class__.__name__
            else:
                self.logger.metadata["supervisory_control"] = False
                self.logger.metadata["controller_type"] = None
            
            # Run loop with optional intervention handler
            termination_reason = run_agent_loop(
                task=task,
                tools=tools,
                logger=self.logger,
                agent_step_fn=self.agent_fn,
                budget=self.config.execution_budget,
                intervention_handler=self.intervention_handler
            )
            
            # Evaluate
            eval_result = self.evaluator.evaluate(task, self.workspace)
            
            # Snapshot final environment state if initialized
            try:
                final_env_state = self.workspace.snapshot("final_state")
            except Exception:
                final_env_state = "snapshot_unavailable"

            # Logger finish
            self.logger.finish_trajectory(eval_result, termination_reason, final_env_state=final_env_state)
            self.logger.save()
            
            # Cleanup
            self.workspace.cleanup()
