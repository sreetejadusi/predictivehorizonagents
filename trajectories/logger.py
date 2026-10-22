from __future__ import annotations
import json
import os
from typing import Dict, Any, List, Optional
from datetime import datetime

class TrajectoryLogger:
    def __init__(self, output_dir: str):
        self.raw_dir = os.path.join(output_dir, "raw")
        os.makedirs(self.raw_dir, exist_ok=True)
        self.steps = []
        self.metadata = {}

    def start_trajectory(
        self,
        experiment_id: str,
        trajectory_id: str,
        task: Dict[str, Any],
        model: Optional[str] = None,
        model_id: Optional[str] = None,
        **kwargs
    ):
        chosen_model = model or model_id or kwargs.get("model_name") or "unknown_model"
        self.metadata = {
            "experiment_id": experiment_id,
            "trajectory_id": trajectory_id,
            "task": task,
            "model": chosen_model,
            "model_id": chosen_model,
            "total_steps": 0,
            "total_tool_calls": 0,
            "total_tokens": {"input": 0, "output": 0, "total": 0},
            "total_latency": {"model": 0.0, "tool": 0.0, "controller": 0.0, "total": 0.0},
            "termination_reason": None,
            "success": False,
            "partial_completion": False,
            "failure_step": None,
            "evaluator_result": None,
            "final_environment_state": None,
            "interventions": [],
            "total_interventions": 0,
            "intervention_types": {},
            "reassessments": [],
            "total_reassessments": 0,
            "risk_evaluations": [],
            "total_risk_evaluations": 0,
            "recovery_evaluations": [],
            "total_recovery_evaluations": 0,
            "suppressed_interventions": [],
            "total_suppressed_interventions": 0
        }
        self.steps = []

    def log_step(self, step_data: Dict[str, Any]):
        self.steps.append(step_data)
        self.metadata["total_steps"] += 1

        # Only increment tool calls if the tool was actually dispatched (not blocked by supervisor)
        is_blocked = step_data.get("intervention", {}).get("blocked", False) if isinstance(step_data.get("intervention"), dict) else False
        if step_data.get("tool_name") and not is_blocked:
            self.metadata["total_tool_calls"] += 1
            
        tokens = step_data.get("tokens", {})
        self.metadata["total_tokens"]["input"] += tokens.get("input", 0)
        self.metadata["total_tokens"]["output"] += tokens.get("output", 0)
        self.metadata["total_tokens"]["total"] += tokens.get("total", 0)
        
        latency = step_data.get("latency", {})
        self.metadata["total_latency"]["model"] += latency.get("model", 0.0)
        self.metadata["total_latency"]["tool"] += latency.get("tool", 0.0)
        if "controller" in latency:
            if "controller" not in self.metadata["total_latency"]:
                self.metadata["total_latency"]["controller"] = 0.0
            self.metadata["total_latency"]["controller"] += latency.get("controller", 0.0)
        self.metadata["total_latency"]["total"] += latency.get("total", 0.0)

        # Record structured intervention telemetry
        interv = step_data.get("intervention")
        if isinstance(interv, dict):
            action_id = interv.get("action_id", "ACT_0")
            if action_id != "ACT_0":
                if "interventions" not in self.metadata:
                    self.metadata["interventions"] = []
                    self.metadata["total_interventions"] = 0
                    self.metadata["intervention_types"] = {}
                self.metadata["interventions"].append({
                    "step": step_data.get("step_number", self.metadata["total_steps"]),
                    "action_id": action_id,
                    "blocked": interv.get("blocked", False),
                    "prompt_injected": interv.get("prompt_injected", False),
                    "injected_tokens": interv.get("injected_tokens", 0),
                    "metadata": interv.get("metadata", {})
                })
                self.metadata["total_interventions"] += 1
                self.metadata["intervention_types"][action_id] = (
                    self.metadata["intervention_types"].get(action_id, 0) + 1
                )

            # Record structured reassessment telemetry if present
            reassess = interv.get("metadata", {}).get("reassessment") if isinstance(interv.get("metadata"), dict) else None
            if isinstance(reassess, dict):
                if "reassessments" not in self.metadata:
                    self.metadata["reassessments"] = []
                    self.metadata["total_reassessments"] = 0
                self.metadata["reassessments"].append(reassess)
                self.metadata["total_reassessments"] += 1

            # Record structured continuous risk monitoring evaluations if present
            interv_meta = interv.get("metadata", {}) if isinstance(interv.get("metadata"), dict) else {}
            for mon_key in ["risk_monitoring_pre", "risk_monitoring_post", "risk_monitoring"]:
                mon_val = interv_meta.get(mon_key)
                if isinstance(mon_val, dict):
                    if "risk_evaluations" not in self.metadata:
                        self.metadata["risk_evaluations"] = []
                        self.metadata["total_risk_evaluations"] = 0
                    self.metadata["risk_evaluations"].append(mon_val)
                    self.metadata["total_risk_evaluations"] += 1
                elif isinstance(mon_val, list):
                    for item in mon_val:
                        if isinstance(item, dict):
                            if "risk_evaluations" not in self.metadata:
                                self.metadata["risk_evaluations"] = []
                                self.metadata["total_risk_evaluations"] = 0
                            self.metadata["risk_evaluations"].append(item)
                            self.metadata["total_risk_evaluations"] += 1

            # Record structured suppression telemetry if an intervention opportunity was blocked by constraints
            suppressed_act = interv_meta.get("suppressed_action")
            if suppressed_act:
                if "suppressed_interventions" not in self.metadata:
                    self.metadata["suppressed_interventions"] = []
                    self.metadata["total_suppressed_interventions"] = 0
                self.metadata["suppressed_interventions"].append({
                    "step": step_data.get("step_number", self.metadata["total_steps"]),
                    "action_id": suppressed_act,
                    "reason": interv_meta.get("suppression_reason"),
                    "constraint_blocked": interv_meta.get("constraint_blocked")
                })
                self.metadata["total_suppressed_interventions"] += 1

    def finish_trajectory(self, evaluator_result: Dict[str, Any], termination_reason: str, final_env_state: Any = None):
        self.metadata["evaluator_result"] = evaluator_result
        self.metadata["termination_reason"] = termination_reason
        self.metadata["success"] = evaluator_result.get("success", False)
        self.metadata["partial_completion"] = evaluator_result.get("partial_completion", False)
        self.metadata["failure_step"] = evaluator_result.get("failure_step", None)
        self.metadata["final_environment_state"] = final_env_state
        
        # Phase 7.9: Automatically evaluate and record post-intervention recovery
        try:
            from agents.recovery import evaluate_trajectory_recovery
            traj_data = {"metadata": self.metadata, "steps": self.steps}
            rec_records = evaluate_trajectory_recovery(traj_data)
            self.metadata["recovery_evaluations"] = [r.to_dict() for r in rec_records]
            self.metadata["total_recovery_evaluations"] = len(rec_records)
        except Exception as e:
            self.metadata["recovery_evaluations"] = []
            self.metadata["total_recovery_evaluations"] = 0
            self.metadata["recovery_evaluation_error"] = str(e)

    def get_filepath(self) -> Optional[str]:
        if not self.metadata.get("trajectory_id"):
            return None
        return os.path.join(self.raw_dir, f"{self.metadata['trajectory_id']}.json")

    def save(self):
        filepath = self.get_filepath()
        if not filepath:
            return
        data = {
            "metadata": self.metadata,
            "steps": self.steps
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
