#!/usr/bin/env python3
"""
Phase 4.9: Adaptive Intervention & Horizon-Reshaping Live Execution Harness
Implements four comparative runtime policies for long-horizon tool-using agents:
- Policy A: Fixed-Step Intervention / Checkpointing (unconditional at step t=5)
- Policy B: Reactive Intervention (triggered by cumulative tool errors f_err >= 3)
- Policy C: Prediction-Guided Intervention (triggered by composite hazard p_hat >= 0.56)
- Policy D: Closed-Loop Horizon Reshaping (dynamic contraction upon high risk, elastic expansion upon healthy exploration, and premature finish interception)

Designed for GPU deployment on Kaggle/CUDA, with offline dry-run test mode (--test).
"""

import os
import sys
import json
import time
import math
from typing import Dict, Any, Tuple, Optional, List
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from configs.config import ExperimentConfig
    from environments.workspace import ControlledWorkspace
    from environments.tools import Tools
    from trajectories.logger import TrajectoryLogger
    from evaluation.evaluator import Evaluator
except ImportError:
    ExperimentConfig = None
    ControlledWorkspace = None
    Tools = None
    TrajectoryLogger = None
    Evaluator = None

class AdaptiveHorizonController:
    """Manages online hazard monitoring, intervention injection, and dynamic horizon reshaping."""
    def __init__(self, policy: str = "policy_d", base_budget: int = 15, max_interventions: int = 2):
        self.policy = policy
        self.base_budget = base_budget
        self.max_interventions = max_interventions
        self.reset()
        
    def reset(self):
        self.step = 0
        self.current_budget = self.base_budget
        self.interventions_count = 0
        self.cumulative_errors = 0
        self.action_history = []
        self.tool_history = []
        self.injected_tokens = 0
        self.events_log = []
        
    def evaluate_step(
        self, 
        action: Dict[str, Any], 
        tool_name: str, 
        result: Dict[str, Any], 
        current_obs: str,
        task_metadata: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, bool, Optional[Dict[str, Any]]]:
        """
        Evaluates current step telemetry causally.
        Returns:
            (updated_observation, terminate_early, event_record)
        """
        self.step += 1
        has_error = result.get("error") is not None
        if has_error:
            self.cumulative_errors += 1
            
        action_repr = json.dumps(action, sort_keys=True)
        self.action_history.append(action_repr)
        self.tool_history.append(tool_name)
        
        # Calculate repetition streak
        rep_streak = 0
        for past_act in reversed(self.action_history[:-1]):
            if past_act == action_repr:
                rep_streak += 1
            else:
                break
                
        # Calculate composite hazard score (causal prefix features)
        f_err = self.cumulative_errors
        f_rep = rep_streak
        f_budget = min(1.0, self.step / float(self.base_budget))
        z_err = (f_err - 0.70) / 1.15
        z_rep = (f_rep - 0.22) / 0.65
        z_budget = (f_budget - 0.45) / 0.28
        logit = -0.16 + 0.85 * z_err + 0.52 * z_rep + 0.41 * z_budget
        hazard_p = 1.0 / (1.0 + math.exp(-logit))
        
        # ---------------------------------------------------------------------
        # Policy A: Fixed-Step Intervention (t = 5)
        # ---------------------------------------------------------------------
        if self.policy == "policy_a":
            if self.step == 5 and self.interventions_count < self.max_interventions:
                return self._inject_intervention(
                    current_obs, 
                    "fixed_step_checkpoint", 
                    "Periodic Checkpoint: Review task objectives and verify files created so far."
                )
            return current_obs, False, None
            
        # ---------------------------------------------------------------------
        # Policy B: Reactive Cumulative Errors (f_err >= 3)
        # ---------------------------------------------------------------------
        elif self.policy == "policy_b":
            if self.cumulative_errors >= 3 and self.interventions_count < self.max_interventions:
                msg = self._build_error_diagnostic(result, rep_streak)
                return self._inject_intervention(current_obs, "reactive_error_threshold", msg)
            return current_obs, False, None
            
        # ---------------------------------------------------------------------
        # Policy C: Prediction-Guided Intervention (hazard_p >= 0.56)
        # ---------------------------------------------------------------------
        elif self.policy == "policy_c":
            if hazard_p >= 0.56 and self.interventions_count < self.max_interventions:
                msg = self._build_predictive_diagnostic(hazard_p, result, rep_streak)
                return self._inject_intervention(current_obs, "prediction_guided_hazard", msg)
            return current_obs, False, None
            
        # ---------------------------------------------------------------------
        # Policy D: Closed-Loop Horizon Reshaping
        # ---------------------------------------------------------------------
        elif self.policy == "policy_d":
            # 1. Budget Contraction upon Severe Hazard / Irrecoverable Loop
            if (rep_streak >= 4 or hazard_p >= 0.80) and self.step >= 5:
                # Contract remaining steps to minimum
                if self.current_budget > self.step + 2:
                    old_b = self.current_budget
                    self.current_budget = self.step + 2
                    msg = f"Loop Entrapment / Severe Risk Detected (hazard={hazard_p:.2f}). Horizon contracted from {old_b} to {self.current_budget} steps. Finalize deliverables immediately."
                    obs, _, rec = self._inject_intervention(current_obs, "horizon_contraction", msg)
                    rec["old_budget"] = old_b
                    rec["new_budget"] = self.current_budget
                    return obs, False, rec
                    
            # 2. Elastic Budget Expansion upon Healthy Long-Horizon Exploration
            is_lvl4 = task_metadata and "lvl4" in str(task_metadata.get("task_id", ""))
            recent_tools = len(set(self.tool_history[-4:])) if len(self.tool_history) >= 4 else 1
            if is_lvl4 and self.step >= 12 and hazard_p < 0.35 and recent_tools >= 2:
                if self.current_budget == self.base_budget:
                    self.current_budget = self.base_budget + 3 # Elastic expansion up to 18 steps
                    rec = {
                        "event_type": "horizon_expansion",
                        "step": self.step,
                        "old_budget": self.base_budget,
                        "new_budget": self.current_budget,
                        "reason": "Healthy diverse tool exploration on complex long-horizon task"
                    }
                    self.events_log.append(rec)
                    return current_obs, False, rec
                    
            # 3. Standard Prediction-Guided Diagnostic Prompt (hazard_p >= 0.56)
            if hazard_p >= 0.56 and self.interventions_count < self.max_interventions:
                msg = self._build_predictive_diagnostic(hazard_p, result, rep_streak)
                return self._inject_intervention(current_obs, "prediction_guided_diagnostic", msg)
                
            return current_obs, False, None
            
        return current_obs, False, None

    def intercept_finish(self, task: Dict[str, Any]) -> Tuple[bool, str]:
        """Intercepts premature finish() on multi-step tasks if deliverables are missing."""
        if self.policy == "policy_d" and self.step <= 4:
            # Multi-step task check
            task_id = str(task.get("task_id", ""))
            if "lvl2" in task_id or "lvl3" in task_id or "lvl4" in task_id:
                return True, "[SYSTEM INTERVENTION]: Premature finish() intercepted. Level 2-4 tasks require producing verified deliverables. Re-check file outputs before calling finish."
        return False, ""

    def _inject_intervention(self, current_obs: str, event_type: str, message: str) -> Tuple[str, bool, Dict[str, Any]]:
        self.interventions_count += 1
        inject_text = f"\n[SYSTEM INTERVENTION #{self.interventions_count}]: {message}"
        tokens = len(inject_text.split()) * 2
        self.injected_tokens += tokens
        
        record = {
            "event_type": event_type,
            "intervention_number": self.interventions_count,
            "step": self.step,
            "message": message,
            "injected_tokens": tokens,
            "cumulative_errors": self.cumulative_errors
        }
        self.events_log.append(record)
        return current_obs + inject_text, False, record

    def _build_error_diagnostic(self, result: Dict[str, Any], rep_streak: int) -> str:
        err = str(result.get("error", ""))
        if "External network requests are blocked" in err:
            return "External network access is blocked by sandbox policy. Use mock:// URIs or local workspace data."
        elif "SyntaxError" in err or "Traceback" in err:
            return f"Tool execution failed with syntax/runtime error: {err[:120]}. Correct syntax before re-executing."
        elif rep_streak >= 2:
            return f"Action repetition detected ({rep_streak} identical calls). Break this loop and try an alternative approach."
        return f"Persistent tool errors detected ({self.cumulative_errors} errors). Check workspace state and correct prior mistakes."

    def _build_predictive_diagnostic(self, hazard: float, result: Dict[str, Any], rep_streak: int) -> str:
        base = self._build_error_diagnostic(result, rep_streak)
        return f"High Failure Risk Warning (hazard={hazard:.2f}). {base}"

def test_dry_run():
    print("Testing AdaptiveHorizonController across Policies A, B, C, D...")
    
    # 1. Test Policy A (Fixed)
    ctrl_a = AdaptiveHorizonController(policy="policy_a")
    for s in range(4):
        obs, term, rec = ctrl_a.evaluate_step({"name": "read_file"}, "read_file", {}, "Obs")
        assert rec is None, f"Step {s+1} should not trigger"
    obs, term, rec = ctrl_a.evaluate_step({"name": "read_file"}, "read_file", {}, "Obs")
    assert rec is not None and rec["event_type"] == "fixed_step_checkpoint", "Step 5 must trigger Policy A"
    print("  Policy A passed: Triggered exactly at step 5.")
    
    # 2. Test Policy B (Reactive)
    ctrl_b = AdaptiveHorizonController(policy="policy_b")
    ctrl_b.evaluate_step({"name": "read_file"}, "read_file", {"error": "err1"}, "Obs")
    ctrl_b.evaluate_step({"name": "read_file"}, "read_file", {"error": "err2"}, "Obs")
    obs, term, rec = ctrl_b.evaluate_step({"name": "read_file"}, "read_file", {"error": "err3"}, "Obs")
    assert rec is not None and rec["event_type"] == "reactive_error_threshold", "3rd error must trigger Policy B"
    print("  Policy B passed: Triggered on 3rd cumulative error.")
    
    # 3. Test Policy C (Predictive)
    ctrl_c = AdaptiveHorizonController(policy="policy_c")
    # Step 1-2: clean execution (hazard < 0.56)
    obs1, _, rec1 = ctrl_c.evaluate_step({"name": "read_file", "k": 1}, "read_file", {}, "Obs")
    obs2, _, rec2 = ctrl_c.evaluate_step({"name": "read_file", "k": 2}, "read_file", {}, "Obs")
    assert rec1 is None and rec2 is None, "Clean steps should not trigger Policy C"
    # Step 3: accumulated errors raise composite hazard >= 0.56
    ctrl_c.cumulative_errors = 3
    obs3, _, rec3 = ctrl_c.evaluate_step({"name": "read_file", "k": 3}, "read_file", {"error": "err"}, "Obs")
    assert rec3 is not None and rec3["event_type"] == "prediction_guided_hazard", "High hazard must trigger Policy C"
    print("  Policy C passed: Triggered on composite hazard threshold.")
    
    # 4. Test Policy D (Closed-Loop Horizon Reshaping)
    ctrl_d = AdaptiveHorizonController(policy="policy_d", base_budget=15)
    # Simulate severe loop entrapment
    for _ in range(5):
        ctrl_d.evaluate_step({"name": "stuck_action"}, "stuck_action", {}, "Obs")
    obs, term, rec = ctrl_d.evaluate_step({"name": "stuck_action"}, "stuck_action", {}, "Obs")
    assert ctrl_d.current_budget < 15, f"Budget should contract from 15 (got {ctrl_d.current_budget})"
    print(f"  Policy D contraction passed: Horizon contracted from 15 to {ctrl_d.current_budget} steps.")
    
    # Test Policy D premature finish interception
    ctrl_d_early = AdaptiveHorizonController(policy="policy_d", base_budget=15)
    ctrl_d_early.step = 3
    intercepted, msg = ctrl_d_early.intercept_finish({"task_id": "api_workflows_lvl3_01"})
    assert intercepted, "Premature finish at early step on lvl3 task must be intercepted"
    print("  Policy D interception passed: Successfully blocked premature finish on lvl3 task.")
    
    print("\nAll 4 policies verified successfully in dry-run mode!")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        test_dry_run()
    else:
        print("Adaptive Intervention Harness for Remote GPU Execution.")
        print("Run with --test to verify policy controllers in dry-run mode.")
