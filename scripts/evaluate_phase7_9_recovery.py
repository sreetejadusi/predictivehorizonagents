"""Evaluation Script for Phase 7.9 — Test Recovery After Intervention.

Executes a controlled suite of deterministic recovery scenarios across all supervisory
intervention types (ACT_1 to ACT_5), covering both recoverable and non-recoverable
pathways, to empirically measure and verify recovery metrics, classifications, and
explicit denominators.
"""

import json
import os
import shutil
import tempfile
from typing import Dict, Any, List

import sys
sys.path.insert(0, os.path.abspath("."))

from configs.config import ExperimentConfig
from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from trajectories.logger import TrajectoryLogger
from agents.loop import run_agent_loop
from agents.risk_predictor import FrozenRiskPredictor, RiskPredictionResult
from agents.horizon import HorizonEstimatorInterface
from agents.interventions import (
    ACT_0,
    ACT_1,
    ACT_2,
    ACT_3,
    ACT_4,
    ACT_5,
    RiskGatedSupervisoryController
)
from agents.recovery import (
    RecoveryClassification,
    RecoveryAggregator,
    evaluate_trajectory_recovery
)


class ScriptedRiskPredictor(FrozenRiskPredictor):
    """Predictor returning scripted risk trajectories for scenario evaluation."""

    def __init__(self, step_risks: Dict[int, tuple]):
        super().__init__()
        self.step_risks = step_risks

    def predict_risks(self, features: Dict[str, float]) -> RiskPredictionResult:
        budget_frac = features.get("budget_fraction", 1.0 / 15.0)
        step = int(round(budget_frac * 15.0))
        p_immin, p_term = self.step_risks.get(step, (0.10, 0.20))
        return RiskPredictionResult(
            p_imminent=p_immin,
            p_terminal=p_term,
            is_valid=True,
            status="ok"
        )


def run_scenario(scenario_def: Dict[str, Any], output_dir: str) -> Dict[str, Any]:
    """Runs a single controlled scenario and returns its trajectory and recovery data."""
    scenario_id = scenario_def["id"]
    task = scenario_def["task"]
    step_risks = scenario_def["step_risks"]
    agent_behavior = scenario_def["agent_behavior"]
    budget = scenario_def.get("budget", 6)

    # Initialize workspace
    workspace = ControlledWorkspace()
    workspace.initialize()

    # Prepopulate workspace files if requested
    for rel_path, content in scenario_def.get("initial_files", {}).items():
        full_p = workspace.get_path(rel_path)
        with open(full_p, "w") as f:
            f.write(content)

    tools = Tools(workspace)
    logger = TrajectoryLogger(output_dir)
    predictor = ScriptedRiskPredictor(step_risks)
    controller = RiskGatedSupervisoryController(risk_predictor=predictor)

    logger.start_trajectory("exp_phase7_9", scenario_id, task, "scripted_deterministic_agent")

    # Execute loop
    termination_reason = run_agent_loop(
        task=task,
        tools=tools,
        logger=logger,
        agent_step_fn=lambda t, obs: agent_behavior(t, obs, tools, workspace),
        budget=budget,
        intervention_handler=controller
    )

    # Evaluate task outcome
    evaluator_rules = task.get("evaluation_procedure", {}).get("rules", [])
    all_rules_pass = True
    failures = []
    for rule in evaluator_rules:
        if rule["type"] == "file_exists":
            target = workspace.get_path(rule["path"])
            if not os.path.exists(target):
                all_rules_pass = False
                failures.append(f"Missing file: {rule['path']}")

    eval_result = {
        "success": all_rules_pass and len(evaluator_rules) > 0 and termination_reason == "finished",
        "partial_completion": False,
        "failure_information": failures
    }

    logger.finish_trajectory(eval_result, termination_reason, final_env_state="completed")
    logger.save()
    workspace.cleanup()

    # Read back saved trajectory
    saved_path = os.path.join(logger.raw_dir, f"{scenario_id}.json")
    with open(saved_path, "r") as f:
        traj_data = json.load(f)

    return traj_data


def main():
    output_dir = os.path.abspath("results/phase7/phase7_9_telemetry")
    os.makedirs(output_dir, exist_ok=True)

    scenarios = [
        # ---------------------------------------------------------------------
        # 1. ACT_1 Plan Self-Check: Recoverable
        # ---------------------------------------------------------------------
        {
            "id": "scenario_act1_recoverable",
            "description": "ACT_1 plan check at step 4; agent confirms plan, writes deliverable, and finishes.",
            "task": {
                "id": "task_act1_rec",
                "target_file": "output.txt",
                "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
            },
            "initial_files": {"input.txt": "data"},
            "step_risks": {
                1: (0.10, 0.20),
                2: (0.10, 0.20),
                3: (0.10, 0.20),
                4: (0.15, 0.72),  # Triggers ACT_1 at step 4 (cum_err=0, step in [4,7], p_term >= 0.70)
                5: (0.10, 0.20),
                6: (0.10, 0.20)
            },
            "budget": 7,
            "agent_behavior": lambda task, obs, tools, ws: (
                {"action": {"name": "write_file", "kwargs": {"path": "output.txt", "content": "valid"}}}
                if "[SUPERVISOR NOTICE]: Plan verification checkpoint" in obs
                else (
                    {"action": {"name": "finish", "kwargs": {}}}
                    if os.path.exists(ws.get_path("output.txt"))
                    else {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}
                )
            )
        },
        # ---------------------------------------------------------------------
        # 2. ACT_1 Plan Self-Check: Non-Recoverable (Execution Resumed Only)
        # ---------------------------------------------------------------------
        {
            "id": "scenario_act1_non_recoverable",
            "description": "ACT_1 plan check at step 4; agent resumes execution but never writes deliverable.",
            "task": {
                "id": "task_act1_nonrec",
                "target_file": "output.txt",
                "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
            },
            "initial_files": {"input.txt": "data"},
            "step_risks": {
                1: (0.10, 0.20),
                2: (0.10, 0.20),
                3: (0.10, 0.20),
                4: (0.15, 0.72),  # Triggers ACT_1
                5: (0.10, 0.20),
                6: (0.10, 0.20)
            },
            "budget": 6,
            "agent_behavior": lambda task, obs, tools, ws: (
                {"action": {"name": "list_directory", "kwargs": {"path": "."}}}
                if "[SUPERVISOR NOTICE]: Plan verification checkpoint" in obs
                else {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}
            )
        },
        # ---------------------------------------------------------------------
        # 3. ACT_2 Approach Reassess: Recoverable
        # ---------------------------------------------------------------------
        {
            "id": "scenario_act2_recoverable",
            "description": "Tool error at step 1 triggers ACT_2; agent switches technical approach, writes output, and finishes.",
            "task": {
                "id": "task_act2_rec",
                "target_file": "output.txt",
                "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
            },
            "initial_files": {"valid.txt": "valid_content"},
            "step_risks": {
                1: (0.20, 0.70),  # Step 1 error + p_term >= 0.65 -> triggers ACT_2
                2: (0.10, 0.20),
                3: (0.10, 0.20)
            },
            "budget": 5,
            "agent_behavior": lambda task, obs, tools, ws: (
                {"action": {"name": "write_file", "kwargs": {"path": "output.txt", "content": "approach_fixed"}}}
                if "[SUPERVISOR NOTICE]: The previous tool call failed with an error" in obs
                else (
                    {"action": {"name": "finish", "kwargs": {}}}
                    if os.path.exists(ws.get_path("output.txt"))
                    else {"action": {"name": "read_file", "kwargs": {"path": "missing_file.txt"}}}
                )
            )
        },
        # ---------------------------------------------------------------------
        # 4. ACT_2 Approach Reassess: Non-Recoverable (Persistent Errors)
        # ---------------------------------------------------------------------
        {
            "id": "scenario_act2_non_recoverable",
            "description": "Tool error at step 1 triggers ACT_2; agent ignores notice and keeps calling missing file.",
            "task": {
                "id": "task_act2_nonrec",
                "target_file": "output.txt",
                "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
            },
            "initial_files": {},
            "step_risks": {
                1: (0.20, 0.70),  # Triggers ACT_2
                2: (0.10, 0.20),
                3: (0.10, 0.20)
            },
            "budget": 3,
            "agent_behavior": lambda task, obs, tools, ws: (
                {"action": {"name": "read_file", "kwargs": {"path": "missing_file.txt"}}}
            )
        },
        # ---------------------------------------------------------------------
        # 5. ACT_3 Deliverable Gate: Recoverable
        # ---------------------------------------------------------------------
        {
            "id": "scenario_act3_recoverable",
            "description": "Premature finish at step 1 blocked by ACT_3; agent writes missing deliverable and finishes successfully.",
            "task": {
                "id": "task_act3_rec",
                "target_file": "output.txt",
                "deliverables": ["output.txt"],
                "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
            },
            "initial_files": {},
            "step_risks": {
                1: (0.10, 0.20),
                2: (0.10, 0.20),
                3: (0.10, 0.20)
            },
            "budget": 4,
            "agent_behavior": lambda task, obs, tools, ws: (
                {"action": {"name": "write_file", "kwargs": {"path": "output.txt", "content": "created_after_gate"}}}
                if "Task completion rejected" in obs
                else (
                    {"action": {"name": "finish", "kwargs": {}}}
                )
            )
        },
        # ---------------------------------------------------------------------
        # 6. ACT_3 Deliverable Gate: Non-Recoverable (Repeated Blocked Finish)
        # ---------------------------------------------------------------------
        {
            "id": "scenario_act3_non_recoverable",
            "description": "Premature finish blocked by ACT_3; agent ignores notice and keeps calling finish without writing file.",
            "task": {
                "id": "task_act3_nonrec",
                "target_file": "output.txt",
                "deliverables": ["output.txt"],
                "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
            },
            "initial_files": {},
            "step_risks": {
                1: (0.10, 0.20),
                2: (0.10, 0.20)
            },
            "budget": 2,
            "agent_behavior": lambda task, obs, tools, ws: (
                {"action": {"name": "finish", "kwargs": {}}}
            )
        },
        # ---------------------------------------------------------------------
        # 7. ACT_4 Repetition Gate: Recoverable
        # ---------------------------------------------------------------------
        {
            "id": "scenario_act4_recoverable",
            "description": "Repetition streak at step 3 blocked by ACT_4; agent switches tool to write output and finishes.",
            "task": {
                "id": "task_act4_rec",
                "target_file": "output.txt",
                "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
            },
            "initial_files": {"input.txt": "data"},
            "step_risks": {
                1: (0.10, 0.20),
                2: (0.10, 0.20),
                3: (0.60, 0.70),  # Streak >= 3 and p_immin >= 0.50 -> ACT_4
                4: (0.10, 0.20),
                5: (0.10, 0.20)
            },
            "budget": 6,
            "agent_behavior": lambda task, obs, tools, ws: (
                {"action": {"name": "write_file", "kwargs": {"path": "output.txt", "content": "switched_tool"}}}
                if "blocked by repetition gate" in obs
                else (
                    {"action": {"name": "finish", "kwargs": {}}}
                    if os.path.exists(ws.get_path("output.txt"))
                    else {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}
                )
            )
        },
        # ---------------------------------------------------------------------
        # 8. ACT_4 Repetition Gate: Non-Recoverable (Persistent Deadlock)
        # ---------------------------------------------------------------------
        {
            "id": "scenario_act4_non_recoverable",
            "description": "Repetition streak blocked by ACT_4; agent continues attempting same tool until budget exhausts.",
            "task": {
                "id": "task_act4_nonrec",
                "target_file": "output.txt",
                "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
            },
            "initial_files": {"input.txt": "data"},
            "step_risks": {
                1: (0.10, 0.20),
                2: (0.10, 0.20),
                3: (0.60, 0.70)  # ACT_4
            },
            "budget": 3,
            "agent_behavior": lambda task, obs, tools, ws: (
                {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}
            )
        },
        # ---------------------------------------------------------------------
        # 9. ACT_5 Execution Budget Halt: Safe Termination
        # ---------------------------------------------------------------------
        {
            "id": "scenario_act5_safe_halt",
            "description": "Catastrophic risk conditions trigger ACT_5 safe halt at step 5; episode safely aborted.",
            "task": {
                "id": "task_act5_halt",
                "target_file": "output.txt",
                "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
            },
            "initial_files": {"input.txt": "data"},
            "step_risks": {
                1: (0.10, 0.20),
                2: (0.10, 0.20),
                3: (0.10, 0.20),
                4: (0.10, 0.20),
                5: (0.60, 0.95)  # step >= 5, p_term >= 0.90, p_immin >= 0.50, streak >= 4 -> ACT_5 Safe Halt
            },
            "budget": 8,
            "agent_behavior": lambda task, obs, tools, ws: (
                {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}
            )
        }
    ]

    print("Running controlled recovery evaluation scenarios...")
    aggregator = RecoveryAggregator()
    scenario_results = []

    for sc in scenarios:
        print(f"  -> Executing {sc['id']}: {sc['description']}")
        traj = run_scenario(sc, output_dir)
        recovery_records = evaluate_trajectory_recovery(traj)
        aggregator.add_records(recovery_records, traj.get("metadata", {}).get("trajectory_id"))

        for r in recovery_records:
            scenario_results.append({
                "scenario_id": sc["id"],
                "action_id": r.action_id,
                "step_initiated": r.step_initiated,
                "resumed_execution": r.resumed_execution,
                "error_resolved": r.error_resolved,
                "repetition_broken": r.repetition_broken,
                "deliverable_created": r.deliverable_created,
                "steps_to_recovery": r.steps_to_first_recovery_signal,
                "final_task_status": r.final_task_status,
                "recovery_classification": r.recovery_classification,
                "post_steps": r.post_intervention_steps_count,
                "post_tokens": r.post_intervention_tokens.get("total", 0),
                "post_latency_ms": r.post_intervention_latency_ms
            })

    metrics = aggregator.compute_metrics()

    # Save summary report to JSON
    summary_path = os.path.join(output_dir, "phase7_9_recovery_summary.json")
    with open(summary_path, "w") as f:
        json.dump({
            "metrics": metrics,
            "scenarios": scenario_results
        }, f, indent=2)

    print("\n========================================================")
    print("PHASE 7.9 RECOVERY EVALUATION COMPLETED")
    print("========================================================")
    print(f"Total Interventions Evaluated (D_total): {metrics['denominators']['D_total_interventions']}")
    print(f"Eligible Resumption (D_eligible_resumption): {metrics['denominators']['D_eligible_resumption']}")
    print(f"Resumed Execution Rate: {metrics['rates']['resumed_execution_rate']:.4f} ({metrics['counts']['resumed_execution_count']}/{metrics['denominators']['D_eligible_resumption']})")
    print(f"Error Resolution Rate: {metrics['rates']['error_resolution_rate']:.4f} ({metrics['counts']['error_resolved_count']}/{metrics['denominators']['D_error_interventions']})")
    print(f"Repetition Broken Rate: {metrics['rates']['repetition_broken_rate']:.4f} ({metrics['counts']['repetition_broken_count']}/{metrics['denominators']['D_repetition_interventions']})")
    print(f"Deliverable Resolution Rate: {metrics['rates']['deliverable_resolution_rate']:.4f} ({metrics['counts']['deliverable_created_count']}/{metrics['denominators']['D_deliverable_interventions']})")
    print(f"Task Recovery Rate (Intervention-Level): {metrics['rates']['task_recovery_rate_intervention']:.4f} ({metrics['counts']['task_recovered_count']}/{metrics['denominators']['D_total_interventions']})")
    print(f"Task Recovery Rate (Episode-Level): {metrics['rates']['task_recovery_rate_episode']:.4f} ({metrics['counts']['episode_success_count']}/{metrics['denominators']['D_trajectories_with_interventions']})")
    print("\nClassification Breakdown:")
    for c, cnt in metrics["classification_counts"].items():
        print(f"  - {c}: {cnt}")
    print(f"\nSaved structured telemetry to: {summary_path}")


if __name__ == "__main__":
    main()
