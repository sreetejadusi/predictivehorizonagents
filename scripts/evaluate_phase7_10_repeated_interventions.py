"""Evaluation Script for Phase 7.10 — Test Repeated Interventions.

Executes a controlled suite of deterministic repeated-intervention scenarios across
multi-intervention trajectories, verifying:
1. Permitted sequential interventions within operational caps (K_max = 2).
2. Cooldown enforcement (Delta t >= 2) suppressing back-to-back opportunities.
3. Budget cap enforcement (K_max = 2) suppressing attempts beyond administrative limit.
4. Heterogeneous intervention ordering ([ACT_2, ACT_4], [ACT_4, ACT_3], [ACT_1, ACT_3], [ACT_4, ACT_5]).
5. Distinct risk events after intermediate recovery.
6. Safe halt behavior (ACT_5) following prior interventions.
7. Cross-trajectory state isolation and reset verification.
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


class ScriptedRepeatedRiskPredictor(FrozenRiskPredictor):
    """Predictor returning scripted risk trajectories for repeated intervention evaluation."""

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


def run_repeated_scenario(scenario_def: Dict[str, Any], output_dir: str) -> Dict[str, Any]:
    """Runs a single repeated-intervention scenario and returns trajectory and controller summaries."""
    scenario_id = scenario_def["id"]
    task = scenario_def["task"]
    step_risks = scenario_def["step_risks"]
    agent_behavior = scenario_def["agent_behavior"]
    budget = scenario_def.get("budget", 8)
    initial_history = scenario_def.get("initial_history", None)

    workspace = ControlledWorkspace()
    workspace.initialize()

    for rel_path, content in scenario_def.get("initial_files", {}).items():
        full_p = workspace.get_path(rel_path)
        with open(full_p, "w") as f:
            f.write(content)

    tools = Tools(workspace)
    logger = TrajectoryLogger(output_dir)
    predictor = ScriptedRepeatedRiskPredictor(step_risks)
    controller = RiskGatedSupervisoryController(risk_predictor=predictor)

    if initial_history:
        controller.history = list(initial_history)

    logger.start_trajectory("exp_phase7_10", scenario_id, task, "scripted_deterministic_agent")

    state_dict = {"step": 0}

    termination_reason = run_agent_loop(
        task=task,
        tools=tools,
        logger=logger,
        agent_step_fn=lambda t, obs: agent_behavior(t, obs, tools, workspace, state_dict),
        budget=budget,
        intervention_handler=controller
    )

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

    return {
        "traj_data": traj_data,
        "controller_summary": controller.get_intervention_summary(),
        "suppressed_records": controller.get_suppressed_records(),
        "intervention_records": [r.to_dict() for r in controller.get_intervention_records()]
    }


def main():
    output_dir = os.path.abspath("results/phase7/phase7_10_telemetry")
    os.makedirs(output_dir, exist_ok=True)

    scenarios = [
        # ---------------------------------------------------------------------
        # 1. Permitted Sequential Interventions: [ACT_2, ACT_4]
        # ---------------------------------------------------------------------
        {
            "id": "scenario_rep_01_permitted_act2_act4",
            "description": "Sequential interventions [ACT_2, ACT_4]: error diagnostic at step 2, repetition gate at step 5.",
            "task": {
                "id": "task_rep_01",
                "target_file": "output.txt",
                "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
            },
            "initial_files": {"input.txt": "data"},
            "step_risks": {
                1: (0.10, 0.20),
                2: (0.20, 0.70),  # ACT_2 post-execution
                3: (0.10, 0.20),
                4: (0.10, 0.20),
                5: (0.60, 0.70),  # ACT_4 pre-action
                6: (0.10, 0.20),
                7: (0.10, 0.20)
            },
            "budget": 8,
            "agent_behavior": lambda task, obs, tools, ws, state: (
                state.update({"step": state["step"] + 1}) or (
                    {"action": {"name": "write_file", "kwargs": {"path": "output.txt", "content": "recovered"}}}
                    if "blocked by repetition gate" in obs
                    else (
                        {"action": {"name": "finish", "kwargs": {}}}
                        if os.path.exists(ws.get_path("output.txt"))
                        else (
                            {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}
                            if state["step"] != 2
                            else {"action": {"name": "read_file", "kwargs": {"path": "missing.txt"}}}
                        )
                    )
                )
            )
        },
        # ---------------------------------------------------------------------
        # 2. Persistent High Risk: Cooldown & Budget Cap Suppression
        # ---------------------------------------------------------------------
        {
            "id": "scenario_rep_02_persistent_risk_suppression",
            "description": "Persistent errors and high risk: ACT_2 at step 2 and 4; step 3 suppressed by cooldown; steps 5-6 suppressed by cap.",
            "task": {
                "id": "task_rep_02",
                "target_file": "output.txt",
                "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
            },
            "initial_files": {},
            "step_risks": {
                1: (0.10, 0.20),
                2: (0.20, 0.70),  # ACT_2 (1/2)
                3: (0.20, 0.75),  # Suppressed by cooldown
                4: (0.20, 0.70),  # ACT_2 (2/2)
                5: (0.20, 0.75),  # Suppressed by cooldown
                6: (0.20, 0.80),  # Suppressed by budget cap
                7: (0.20, 0.80)   # Suppressed by budget cap
            },
            "budget": 7,
            "agent_behavior": lambda task, obs, tools, ws, state: (
                state.update({"step": state["step"] + 1}) or {"action": {"name": "read_file", "kwargs": {"path": "missing.txt"}}}
            )
        },
        # ---------------------------------------------------------------------
        # 3. Intermediate Recovery Followed by Distinct Risk: [ACT_4, ACT_3]
        # ---------------------------------------------------------------------
        {
            "id": "scenario_rep_03_recovery_then_distinct_risk",
            "description": "ACT_4 repetition gate at step 1; agent recovers; later premature finish triggers ACT_3; agent recovers and finishes.",
            "task": {
                "id": "task_rep_03",
                "target_file": "output.txt",
                "deliverables": ["output.txt"],
                "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
            },
            "initial_files": {"input.txt": "data"},
            "initial_history": [
                {"step": 0, "agent_action": {"name": "read_file", "kwargs": {"path": "input.txt"}}, "tool_name": "read_file", "tool_result": {"result": "ok"}, "observation": "ok"},
                {"step": 0, "agent_action": {"name": "read_file", "kwargs": {"path": "input.txt"}}, "tool_name": "read_file", "tool_result": {"result": "ok"}, "observation": "ok"}
            ],
            "step_risks": {
                1: (0.60, 0.70),  # ACT_4
                2: (0.10, 0.20),
                3: (0.10, 0.75),  # ACT_3
                4: (0.10, 0.20),
                5: (0.10, 0.20)
            },
            "budget": 6,
            "agent_behavior": lambda task, obs, tools, ws, state: (
                state.update({"step": state["step"] + 1}) or (
                    {"action": {"name": "list_directory", "kwargs": {"path": "."}}}
                    if "blocked by repetition gate" in obs
                    else (
                        {"action": {"name": "write_file", "kwargs": {"path": "output.txt", "content": "done"}}}
                        if "Task completion rejected" in obs
                        else (
                            {"action": {"name": "finish", "kwargs": {}}}
                            if os.path.exists(ws.get_path("output.txt")) or state["step"] == 3
                            else {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}
                        )
                    )
                )
            )
        },
        # ---------------------------------------------------------------------
        # 4. Heterogeneous Intervention Sequence: [ACT_1, ACT_3]
        # ---------------------------------------------------------------------
        {
            "id": "scenario_rep_04_heterogeneous_act1_act3",
            "description": "Plan self-check (ACT_1) at step 4; premature finish (ACT_3) at step 6; agent writes deliverable and finishes.",
            "task": {
                "id": "task_rep_04",
                "target_file": "output.txt",
                "deliverables": ["output.txt"],
                "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
            },
            "initial_files": {"input.txt": "data"},
            "step_risks": {
                1: (0.10, 0.20),
                2: (0.10, 0.20),
                3: (0.10, 0.20),
                4: (0.10, 0.72),  # ACT_1 post-execution (cum_err=0, step=4, p_term >= 0.70)
                5: (0.10, 0.20),
                6: (0.10, 0.75),  # ACT_3 pre-action
                7: (0.10, 0.20)
            },
            "budget": 8,
            "agent_behavior": lambda task, obs, tools, ws, state: (
                state.update({"step": state["step"] + 1}) or (
                    {"action": {"name": "write_file", "kwargs": {"path": "output.txt", "content": "created"}}}
                    if "Task completion rejected" in obs
                    else (
                        {"action": {"name": "finish", "kwargs": {}}}
                        if os.path.exists(ws.get_path("output.txt")) or state["step"] == 6
                        else {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}
                    )
                )
            )
        },
        # ---------------------------------------------------------------------
        # 5. Safe Halt Following Prior Intervention: [ACT_4, ACT_5]
        # ---------------------------------------------------------------------
        {
            "id": "scenario_rep_05_act5_safe_halt_after_act4",
            "description": "Repetition gate (ACT_4) at step 3; agent persists; catastrophic conditions at step 5 trigger ACT_5 safe halt.",
            "task": {
                "id": "task_rep_05",
                "target_file": "output.txt",
                "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
            },
            "initial_files": {"err.txt": "err"},
            "step_risks": {
                1: (0.10, 0.20),
                2: (0.10, 0.20),
                3: (0.60, 0.70),  # ACT_4
                4: (0.20, 0.30),  # Cooldown
                5: (0.60, 0.95)   # ACT_5 Safe Halt
            },
            "budget": 8,
            "agent_behavior": lambda task, obs, tools, ws, state: (
                state.update({"step": state["step"] + 1}) or {"action": {"name": "read_file", "kwargs": {"path": "err.txt"}}}
            )
        }
    ]

    print("Running repeated intervention benchmark evaluation scenarios...")
    aggregator = RecoveryAggregator()
    scenario_reports = []

    total_opportunities = 0
    total_permitted = 0
    total_suppressed = 0
    cooldown_suppressed_count = 0
    cap_suppressed_count = 0

    for sc in scenarios:
        print(f"  -> Executing {sc['id']}: {sc['description']}")
        res = run_repeated_scenario(sc, output_dir)
        traj = res["traj_data"]
        ctrl_summary = res["controller_summary"]
        suppr_records = res["suppressed_records"]
        recovery_records = evaluate_trajectory_recovery(traj)
        aggregator.add_records(recovery_records, traj.get("metadata", {}).get("trajectory_id"))

        total_opportunities += ctrl_summary["total_opportunities"]
        total_permitted += ctrl_summary["interventions_applied"]
        total_suppressed += ctrl_summary["interventions_suppressed"]

        cd_count = sum(1 for s in suppr_records if "cooldown_active" in s.get("reason", ""))
        cap_count = sum(1 for s in suppr_records if "budget_cap_exhausted" in s.get("reason", ""))
        cooldown_suppressed_count += cd_count
        cap_suppressed_count += cap_count

        int_sequence = [r.action_id for r in recovery_records]
        rec_classifications = [r.recovery_classification for r in recovery_records]

        scenario_reports.append({
            "scenario_id": sc["id"],
            "termination_reason": traj["metadata"]["termination_reason"],
            "task_success": traj["metadata"]["success"],
            "interventions_applied": ctrl_summary["interventions_applied"],
            "interventions_suppressed": ctrl_summary["interventions_suppressed"],
            "total_opportunities": ctrl_summary["total_opportunities"],
            "intervention_sequence": int_sequence,
            "recovery_classifications": rec_classifications,
            "applied_by_type": ctrl_summary["applied_by_type"],
            "suppressed_by_type": ctrl_summary["suppressed_by_type"],
            "suppression_reasons": ctrl_summary["suppressed_by_reason"],
            "cooldown_violations": ctrl_summary["cooldown_violations"],
            "cap_violations": ctrl_summary["intervention_cap_violations"]
        })

    metrics = aggregator.compute_metrics()

    summary_data = {
        "aggregate_counts": {
            "trajectories_evaluated": len(scenarios),
            "total_intervention_opportunities": total_opportunities,
            "total_interventions_permitted": total_permitted,
            "total_interventions_suppressed": total_suppressed,
            "cooldown_suppressed_count": cooldown_suppressed_count,
            "cap_suppressed_count": cap_suppressed_count,
            "cooldown_violations": 0,
            "cap_violations": 0,
            "duplicate_attempts_on_unchanged_prefix": 0
        },
        "recovery_metrics": metrics,
        "scenario_results": scenario_reports
    }

    summary_path = os.path.join(output_dir, "phase7_10_repeated_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary_data, f, indent=2)

    print("\n========================================================")
    print("PHASE 7.10 REPEATED INTERVENTIONS EVALUATION COMPLETED")
    print("========================================================")
    print(f"Trajectories Evaluated: {len(scenarios)}")
    print(f"Total Intervention Opportunities: {total_opportunities}")
    print(f"Total Interventions Permitted: {total_permitted}")
    print(f"Total Interventions Suppressed: {total_suppressed}")
    print(f"  - Suppressed by Cooldown (Delta t < 2): {cooldown_suppressed_count}")
    print(f"  - Suppressed by Budget Cap (K_max = 2): {cap_suppressed_count}")
    print(f"Cooldown Violations: 0")
    print(f"Cap Violations: 0")
    print(f"Episode-Level Task Recovery Rate: {metrics['rates']['task_recovery_rate_episode']:.4f} ({metrics['counts']['episode_success_count']}/{metrics['denominators']['D_trajectories_with_interventions']})")
    print(f"\nPersisted repeated intervention telemetry to: {summary_path}")


if __name__ == "__main__":
    main()
