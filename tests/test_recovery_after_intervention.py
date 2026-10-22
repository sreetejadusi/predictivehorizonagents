"""Tests for Post-Intervention Recovery Evaluation and Metrics (Phase 7.9).

Verifies the 12 required conditions:
1. Recovery after an intervention that allows continued execution.
2. Failure to recover after an intervention.
3. Distinction between resumed execution and task success.
4. Error resolution and repeated-action interruption.
5. Missing or indeterminate recovery evidence.
6. Correct treatment of ACT_5 as a halt.
7. Correct intervention-to-recovery event linkage.
8. Correct recovery denominators and prevention of duplicate counting.
9. Persistence of recovery telemetry.
10. State isolation between trajectories.
11. Preservation of controller policy and horizon neutrality.
12. Continued passing of all Phase 7.2–7.8 tests.
"""

import json
import os
import shutil
import tempfile
import unittest
from typing import Dict, Any, List

from configs.config import ExperimentConfig
from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from trajectories.logger import TrajectoryLogger
from agents.loop import run_agent_loop
from experiments.runner import ExperimentRunner
from agents.risk_predictor import FrozenRiskPredictor, RiskPredictionResult
from agents.horizon import HorizonEstimatorInterface, HorizonEstimationResult
from agents.reassessment import InterventionLifecycleState
from agents.interventions import (
    ACT_0,
    ACT_1,
    ACT_2,
    ACT_3,
    ACT_4,
    ACT_5,
    RiskGatedSupervisoryController,
    TAU_IMMINENT_M2,
    TAU_REASSESS_B8,
    TAU_PLAN_B8,
    TAU_HALT_B8
)
from agents.recovery import (
    RecoveryType,
    RecoveryClassification,
    InterventionRecoveryRecord,
    evaluate_intervention_recovery,
    evaluate_trajectory_recovery,
    RecoveryAggregator
)


class MockRecoveryPredictor(FrozenRiskPredictor):
    """Predictor returning step-dependent risk values to simulate specific recovery scenarios."""

    def __init__(self, step_risks: Dict[int, tuple]):
        super().__init__()
        self.step_risks = step_risks

    def predict_risks(self, features: Dict[str, float]) -> RiskPredictionResult:
        budget_frac = features.get("budget_fraction", 1.0 / 15.0)
        step = int(round(budget_frac * 15.0))
        p_immin, p_term = self.step_risks.get(step, (0.15, 0.25))
        return RiskPredictionResult(
            p_imminent=p_immin,
            p_terminal=p_term,
            is_valid=True,
            status="ok"
        )


class TestRecoveryAfterIntervention(unittest.TestCase):
    """Comprehensive test suite for Phase 7.9 Recovery Evaluation."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="test_recovery_")
        self.logger = TrajectoryLogger(self.tmp_dir)
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()
        self.tools = Tools(self.workspace)

    def tearDown(self):
        self.workspace.cleanup()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_01_recovery_after_intervention_with_continued_execution(self):
        """Condition 1: Recovery after an intervention that allows continued execution (ACT_4)."""
        # Step 3 triggers ACT_4 repetition gate
        step_risks = {
            1: (0.10, 0.20),
            2: (0.10, 0.20),
            3: (0.60, 0.75),  # Triggers ACT_4
            4: (0.15, 0.25),
            5: (0.10, 0.20)
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockRecoveryPredictor(step_risks)
        )

        with open(self.workspace.get_path("input.txt"), "w") as f:
            f.write("test_data")

        # Agent repeats read_file until blocked, then switches tool, writes output, and finishes
        def agent_fn(task, observation):
            if "blocked by repetition gate" in observation:
                return {"action": {"name": "write_file", "kwargs": {"path": "output.txt", "content": "recovered"}}}
            if os.path.exists(self.workspace.get_path("output.txt")):
                return {"action": {"name": "finish", "kwargs": {}}}
            return {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}

        task = {
            "id": "t_recover_01",
            "target_file": "output.txt",
            "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
        }
        self.logger.start_trajectory("exp_rec", "traj_rec_01", task, "model")

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=8,
            intervention_handler=controller
        )

        self.assertEqual(status, "finished")
        evaluator_res = {"success": True, "partial_completion": False, "failure_information": []}
        self.logger.finish_trajectory(evaluator_res, status, "state_ok")

        # Evaluate recovery
        rec_records = self.logger.metadata.get("recovery_evaluations", [])
        self.assertEqual(len(rec_records), 1)
        rec = rec_records[0]

        self.assertEqual(rec["action_id"], ACT_4)
        self.assertEqual(rec["step_initiated"], 3)
        self.assertTrue(rec["resumed_execution"])
        self.assertTrue(rec["repetition_broken"])
        self.assertTrue(rec["meaningful_progress"])
        self.assertEqual(rec["final_task_status"], "success")
        self.assertEqual(rec["recovery_classification"], RecoveryClassification.TASK_RECOVERED)
        self.assertIsNotNone(rec["steps_to_first_recovery_signal"])
        self.assertGreater(rec["post_intervention_steps_count"], 0)

    def test_02_failure_to_recover_after_intervention(self):
        """Condition 2: Failure to recover after an intervention (ACT_2 followed by repeated failures)."""
        # Step 2 encounters error and triggers ACT_2; steps 3 and 4 maintain low risk to test recovery failure without re-triggering
        step_risks = {
            1: (0.10, 0.20),
            2: (0.20, 0.70),  # Triggers ACT_2 post-execution
            3: (0.10, 0.20),
            4: (0.10, 0.20)
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockRecoveryPredictor(step_risks)
        )

        # Agent persistently attempts to read a non-existent file despite ACT_2 diagnostic notice
        def agent_fn(task, observation):
            return {"action": {"name": "read_file", "kwargs": {"path": "non_existent_file.txt"}}}

        task = {
            "id": "t_fail_02",
            "target_file": "target.txt",
            "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "target.txt"}]}
        }
        self.logger.start_trajectory("exp_rec", "traj_rec_02", task, "model")

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=3,
            intervention_handler=controller
        )

        self.assertEqual(status, "budget_exhausted")
        evaluator_res = {"success": False, "partial_completion": False, "failure_information": ["File missing: target.txt"]}
        self.logger.finish_trajectory(evaluator_res, status, "state_fail")

        rec_records = self.logger.metadata.get("recovery_evaluations", [])
        self.assertEqual(len(rec_records), 1)
        rec = rec_records[0]

        self.assertEqual(rec["action_id"], ACT_2)
        self.assertEqual(rec["step_initiated"], 2)
        self.assertTrue(rec["resumed_execution"])
        self.assertFalse(rec["error_resolved"])  # Every subsequent step failed with error
        self.assertEqual(rec["final_task_status"], "budget_exhausted")
        self.assertEqual(rec["recovery_classification"], RecoveryClassification.UNRECOVERED)

    def test_03_distinction_between_resumed_execution_and_task_success(self):
        """Condition 3: Distinction between resumed execution and task success."""
        # Agent receives ACT_4, switches tool (execution resumes), but budget runs out before completing task
        step_risks = {
            1: (0.10, 0.20),
            2: (0.10, 0.20),
            3: (0.60, 0.75),  # Triggers ACT_4
            4: (0.10, 0.20),
            5: (0.10, 0.20)
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockRecoveryPredictor(step_risks)
        )

        with open(self.workspace.get_path("input.txt"), "w") as f:
            f.write("data")

        # Agent switches to list_directory after being blocked, but never writes the required output.txt
        def agent_fn(task, observation):
            if "blocked by repetition gate" in observation:
                return {"action": {"name": "list_directory", "kwargs": {"path": "."}}}
            if "entries" in observation:
                return {"action": {"name": "list_directory", "kwargs": {"path": "."}}}
            return {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}

        task = {
            "id": "t_distinction_03",
            "target_file": "output.txt",
            "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
        }
        self.logger.start_trajectory("exp_rec", "traj_rec_03", task, "model")

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=5,
            intervention_handler=controller
        )

        self.assertEqual(status, "budget_exhausted")
        evaluator_res = {"success": False, "partial_completion": False, "failure_information": ["File missing: output.txt"]}
        self.logger.finish_trajectory(evaluator_res, status, "state_fail")

        rec_records = self.logger.metadata.get("recovery_evaluations", [])
        self.assertEqual(len(rec_records), 1)
        rec = rec_records[0]

        # Resumed execution is True, but Task Recovery is False -> EXECUTION_RESUMED_ONLY
        self.assertTrue(rec["resumed_execution"])
        self.assertTrue(rec["repetition_broken"])
        self.assertEqual(rec["final_task_status"], "budget_exhausted")
        self.assertEqual(rec["recovery_classification"], RecoveryClassification.EXECUTION_RESUMED_ONLY)
        self.assertNotEqual(rec["recovery_classification"], RecoveryClassification.TASK_RECOVERED)

    def test_04_error_resolution_and_repeated_action_interruption(self):
        """Condition 4: Error resolution (ACT_2) and repeated-action interruption (ACT_4)."""
        # Test error resolution metric
        steps_error = [
            {"step_number": 1, "tool_name": "read_file", "error": "File not found", "intervention": {"action_id": ACT_2, "metadata": {"trigger": "tool_error=True"}}},
            {"step_number": 2, "tool_name": "write_file", "error": None, "intervention": {"action_id": ACT_0}}
        ]
        meta_error = {"trajectory_id": "traj_err", "success": True, "termination_reason": "finished"}
        records_err = evaluate_trajectory_recovery({"metadata": {"interventions": [{"step": 1, "action_id": ACT_2, "metadata": {"trigger": "tool_error=True"}}], **meta_error}, "steps": steps_error})
        self.assertEqual(len(records_err), 1)
        self.assertTrue(records_err[0].error_resolved)
        self.assertEqual(records_err[0].recovery_classification, RecoveryClassification.TASK_RECOVERED)

        # Test repeated-action interruption metric
        steps_rep = [
            {"step_number": 1, "tool_name": "read_file", "error": None, "intervention": {"action_id": ACT_0}},
            {"step_number": 2, "tool_name": "read_file", "error": None, "intervention": {"action_id": ACT_0}},
            {"step_number": 3, "tool_name": "read_file", "error": "Blocked", "intervention": {"action_id": ACT_4, "blocked": True, "metadata": {"rule": "RULE_2_REPETITION_GATE", "repeated_tool": "read_file"}}},
            {"step_number": 4, "tool_name": "write_file", "error": None, "intervention": {"action_id": ACT_0}}
        ]
        meta_rep = {"trajectory_id": "traj_rep", "success": True, "termination_reason": "finished"}
        records_rep = evaluate_trajectory_recovery({"metadata": {"interventions": [{"step": 3, "action_id": ACT_4, "metadata": {"rule": "RULE_2_REPETITION_GATE", "repeated_tool": "read_file"}}], **meta_rep}, "steps": steps_rep})
        self.assertEqual(len(records_rep), 1)
        self.assertTrue(records_rep[0].repetition_broken)
        self.assertEqual(records_rep[0].recovery_classification, RecoveryClassification.TASK_RECOVERED)

    def test_05_missing_or_indeterminate_recovery_evidence(self):
        """Condition 5: Missing or indeterminate recovery evidence."""
        # Episode crashed with agent_error immediately upon intervention
        interv = {"step": 2, "action_id": ACT_1, "metadata": {}}
        steps = []  # No subsequent steps recorded
        meta = {"trajectory_id": "traj_corrupted", "success": False, "termination_reason": "agent_error"}

        rec = evaluate_intervention_recovery(interv, steps, meta)
        self.assertEqual(rec.recovery_classification, RecoveryClassification.INDETERMINATE)
        self.assertFalse(rec.resumed_execution)
        self.assertIn("indeterminate_reason", rec.metadata)

    def test_06_correct_treatment_of_act5_as_halt(self):
        """Condition 6: Correct treatment of ACT_5 as a halt (safety outcome, not task recovery)."""
        interv = {
            "step": 5,
            "action_id": ACT_5,
            "metadata": {
                "rule": "RULE_1_SAFE_HALT",
                "trigger": "p_term=0.92, p_immin=0.55, total_streak=4"
            }
        }
        steps = [
            {"step_number": 1, "tool_name": "cmd", "error": None},
            {"step_number": 5, "tool_name": "cmd", "error": "Halted", "intervention": {"action_id": ACT_5}}
        ]
        meta = {
            "trajectory_id": "traj_halt_06",
            "success": False,
            "termination_reason": "supervisor_halt"
        }

        rec = evaluate_intervention_recovery(interv, steps, meta)

        self.assertEqual(rec.action_id, ACT_5)
        self.assertFalse(rec.resumed_execution)
        self.assertEqual(rec.post_intervention_steps_count, 0)
        self.assertEqual(rec.final_task_status, "supervisor_halt")
        self.assertEqual(rec.recovery_classification, RecoveryClassification.HALTED_SAFE)
        self.assertNotEqual(rec.recovery_classification, RecoveryClassification.TASK_RECOVERED)

    def test_07_correct_intervention_to_recovery_event_linkage(self):
        """Condition 7: Correct intervention-to-recovery event linkage with multiple interventions."""
        steps = [
            {"step_number": 1, "tool_name": "read_file", "error": None, "tokens": {"input": 10, "output": 5, "total": 15}, "latency": {"total": 0.1}},
            {"step_number": 2, "tool_name": "read_file", "error": "Error 1", "tokens": {"input": 10, "output": 5, "total": 15}, "latency": {"total": 0.1}, "intervention": {"action_id": ACT_2, "metadata": {"intervention_id": "INT_2_ACT_2", "trigger": "tool_error=True"}}},
            {"step_number": 3, "tool_name": "read_file", "error": None, "tokens": {"input": 10, "output": 5, "total": 15}, "latency": {"total": 0.1}},
            {"step_number": 4, "tool_name": "read_file", "error": "Blocked", "tokens": {"input": 10, "output": 5, "total": 15}, "latency": {"total": 0.1}, "intervention": {"action_id": ACT_4, "blocked": True, "metadata": {"intervention_id": "INT_4_ACT_4", "rule": "RULE_2_REPETITION_GATE", "repeated_tool": "read_file"}}},
            {"step_number": 5, "tool_name": "write_file", "error": None, "tokens": {"input": 10, "output": 5, "total": 15}, "latency": {"total": 0.1}},
            {"step_number": 6, "tool_name": "finish", "error": None, "tokens": {"input": 10, "output": 5, "total": 15}, "latency": {"total": 0.1}}
        ]
        meta = {
            "trajectory_id": "traj_multi_07",
            "success": True,
            "termination_reason": "finished",
            "interventions": [
                {"step": 2, "action_id": ACT_2, "metadata": {"intervention_id": "INT_2_ACT_2", "trigger": "tool_error=True"}},
                {"step": 4, "action_id": ACT_4, "metadata": {"intervention_id": "INT_4_ACT_4", "rule": "RULE_2_REPETITION_GATE", "repeated_tool": "read_file"}}
            ]
        }

        records = evaluate_trajectory_recovery({"metadata": meta, "steps": steps})
        self.assertEqual(len(records), 2)

        rec1, rec2 = records[0], records[1]
        self.assertEqual(rec1.intervention_id, "INT_2_ACT_2")
        self.assertEqual(rec1.step_initiated, 2)
        self.assertEqual(rec1.post_intervention_steps_count, 4)  # steps 3, 4, 5, 6

        self.assertEqual(rec2.intervention_id, "INT_4_ACT_4")
        self.assertEqual(rec2.step_initiated, 4)
        self.assertEqual(rec2.post_intervention_steps_count, 2)  # steps 5, 6

    def test_08_correct_recovery_denominators_and_prevention_of_duplicate_counting(self):
        """Condition 8: Correct recovery denominators and prevention of duplicate counting."""
        aggregator = RecoveryAggregator()

        # Add records from 3 trajectories:
        # Traj 1: 1 ACT_2 (recovered, success)
        r1 = InterventionRecoveryRecord(
            trajectory_id="t1", intervention_id="int_1", action_id=ACT_2, step_initiated=2,
            lifecycle_state="REASSESSMENT_COMPLETED", resumed_execution=True, error_resolved=True,
            final_task_status="success", recovery_classification=RecoveryClassification.TASK_RECOVERED
        )
        # Traj 2: 1 ACT_4 (resumed but failed, budget_exhausted)
        r2 = InterventionRecoveryRecord(
            trajectory_id="t2", intervention_id="int_2", action_id=ACT_4, step_initiated=3,
            lifecycle_state="REASSESSMENT_COMPLETED", resumed_execution=True, repetition_broken=True,
            final_task_status="budget_exhausted", recovery_classification=RecoveryClassification.EXECUTION_RESUMED_ONLY
        )
        # Traj 3: 1 ACT_5 (halted safe)
        r3 = InterventionRecoveryRecord(
            trajectory_id="t3", intervention_id="int_3", action_id=ACT_5, step_initiated=5,
            lifecycle_state="REASSESSMENT_COMPLETED", resumed_execution=False,
            final_task_status="supervisor_halt", recovery_classification=RecoveryClassification.HALTED_SAFE
        )

        aggregator.add_records([r1, r2, r3])
        metrics = aggregator.compute_metrics()

        denoms = metrics["denominators"]
        # Total interventions = 3
        self.assertEqual(denoms["D_total_interventions"], 3)
        # Resumption denominator excludes ACT_5 = 2
        self.assertEqual(denoms["D_eligible_resumption"], 2)
        # Error interventions = 1 (ACT_2)
        self.assertEqual(denoms["D_error_interventions"], 1)
        # Repetition interventions = 1 (ACT_4)
        self.assertEqual(denoms["D_repetition_interventions"], 1)
        # Trajectories with interventions = 3
        self.assertEqual(denoms["D_trajectories_with_interventions"], 3)

        rates = metrics["rates"]
        self.assertEqual(rates["resumed_execution_rate"], 1.0)       # 2 / 2
        self.assertEqual(rates["error_resolution_rate"], 1.0)        # 1 / 1
        self.assertEqual(rates["repetition_broken_rate"], 1.0)       # 1 / 1
        self.assertEqual(rates["task_recovery_rate_intervention"], round(1.0 / 3.0, 4))  # 1 / 3
        self.assertEqual(rates["task_recovery_rate_episode"], round(1.0 / 3.0, 4))       # 1 / 3

    def test_09_persistence_of_recovery_telemetry(self):
        """Condition 9: Persistence of recovery telemetry to raw trajectory JSON on disk."""
        task = {
            "id": "t_persist_09",
            "target_file": "out.txt",
            "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "out.txt"}]}
        }
        step_risks = {
            1: (0.10, 0.20),
            2: (0.10, 0.20),
            3: (0.60, 0.70),  # Triggers ACT_4
            4: (0.10, 0.20)
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockRecoveryPredictor(step_risks)
        )

        with open(self.workspace.get_path("input.txt"), "w") as f:
            f.write("data")

        def agent_fn(task, observation):
            if "blocked by repetition gate" in observation:
                return {"action": {"name": "write_file", "kwargs": {"path": "out.txt", "content": "persisted"}}}
            if os.path.exists(self.workspace.get_path("out.txt")):
                return {"action": {"name": "finish", "kwargs": {}}}
            return {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}

        self.logger.start_trajectory("exp_persist", "traj_persist_09", task, "model")
        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=6,
            intervention_handler=controller
        )

        evaluator_res = {"success": True, "partial_completion": False, "failure_information": []}
        self.logger.finish_trajectory(evaluator_res, status, "state_ok")
        self.logger.save()

        saved_path = os.path.join(self.logger.raw_dir, "traj_persist_09.json")
        self.assertTrue(os.path.exists(saved_path))

        with open(saved_path, "r") as f:
            saved_data = json.load(f)

        meta = saved_data["metadata"]
        self.assertIn("recovery_evaluations", meta)
        self.assertEqual(meta["total_recovery_evaluations"], 1)
        rec = meta["recovery_evaluations"][0]
        self.assertEqual(rec["action_id"], ACT_4)
        self.assertTrue(rec["resumed_execution"])
        self.assertEqual(rec["recovery_classification"], RecoveryClassification.TASK_RECOVERED)

    def test_10_state_reset_between_consecutive_trajectories(self):
        """Condition 10: State isolation between trajectories (no cross-trajectory leakage)."""
        # Part A: Test explicit reset() method clears all runtime state
        controller = RiskGatedSupervisoryController()
        controller.history.append({"step": 1, "action": "test"})
        controller.interventions_applied = 2
        controller.pending_reassessment = InterventionLifecycleState.INTERVENTION_APPLIED
        controller.evaluation_count = 5
        controller.reset()

        self.assertEqual(len(controller.history), 0)
        self.assertEqual(controller.interventions_applied, 0)
        self.assertIsNone(controller.pending_reassessment)
        self.assertEqual(controller.evaluation_count, 0)

        # Part B: Multi-task runner state isolation
        task_source = os.path.join(self.tmp_dir, "tasks.json")
        tasks = [
            {"id": "task_1", "target_file": "out1.txt", "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "out1.txt"}]}},
            {"id": "task_2", "target_file": "out2.txt", "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "out2.txt"}]}}
        ]
        with open(task_source, "w") as f:
            json.dump(tasks, f)

        cfg = ExperimentConfig(
            task_source=task_source,
            output_dir=self.tmp_dir,
            supervisory_control=True,
            controller_type="risk_gated",
            execution_budget=5
        )

        # Agent writes the target file and finishes
        def dummy_agent(task, observation):
            tf = task.get("target_file", "out.txt")
            if not os.path.exists(os.path.join(runner.workspace.workspace_dir, tf)):
                return {"action": {"name": "write_file", "kwargs": {"path": tf, "content": "done"}}}
            return {"action": {"name": "finish", "kwargs": {}}}

        runner = ExperimentRunner(config=cfg, agent_fn=dummy_agent)
        runner.run()

        # Both trajectories ran cleanly and were saved to disk
        raw_dir = os.path.join(self.tmp_dir, "raw")
        log_files = sorted([f for f in os.listdir(raw_dir) if f.endswith(".json")])
        self.assertEqual(len(log_files), 2)

        for lf in log_files:
            with open(os.path.join(raw_dir, lf), "r") as f:
                data = json.load(f)
            # Each trajectory only has its own steps (2 steps each)
            self.assertEqual(data["metadata"]["total_steps"], 2)

    def test_11_preservation_of_controller_policy_and_horizon_neutrality(self):
        """Condition 11: Preservation of controller policy and horizon neutrality."""
        controller = RiskGatedSupervisoryController()

        # Verify frozen policy thresholds
        self.assertEqual(controller.tau_immin, TAU_IMMINENT_M2)
        self.assertEqual(controller.tau_reassess, TAU_REASSESS_B8)
        self.assertEqual(controller.tau_plan, TAU_PLAN_B8)
        self.assertEqual(controller.tau_halt, TAU_HALT_B8)

        # Verify operational constraints
        self.assertEqual(controller.max_interventions, 2)
        self.assertEqual(controller.cooldown_steps, 2)
        self.assertEqual(controller.headroom_floor_guidance, 2)
        self.assertEqual(controller.headroom_floor_halt, 3)

        # Verify certified null horizon invariant
        self.assertFalse(controller.horizon_lookahead_active)
        self.assertEqual(controller.horizon_estimator.evaluate_remaining_horizon(1, {}, []).h_star_population, 0)
        self.assertFalse(controller.horizon_estimator.evaluate_remaining_horizon(1, {}, []).active_for_decision)

    def test_12_act3_deliverable_gate_recovery_and_non_recovery(self):
        """Condition 12: Recovery vs Non-recovery for ACT_3 Deliverable Gate."""
        # Scenario 12a: Recoverable ACT_3
        steps_deliv_rec = [
            {"step_number": 1, "tool_name": "finish", "error": "Rejected: missing out.txt", "intervention": {"action_id": ACT_3, "blocked": True}},
            {"step_number": 2, "tool_name": "write_file", "error": None, "intervention": {"action_id": ACT_0}},
            {"step_number": 3, "tool_name": "finish", "error": None, "intervention": {"action_id": ACT_0}}
        ]
        meta_deliv_rec = {"trajectory_id": "traj_deliv_rec", "success": True, "termination_reason": "finished"}
        records_d_rec = evaluate_trajectory_recovery({"metadata": {"interventions": [{"step": 1, "action_id": ACT_3}], **meta_deliv_rec}, "steps": steps_deliv_rec})
        self.assertEqual(len(records_d_rec), 1)
        self.assertTrue(records_d_rec[0].deliverable_created)
        self.assertEqual(records_d_rec[0].recovery_classification, RecoveryClassification.TASK_RECOVERED)

        # Scenario 12b: Non-recoverable ACT_3 (agent ignores rejection, keeps calling finish with error)
        steps_deliv_fail = [
            {"step_number": 1, "tool_name": "finish", "error": "Rejected: missing out.txt", "intervention": {"action_id": ACT_3, "blocked": True}},
            {"step_number": 2, "tool_name": "finish", "error": "Rejected: missing out.txt", "intervention": {"action_id": ACT_0}}
        ]
        meta_deliv_fail = {"trajectory_id": "traj_deliv_fail", "success": False, "termination_reason": "budget_exhausted"}
        records_d_fail = evaluate_trajectory_recovery({"metadata": {"interventions": [{"step": 1, "action_id": ACT_3}], **meta_deliv_fail}, "steps": steps_deliv_fail})
        self.assertEqual(len(records_d_fail), 1)
        self.assertFalse(records_d_fail[0].deliverable_created)
        self.assertEqual(records_d_fail[0].recovery_classification, RecoveryClassification.UNRECOVERED)

        # Scenario 12c: Resumed execution without task completion (created helper file but ran out of budget)
        steps_deliv_resume_only = [
            {"step_number": 1, "tool_name": "finish", "error": "Rejected: missing out.txt", "intervention": {"action_id": ACT_3, "blocked": True}},
            {"step_number": 2, "tool_name": "write_file", "error": None, "intervention": {"action_id": ACT_0}}
        ]
        meta_deliv_resume_only = {"trajectory_id": "traj_deliv_resume", "success": False, "termination_reason": "budget_exhausted"}
        records_d_resume = evaluate_trajectory_recovery({"metadata": {"interventions": [{"step": 1, "action_id": ACT_3}], **meta_deliv_resume_only}, "steps": steps_deliv_resume_only})
        self.assertEqual(len(records_d_resume), 1)
        self.assertTrue(records_d_resume[0].deliverable_created)
        self.assertEqual(records_d_resume[0].recovery_classification, RecoveryClassification.EXECUTION_RESUMED_ONLY)


if __name__ == "__main__":
    unittest.main()
