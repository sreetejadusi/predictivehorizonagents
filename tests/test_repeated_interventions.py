"""Integration and Unit Tests for Repeated Supervisory Interventions (Phase 7.10).

Verifies the 12 required conditions:
1. Multiple interventions permitted when all existing rules allow them.
2. Cooldown suppression (Delta t < 2).
3. Intervention-cap enforcement (K_max = 2).
4. Duplicate-intervention suppression on an unchanged prefix.
5. A new, distinct risk event after intermediate recovery.
6. Correct intervention ordering and lifecycle linkage.
7. Correct recovery-event deduplication across multi-intervention trajectories.
8. Safe halt behavior (ACT_5) occurring after an earlier intervention.
9. State reset between consecutive trajectories.
10. Invalid predictions and exceptions preserving fail-open behavior.
11. Horizon neutrality in repeated interventions.
12. Heterogeneous intervention sequences and continued passing of all prior tests.
"""

import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock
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
    RecoveryClassification,
    RecoveryAggregator,
    evaluate_trajectory_recovery
)


class MockRepeatedRiskPredictor(FrozenRiskPredictor):
    """Predictor returning step-dependent risk trajectories for repeated intervention tests."""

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


class TestRepeatedInterventions(unittest.TestCase):
    """Comprehensive test suite for Phase 7.10 Repeated Interventions."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="test_repeated_")
        self.logger = TrajectoryLogger(self.tmp_dir)
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()
        self.tools = Tools(self.workspace)

    def tearDown(self):
        self.workspace.cleanup()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_01_multiple_interventions_permitted_when_rules_allow(self):
        """Condition 1: Multiple interventions permitted when all existing rules and constraints allow them."""
        # Step 2: ACT_2 (error + p_term >= 0.65)
        # Step 5: ACT_4 (repetition streak >= 3 + p_immin >= 0.50), cooldown elapsed (5 - 2 = 3 >= 2)
        step_risks = {
            1: (0.10, 0.20),
            2: (0.20, 0.70),  # Triggers ACT_2 post-execution
            3: (0.10, 0.20),
            4: (0.10, 0.20),
            5: (0.60, 0.70),  # Triggers ACT_4 pre-action
            6: (0.10, 0.20),
            7: (0.10, 0.20)
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockRepeatedRiskPredictor(step_risks)
        )

        with open(self.workspace.get_path("input.txt"), "w") as f:
            f.write("data")

        # Step 1: read_file(input.txt)
        # Step 2: read_file(missing.txt) -> error -> triggers ACT_2
        # Step 3: read_file(input.txt) (streak 1)
        # Step 4: read_file(input.txt) (streak 2)
        # Step 5: read_file(input.txt) (streak 3) -> triggers ACT_4 repetition gate
        # Step 6: write_file(output.txt)
        # Step 7: finish()
        state = {"step": 0}

        def agent_fn(task, observation):
            state["step"] += 1
            s = state["step"]
            if "blocked by repetition gate" in observation:
                return {"action": {"name": "write_file", "kwargs": {"path": "output.txt", "content": "recovered"}}}
            if os.path.exists(self.workspace.get_path("output.txt")):
                return {"action": {"name": "finish", "kwargs": {}}}
            if s == 1:
                return {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}
            elif s == 2:
                return {"action": {"name": "read_file", "kwargs": {"path": "missing.txt"}}}
            else:
                return {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}

        task = {
            "id": "t_multi_01",
            "target_file": "output.txt",
            "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
        }
        self.logger.start_trajectory("exp_rep", "traj_rep_01", task, "model")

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

        # Verify exactly 2 interventions were permitted
        self.assertEqual(controller.interventions_applied, 2)
        int_records = controller.get_intervention_records()
        self.assertEqual(len(int_records), 2)
        self.assertEqual(int_records[0].action_id, ACT_2)
        self.assertEqual(int_records[0].step_initiated, 2)
        self.assertEqual(int_records[1].action_id, ACT_4)
        self.assertEqual(int_records[1].step_initiated, 5)

        # Verify summary
        summary = controller.get_intervention_summary()
        self.assertEqual(summary["interventions_applied"], 2)
        self.assertEqual(summary["cooldown_violations"], 0)
        self.assertEqual(summary["intervention_cap_violations"], 0)

    def test_02_cooldown_suppression(self):
        """Condition 2: Cooldown suppression (Delta t < 2 blocks immediate re-intervention)."""
        # Step 2 triggers ACT_2. Step 3 encounters another error with high risk, but Delta t = 1 < 2.
        step_risks = {
            1: (0.10, 0.20),
            2: (0.20, 0.70),  # Triggers ACT_2
            3: (0.20, 0.75),  # High risk + error, but in cooldown!
            4: (0.10, 0.20)
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockRepeatedRiskPredictor(step_risks)
        )

        # Agent persistently errors
        def agent_fn(task, observation):
            return {"action": {"name": "read_file", "kwargs": {"path": "missing_file.txt"}}}

        task = {"id": "t_cooldown_02"}
        self.logger.start_trajectory("exp_rep", "traj_rep_02", task, "model")

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=3,
            intervention_handler=controller
        )

        self.assertEqual(status, "budget_exhausted")
        self.logger.finish_trajectory({"success": False}, status, "state_fail")

        # Step 2 permitted, step 3 suppressed by cooldown
        self.assertEqual(controller.interventions_applied, 1)
        self.assertEqual(controller.last_intervention_step, 2)

        # Verify suppressed opportunities recorded
        suppressed = controller.get_suppressed_records()
        self.assertEqual(len(suppressed), 2)  # pre-action ACT_4 and post-execution ACT_2
        for s in suppressed:
            self.assertEqual(s["step"], 3)
            self.assertIn("cooldown_active", s["reason"])

    def test_03_intervention_cap_enforcement(self):
        """Condition 3: Intervention-cap enforcement (K_max = 2 strictly caps total interventions)."""
        step_risks = {
            1: (0.10, 0.20),
            2: (0.20, 0.70),  # ACT_2 (1/2)
            3: (0.10, 0.20),
            4: (0.20, 0.70),  # ACT_4 pre-action (2/2)
            5: (0.10, 0.20),
            6: (0.20, 0.75),  # High risk, but cap exhausted!
            7: (0.10, 0.20)
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockRepeatedRiskPredictor(step_risks),
            max_interventions=2
        )

        def agent_fn(task, observation):
            return {"action": {"name": "read_file", "kwargs": {"path": "missing.txt"}}}

        task = {"id": "t_cap_03"}
        self.logger.start_trajectory("exp_rep", "traj_rep_03", task, "model")

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=7,
            intervention_handler=controller
        )

        # Cap strictly enforced at 2
        self.assertEqual(controller.interventions_applied, 2)
        self.assertEqual(len(controller.get_intervention_records()), 2)

        # Suppressed records contain budget_cap_exhausted entries
        suppressed = controller.get_suppressed_records()
        cap_suppressed = [s for s in suppressed if "budget_cap_exhausted" in s.get("reason", "")]
        self.assertGreaterEqual(len(cap_suppressed), 1)
        for s in cap_suppressed:
            self.assertIn("budget_cap_exhausted", s["reason"])

    def test_04_duplicate_intervention_suppression_on_unchanged_prefix(self):
        """Condition 4: Duplicate-intervention suppression on an unchanged prefix."""
        controller = RiskGatedSupervisoryController()
        task = {"id": "t_dup"}
        action = {"name": "read_file", "kwargs": {"path": "f.txt"}}

        # Prime history with 3 repetitions
        for s in range(1, 3):
            controller.history.append({
                "step": s,
                "agent_action": action,
                "tool_name": "read_file",
                "tool_result": {"error": None, "result": "ok"},
                "observation": "Result: ok"
            })

        # Set risk predictor to trigger ACT_4
        controller.risk_predictor.predict_risks = MagicMock(return_value=RiskPredictionResult(
            p_imminent=0.60, p_terminal=0.70, is_valid=True, status="ok"
        ))

        # First evaluation generates ACT_4
        dec1 = controller.pre_action_hook(step=3, task=task, agent_action=action)
        self.assertEqual(dec1.action_id, ACT_4)
        self.assertEqual(controller.interventions_applied, 1)

        # Second evaluation on unchanged prefix suppresses duplicate
        dec2 = controller.pre_action_hook(step=3, task=task, agent_action=action)
        self.assertEqual(dec2.action_id, ACT_0)
        self.assertEqual(dec2.metadata.get("reason"), "unchanged_prefix_duplicate_suppressed")
        # Interventions applied count did not increment again
        self.assertEqual(controller.interventions_applied, 1)

    def test_05_distinct_risk_event_after_intermediate_recovery(self):
        """Condition 5: A new, distinct risk event after observable intermediate recovery."""
        # Step 1: ACT_4 repetition gate
        # Step 2: Agent recovers, switches tool (recovery signal)
        # Step 3: Premature finish triggers ACT_3 deliverable gate
        # Step 4: Agent recovers, writes deliverable
        # Step 5: Finish succeeds
        step_risks = {
            1: (0.60, 0.70),  # ACT_4
            2: (0.10, 0.20),
            3: (0.10, 0.75),  # ACT_3
            4: (0.10, 0.20),
            5: (0.10, 0.20)
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockRepeatedRiskPredictor(step_risks)
        )

        with open(self.workspace.get_path("input.txt"), "w") as f:
            f.write("content")

        # Prime history for step 1 repetition with exact kwargs
        controller.history = [
            {"step": 0, "agent_action": {"name": "read_file", "kwargs": {"path": "input.txt"}}, "tool_name": "read_file", "tool_result": {"result": "ok"}, "observation": "ok"},
            {"step": 0, "agent_action": {"name": "read_file", "kwargs": {"path": "input.txt"}}, "tool_name": "read_file", "tool_result": {"result": "ok"}, "observation": "ok"}
        ]

        state = {"step": 0}

        def agent_fn(task, observation):
            state["step"] += 1
            s = state["step"]
            if "blocked by repetition gate" in observation:
                return {"action": {"name": "list_directory", "kwargs": {"path": "."}}}
            if "Task completion rejected" in observation:
                return {"action": {"name": "write_file", "kwargs": {"path": "output.txt", "content": "done"}}}
            if os.path.exists(self.workspace.get_path("output.txt")):
                return {"action": {"name": "finish", "kwargs": {}}}
            if s == 1:
                return {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}
            elif s == 3:
                return {"action": {"name": "finish", "kwargs": {}}}
            return {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}

        task = {
            "id": "t_distinct_05",
            "target_file": "output.txt",
            "deliverables": ["output.txt"],
            "evaluation_procedure": {"rules": [{"type": "file_exists", "path": "output.txt"}]}
        }
        self.logger.start_trajectory("exp_rep", "traj_rep_05", task, "model")

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=7,
            intervention_handler=controller
        )

        self.assertEqual(status, "finished")
        evaluator_res = {"success": True, "partial_completion": False, "failure_information": []}
        self.logger.finish_trajectory(evaluator_res, status, "state_ok")

        recs = self.logger.metadata.get("recovery_evaluations", [])
        self.assertEqual(len(recs), 2)
        # First intervention: ACT_4 -> TASK_RECOVERED
        self.assertEqual(recs[0]["action_id"], ACT_4)
        self.assertTrue(recs[0]["repetition_broken"])
        self.assertEqual(recs[0]["recovery_classification"], RecoveryClassification.TASK_RECOVERED)

        # Second intervention: ACT_3 -> TASK_RECOVERED
        self.assertEqual(recs[1]["action_id"], ACT_3)
        self.assertTrue(recs[1]["deliverable_created"])
        self.assertEqual(recs[1]["recovery_classification"], RecoveryClassification.TASK_RECOVERED)

    def test_06_correct_intervention_ordering_and_lifecycle_linkage(self):
        """Condition 6: Correct intervention ordering and lifecycle linkage."""
        controller = RiskGatedSupervisoryController()
        task = {"id": "t_order_06"}

        # Simulate 2 interventions: ACT_2 at step 2, ACT_4 at step 4
        controller.history.append({"step": 1, "agent_action": {"name": "read"}, "tool_name": "read", "tool_result": {"error": "err"}, "observation": "err"})
        controller.risk_predictor.predict_risks = MagicMock(return_value=RiskPredictionResult(p_imminent=0.20, p_terminal=0.70, is_valid=True, status="ok"))
        _, dec1 = controller.post_execution_hook(2, task, {"name": "read"}, {"error": "err"}, "err")
        self.assertEqual(dec1.action_id, ACT_2)

        int_rec1 = controller.intervention_records[0]
        self.assertEqual(int_rec1.lifecycle_state, InterventionLifecycleState.INTERVENTION_APPLIED)

        # Step 3: pre-action updates lifecycle to OBSERVATION_RECEIVED
        controller.pre_action_hook(3, task, {"name": "write"})
        self.assertEqual(int_rec1.lifecycle_state, InterventionLifecycleState.OBSERVATION_RECEIVED)

        # Step 3: post-execution completes reassessment
        controller.post_execution_hook(3, task, {"name": "write"}, {"error": None, "result": "ok"}, "ok")
        self.assertEqual(int_rec1.lifecycle_state, InterventionLifecycleState.REASSESSMENT_COMPLETED)
        self.assertIsNotNone(int_rec1.reassessment)
        self.assertIsNone(controller.pending_reassessment)

        # Step 4: pre-action triggers ACT_4
        controller.history.append({"step": 3, "agent_action": {"name": "read"}, "tool_name": "read", "tool_result": {"result": "ok"}, "observation": "ok"})
        controller.history.append({"step": 3, "agent_action": {"name": "read"}, "tool_name": "read", "tool_result": {"result": "ok"}, "observation": "ok"})
        controller.risk_predictor.predict_risks = MagicMock(return_value=RiskPredictionResult(p_imminent=0.60, p_terminal=0.70, is_valid=True, status="ok"))
        dec2 = controller.pre_action_hook(4, task, {"name": "read"})
        self.assertEqual(dec2.action_id, ACT_4)

        int_rec2 = controller.intervention_records[1]
        self.assertEqual(int_rec2.lifecycle_state, InterventionLifecycleState.INTERVENTION_APPLIED)
        self.assertEqual(controller.pending_reassessment.intervention_id, int_rec2.intervention_id)

    def test_07_correct_recovery_event_deduplication(self):
        """Condition 7: Correct recovery-event deduplication across multi-intervention trajectories."""
        steps = [
            {"step_number": 1, "tool_name": "cmd", "error": None},
            {"step_number": 2, "tool_name": "cmd", "error": "err", "intervention": {"action_id": ACT_2, "metadata": {"intervention_id": "INT_2_ACT_2"}}},
            {"step_number": 3, "tool_name": "cmd", "error": None, "intervention": {"action_id": ACT_0, "metadata": {"reassessment": {"target_intervention_id": "INT_2_ACT_2", "status": "COMPLETED"}}}},
            {"step_number": 4, "tool_name": "cmd", "error": "Blocked", "intervention": {"action_id": ACT_4, "blocked": True, "metadata": {"intervention_id": "INT_4_ACT_4"}}},
            {"step_number": 5, "tool_name": "alt", "error": None, "intervention": {"action_id": ACT_0, "metadata": {"reassessment": {"target_intervention_id": "INT_4_ACT_4", "status": "COMPLETED"}}}},
            {"step_number": 6, "tool_name": "finish", "error": None}
        ]
        meta = {
            "trajectory_id": "traj_dedup_07",
            "success": True,
            "termination_reason": "finished",
            "interventions": [
                {"step": 2, "action_id": ACT_2, "metadata": {"intervention_id": "INT_2_ACT_2"}},
                {"step": 4, "action_id": ACT_4, "metadata": {"intervention_id": "INT_4_ACT_4"}}
            ]
        }

        recs = evaluate_trajectory_recovery({"metadata": meta, "steps": steps})
        # Exactly 2 records, not duplicated by the 2 reassessments
        self.assertEqual(len(recs), 2)
        agg = RecoveryAggregator()
        agg.add_records(recs, "traj_dedup_07")
        metrics = agg.compute_metrics()

        self.assertEqual(metrics["denominators"]["D_total_interventions"], 2)
        self.assertEqual(metrics["denominators"]["D_trajectories_with_interventions"], 1)
        self.assertEqual(metrics["rates"]["task_recovery_rate_intervention"], 1.0)
        self.assertEqual(metrics["rates"]["task_recovery_rate_episode"], 1.0)

    def test_08_safe_halt_occurring_after_earlier_intervention(self):
        """Condition 8: Safe halt behavior (ACT_5) occurring after an earlier intervention."""
        # Step 3: ACT_4 repetition gate (streak >= 3)
        # Step 4: in cooldown (4-3=1<2), streak=4, ACT_4 suppressed
        # Step 5: step>=5, p_term>=0.90, p_immin>=0.50, streak>=4 -> ACT_5 triggers!
        step_risks = {
            1: (0.10, 0.20),
            2: (0.10, 0.20),
            3: (0.60, 0.70),  # ACT_4
            4: (0.20, 0.30),  # In cooldown
            5: (0.60, 0.95)   # ACT_5 Safe Halt
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockRepeatedRiskPredictor(step_risks)
        )

        def agent_fn(task, observation):
            return {"action": {"name": "read_file", "kwargs": {"path": "err.txt"}}}

        task = {"id": "t_halt_08"}
        self.logger.start_trajectory("exp_rep", "traj_rep_08", task, "model")

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=8,
            intervention_handler=controller
        )

        self.assertEqual(status, "supervisor_halt")
        evaluator_res = {"success": False, "partial_completion": False, "failure_information": ["Halted by supervisor"]}
        self.logger.finish_trajectory(evaluator_res, status, "halted")

        recs = self.logger.metadata.get("recovery_evaluations", [])
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0]["action_id"], ACT_4)
        self.assertEqual(recs[0]["recovery_classification"], RecoveryClassification.UNRECOVERED)

        self.assertEqual(recs[1]["action_id"], ACT_5)
        self.assertFalse(recs[1]["resumed_execution"])
        self.assertEqual(recs[1]["recovery_classification"], RecoveryClassification.HALTED_SAFE)

    def test_09_state_reset_between_consecutive_trajectories(self):
        """Condition 9: State reset between consecutive trajectories in multi-task runner."""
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
            execution_budget=4
        )

        controller = RiskGatedSupervisoryController()

        def agent_fn(task, observation):
            tf = task.get("target_file", "out.txt")
            target_path = os.path.join(runner.workspace.workspace_dir, tf)
            if task["id"] == "task_1" and "Task completion rejected" not in observation and not os.path.exists(target_path):
                # Task 1: attempt premature finish first to trigger ACT_3
                return {"action": {"name": "finish", "kwargs": {}}}
            if not os.path.exists(target_path):
                return {"action": {"name": "write_file", "kwargs": {"path": tf, "content": "done"}}}
            return {"action": {"name": "finish", "kwargs": {}}}

        runner = ExperimentRunner(config=cfg, agent_fn=agent_fn, intervention_handler=controller)
        runner.run()

        # Task 1 experienced 1 intervention (ACT_3); Task 2 experienced 0 interventions
        raw_dir = os.path.join(self.tmp_dir, "raw")
        log_files = sorted([f for f in os.listdir(raw_dir) if f.endswith(".json")])
        self.assertEqual(len(log_files), 2)

        traj_interventions = {}
        for lf in log_files:
            with open(os.path.join(raw_dir, lf), "r") as f:
                d = json.load(f)
            traj_interventions[d["metadata"]["task"]["id"]] = d["metadata"]["total_interventions"]

        self.assertEqual(traj_interventions["task_1"], 1)
        self.assertEqual(traj_interventions["task_2"], 0)
        self.assertEqual(controller.interventions_applied, 0)
        self.assertEqual(len(controller.suppressed_records), 0)

    def test_10_invalid_predictions_and_exceptions_preserve_fail_open(self):
        """Condition 10: Invalid predictions and exceptions preserving fail-open behavior."""
        controller = RiskGatedSupervisoryController()
        task = {"id": "t_failopen_10"}
        action = {"name": "cmd", "kwargs": {}}

        # Force predictor exception
        controller.risk_predictor.predict_risks = MagicMock(side_effect=RuntimeError("Predictor broken"))

        # Pre-action hook should fail open to ACT_0 without crashing
        dec_pre = controller.pre_action_hook(1, task, action)
        self.assertEqual(dec_pre.action_id, ACT_0)
        self.assertIn("controller_exception", dec_pre.metadata)

        # Post-execution hook should fail open to ACT_0 without crashing
        obs, dec_post = controller.post_execution_hook(1, task, action, {"result": "ok"}, "ok")
        self.assertEqual(dec_post.action_id, ACT_0)
        self.assertEqual(obs, "ok")
        self.assertIn("controller_exception", dec_post.metadata)

    def test_11_horizon_neutrality_in_repeated_interventions(self):
        """Condition 11: Horizon neutrality in repeated interventions (H* = 0 invariant)."""
        controller = RiskGatedSupervisoryController()
        controller.horizon_estimator.evaluate_remaining_horizon = MagicMock(return_value=HorizonEstimationResult(
            h_star_population=0,
            remaining_horizon_estimate=5.0,
            status="MOCK_TEST",
            qualification_policy="Policy 2",
            active_for_decision=False,
            is_valid=True
        ))

        task = {"id": "t_horizon_11"}
        action = {"name": "cmd"}
        controller.risk_predictor.predict_risks = MagicMock(return_value=RiskPredictionResult(p_imminent=0.10, p_terminal=0.20, is_valid=True, status="ok"))

        # Decision is unaffected by horizon estimate
        dec = controller.pre_action_hook(1, task, action)
        self.assertEqual(dec.action_id, ACT_0)
        self.assertFalse(dec.metadata["horizon_telemetry"]["active_for_decision"])
        self.assertEqual(dec.metadata["horizon_telemetry"]["h_star_population"], 0)

    def test_12_heterogeneous_intervention_sequences(self):
        """Condition 12: Verify heterogeneous intervention sequences [ACT_1, ACT_3]."""
        controller = RiskGatedSupervisoryController()
        task = {"id": "t_seq", "target_file": "out.txt", "deliverables": ["out.txt"]}

        # Step 4: ACT_1 (plan check)
        controller.history = []
        controller.risk_predictor.predict_risks = MagicMock(return_value=RiskPredictionResult(p_imminent=0.10, p_terminal=0.72, is_valid=True, status="ok"))
        _, dec1 = controller.post_execution_hook(4, task, {"name": "read"}, {"result": "ok"}, "ok")
        self.assertEqual(dec1.action_id, ACT_1)
        self.assertEqual(controller.interventions_applied, 1)

        # Step 6: ACT_3 (premature finish blocked, passing workspace context)
        dec2 = controller.pre_action_hook(6, task, {"name": "finish"}, context={"workspace": self.workspace})
        self.assertEqual(dec2.action_id, ACT_3)
        self.assertEqual(controller.interventions_applied, 2)

        summary = controller.get_intervention_summary()
        self.assertEqual(summary["applied_by_type"], {"ACT_1": 1, "ACT_3": 1})
        self.assertEqual(summary["interventions_applied"], 2)


if __name__ == "__main__":
    unittest.main()
