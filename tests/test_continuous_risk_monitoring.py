"""Tests for Continuous Risk Monitoring (Phase 7.7).

Verifies:
1. Monitoring runs at intended execution points (routine pre-action and post-execution).
2. New observations trigger appropriate risk updates.
3. Unchanged prefixes do not cause redundant evaluations or duplicate interventions.
4. Only prefix-available information enters predictors.
5. M2/B8 outputs match the frozen predictor implementation.
6. Monitoring does not alter thresholds or intervention policy.
7. Horizon estimates cannot independently trigger actions.
8. Invalid inputs and monitoring exceptions fail open safely.
9. Post-intervention reassessment remains correctly distinguished from routine monitoring.
10. Monitoring telemetry is persisted correctly.
11. Controller state resets between trajectories.
12. All Phase 7.2–7.6 tests continue to pass.
"""

import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch, MagicMock
from typing import Dict, Any, List

from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from trajectories.logger import TrajectoryLogger
from agents.loop import run_agent_loop
from agents.risk_predictor import (
    FrozenRiskPredictor,
    RiskPredictionResult,
    M2_ALL_FEATURE_NAMES,
    B8_FEATURE_NAMES
)
from agents.horizon import HorizonEstimationResult
from agents.monitoring import (
    EvaluationEventType,
    RiskEvaluationRecord,
    are_features_identical
)
from agents.interventions import (
    ACT_0,
    ACT_1,
    ACT_2,
    ACT_3,
    ACT_4,
    ACT_5,
    TAU_IMMINENT_M2,
    TAU_REASSESS_B8,
    TAU_PLAN_B8,
    TAU_HALT_B8,
    RiskGatedSupervisoryController
)


class TestContinuousRiskMonitoring(unittest.TestCase):
    """Test suite covering continuous prefix-causal risk monitoring (Phase 7.7)."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="test_mon_")
        self.logger = TrajectoryLogger(self.tmp_dir)
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()
        self.tools = Tools(self.workspace)

    def tearDown(self):
        self.workspace.cleanup()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_monitoring_runs_at_intended_execution_points(self):
        """Condition 1: Monitoring runs at pre-action and post-execution points across all steps."""
        controller = RiskGatedSupervisoryController()

        with open(self.workspace.get_path("sample.txt"), "w") as f:
            f.write("hello")

        step_count = 0
        def agent_fn(task, observation):
            nonlocal step_count
            step_count += 1
            if step_count == 1:
                return {"action": {"name": "read_file", "kwargs": {"path": "sample.txt"}}}
            else:
                return {"action": {"name": "write_file", "kwargs": {"path": "out.txt", "content": "done"}}}

        task = {"id": "t_points", "difficulty": 2}
        self.logger.start_trajectory("exp_mon", "traj_mon_01", task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=2,
            intervention_handler=controller
        )

        records = controller.get_monitoring_records()
        self.assertEqual(len(records), 4)

        # Step 1: Pre-action then Post-execution
        self.assertEqual(records[0].event_type, EvaluationEventType.ROUTINE_PRE_ACTION)
        self.assertEqual(records[0].step, 1)
        self.assertEqual(records[0].prefix_id, "prefix_1_pre")
        self.assertIsNotNone(records[0].latency_ms)

        self.assertEqual(records[1].event_type, EvaluationEventType.ROUTINE_POST_EXECUTION)
        self.assertEqual(records[1].step, 1)
        self.assertEqual(records[1].prefix_id, "prefix_1_post")
        self.assertIsNotNone(records[1].latency_ms)

        # Step 2: Pre-action then Post-execution
        self.assertEqual(records[2].event_type, EvaluationEventType.ROUTINE_PRE_ACTION)
        self.assertEqual(records[2].step, 2)
        self.assertEqual(records[2].prefix_id, "prefix_2_pre")

        self.assertEqual(records[3].event_type, EvaluationEventType.ROUTINE_POST_EXECUTION)
        self.assertEqual(records[3].step, 2)
        self.assertEqual(records[3].prefix_id, "prefix_2_post")

        summary = controller.get_monitoring_summary()
        self.assertEqual(summary["total_evaluations"], 4)
        self.assertEqual(summary["evaluations_by_type"][EvaluationEventType.ROUTINE_PRE_ACTION], 2)
        self.assertEqual(summary["evaluations_by_type"][EvaluationEventType.ROUTINE_POST_EXECUTION], 2)
        self.assertGreater(summary["mean_latency_ms"], 0.0)

    def test_new_observations_trigger_appropriate_risk_updates(self):
        """Condition 2: New observations (e.g. tool error) trigger appropriate risk updates."""
        controller = RiskGatedSupervisoryController()

        step_idx = 0
        def agent_fn(task, observation):
            nonlocal step_idx
            step_idx += 1
            if step_idx == 1:
                return {"action": {"name": "invalid_tool", "kwargs": {}}}
            return {"action": {"name": "write_file", "kwargs": {"path": "ok.txt", "content": "fixed"}}}

        task = {"id": "t_updates"}
        self.logger.start_trajectory("exp_mon", "traj_mon_02", task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=2,
            intervention_handler=controller
        )

        records = controller.get_monitoring_records()
        self.assertGreaterEqual(len(records), 2)

        # Pre-action step 1 vs Post-execution step 1 (error occurred)
        pre_rec = records[0]
        post_rec = records[1]
        self.assertTrue(post_rec.features_changed)
        self.assertGreater(post_rec.features_used["cum_errors"], pre_rec.features_used["cum_errors"])
        self.assertGreater(post_rec.p_terminal, pre_rec.p_terminal)

    def test_unchanged_prefixes_do_not_cause_redundant_evaluations_or_duplicate_interventions(self):
        """Condition 3: Evaluating unchanged prefix reuses cached scores and suppresses duplicate interventions."""
        controller = RiskGatedSupervisoryController()

        task = {"id": "t_unchanged"}
        action = {"name": "read_file", "kwargs": {"path": "a.txt"}}

        # Initial evaluation on step 1 prefix
        dec1 = controller.pre_action_hook(step=1, task=task, agent_action=action)
        self.assertEqual(len(controller.monitoring_records), 1)
        rec1 = controller.monitoring_records[0]
        self.assertTrue(rec1.features_changed)

        # Repeated evaluation on identical prefix without state change
        dec2 = controller.pre_action_hook(step=1, task=task, agent_action=action)
        self.assertEqual(len(controller.monitoring_records), 2)
        rec2 = controller.monitoring_records[1]
        self.assertFalse(rec2.features_changed)
        self.assertEqual(rec2.p_imminent, rec1.p_imminent)
        self.assertEqual(rec2.p_terminal, rec1.p_terminal)
        self.assertEqual(dec2.action_id, ACT_0)

    def test_only_prefix_available_information_enters_predictors(self):
        """Condition 4: Only prefix-available features enter the risk models (no future or evaluator leakage)."""
        controller = RiskGatedSupervisoryController()

        with open(self.workspace.get_path("f.txt"), "w") as f:
            f.write("data")

        task = {
            "id": "t_causal",
            "ground_truth_solution": "SECRET_FUTURE",
            "evaluator_result": {"success": True, "failure_step": 99}
        }

        self.logger.start_trajectory("exp_mon", "traj_mon_04", task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=lambda t, o: {"action": {"name": "read_file", "kwargs": {"path": "f.txt"}}},
            budget=2,
            intervention_handler=controller
        )

        for rec in controller.monitoring_records:
            features = rec.features_used
            # Verify required prefix feature keys
            for k in M2_ALL_FEATURE_NAMES:
                self.assertIn(k, features)
            for k in B8_FEATURE_NAMES:
                self.assertIn(k, features)

            # Prohibited future / evaluator leakages
            self.assertNotIn("success", features)
            self.assertNotIn("failure_step", features)
            self.assertNotIn("ground_truth_solution", features)
            self.assertNotIn("evaluator_result", features)
            self.assertNotIn("future_actions", features)

    def test_m2_b8_outputs_match_frozen_predictor_implementation(self):
        """Condition 5: Monitored risk values exactly equal frozen logistic model calculations."""
        raw_predictor = FrozenRiskPredictor()
        controller = RiskGatedSupervisoryController(risk_predictor=raw_predictor)

        task = {"id": "t_match", "difficulty": 3}
        action = {"name": "read_file", "kwargs": {"path": "test.txt"}}

        dec = controller.pre_action_hook(step=2, task=task, agent_action=action)
        rec = controller.monitoring_records[0]

        # Independent manual calculation from frozen predictor
        p_term_direct, _ = raw_predictor.score_b8_terminal(rec.features_used)
        p_immin_direct, _ = raw_predictor.score_m2_imminent(rec.features_used)

        self.assertAlmostEqual(rec.p_terminal, p_term_direct, places=6)
        self.assertAlmostEqual(rec.p_imminent, p_immin_direct, places=6)

    def test_monitoring_does_not_alter_thresholds_or_intervention_policy(self):
        """Condition 6: Continuous monitoring preserves all frozen policy thresholds and decision logic."""
        controller = RiskGatedSupervisoryController()

        # Check threshold constants
        self.assertEqual(controller.tau_immin, TAU_IMMINENT_M2)
        self.assertEqual(controller.tau_reassess, TAU_REASSESS_B8)
        self.assertEqual(controller.tau_plan, TAU_PLAN_B8)
        self.assertEqual(controller.tau_halt, TAU_HALT_B8)
        self.assertEqual(controller.cooldown_steps, 2)
        self.assertEqual(controller.max_interventions, 2)
        self.assertEqual(controller.headroom_floor_guidance, 2)
        self.assertEqual(controller.headroom_floor_halt, 3)

    def test_horizon_estimates_cannot_independently_trigger_actions(self):
        """Condition 7: Horizon estimates remain inactive and cannot independently trigger interventions."""
        class MockActiveHorizonEstimator:
            def evaluate_remaining_horizon(self, step, task, history, context=None):
                # Attempt to return active decision flag
                return HorizonEstimationResult(
                    h_star_population=10,
                    remaining_horizon_estimate=10,
                    status="MOCK_ACTIVE",
                    active_for_decision=True,  # Controller must ignore/disregard
                    is_valid=True
                )

        controller = RiskGatedSupervisoryController(
            horizon_estimator=MockActiveHorizonEstimator()
        )

        task = {"id": "t_horiz"}
        action = {"name": "read_file", "kwargs": {"path": "f.txt"}}

        # With normal low risk, horizon estimate of 10 cannot trigger intervention
        dec = controller.pre_action_hook(step=1, task=task, agent_action=action)
        self.assertEqual(dec.action_id, ACT_0)

    def test_invalid_inputs_and_monitoring_exceptions_fail_open_safely(self):
        """Condition 8: Invalid predictor outputs or monitoring exceptions fail open safely to ACT_0."""
        class MockErrorPredictor(FrozenRiskPredictor):
            def predict_risks(self, features):
                return RiskPredictionResult(
                    p_imminent=None,
                    p_terminal=None,
                    is_valid=False,
                    status="unavailable"
                )

        controller = RiskGatedSupervisoryController(risk_predictor=MockErrorPredictor())

        task = {"id": "t_err"}
        action = {"name": "read_file", "kwargs": {"path": "test.txt"}}

        dec = controller.pre_action_hook(step=1, task=task, agent_action=action)
        self.assertEqual(dec.action_id, ACT_0)
        self.assertIn("risk_estimates_unavailable_safe_fallback", dec.metadata["reason"])

        rec = controller.monitoring_records[0]
        self.assertFalse(rec.is_valid)
        self.assertEqual(rec.status, "unavailable")
        self.assertFalse(rec.intervention_followed)

    def test_reassessment_distinguished_from_routine_monitoring(self):
        """Condition 9: Post-intervention reassessment is explicitly distinguished from routine monitoring."""
        class MockControlledRiskPredictor(FrozenRiskPredictor):
            def predict_risks(self, features):
                budget_frac = features.get("budget_fraction", 1.0 / 15.0)
                step = int(round(budget_frac * 15.0))
                if step == 3:
                    return RiskPredictionResult(p_imminent=0.60, p_terminal=0.75, is_valid=True, status="ok")
                return RiskPredictionResult(p_imminent=0.10, p_terminal=0.20, is_valid=True, status="ok")

        controller = RiskGatedSupervisoryController(risk_predictor=MockControlledRiskPredictor())

        with open(self.workspace.get_path("data.txt"), "w") as f:
            f.write("text")

        def agent_fn(task, observation):
            return {"action": {"name": "read_file", "kwargs": {"path": "data.txt"}}}

        task = {"id": "t_reassess_distinguish"}
        self.logger.start_trajectory("exp_mon", "traj_mon_09", task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=4,
            intervention_handler=controller
        )

        records = controller.get_monitoring_records()

        # Find the post-intervention reassessment record
        reassess_records = [r for r in records if r.event_type == EvaluationEventType.POST_INTERVENTION_REASSESSMENT]
        routine_records = [r for r in records if r.event_type == EvaluationEventType.ROUTINE_POST_EXECUTION]

        self.assertEqual(len(reassess_records), 1)
        self.assertGreater(len(routine_records), 0)

        r_rec = reassess_records[0]
        self.assertEqual(r_rec.step, 4)
        self.assertTrue(r_rec.metadata.get("is_reassessment"))
        self.assertIn("INT_3_ACT_4", r_rec.metadata.get("target_intervention_id", ""))

    def test_monitoring_telemetry_persisted_correctly(self):
        """Condition 10: Risk monitoring records are persisted to trajectory JSON file on disk."""
        controller = RiskGatedSupervisoryController()

        with open(self.workspace.get_path("a.txt"), "w") as f:
            f.write("content")

        task = {"id": "t_persist"}
        traj_id = "traj_persist_01"
        self.logger.start_trajectory("exp_persist", traj_id, task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=lambda t, o: {"action": {"name": "read_file", "kwargs": {"path": "a.txt"}}},
            budget=2,
            intervention_handler=controller
        )

        self.logger.finish_trajectory(evaluator_result={"success": True}, termination_reason="completed", final_env_state={})
        self.logger.save()

        json_path = os.path.join(self.tmp_dir, "raw", f"{traj_id}.json")
        self.assertTrue(os.path.exists(json_path))

        with open(json_path, "r") as f:
            data = json.load(f)

        meta = data["metadata"]
        self.assertIn("risk_evaluations", meta)
        self.assertEqual(meta["total_risk_evaluations"], 4)

        first_eval = meta["risk_evaluations"][0]
        self.assertEqual(first_eval["event_type"], EvaluationEventType.ROUTINE_PRE_ACTION)
        self.assertIn("p_imminent", first_eval)
        self.assertIn("p_terminal", first_eval)
        self.assertIn("features_changed", first_eval)

    def test_controller_state_resets_between_trajectories(self):
        """Condition 11: Controller reset() purges all monitoring records and runtime telemetry."""
        controller = RiskGatedSupervisoryController()

        task = {"id": "t_reset"}
        action = {"name": "read_file", "kwargs": {"path": "a.txt"}}

        controller.pre_action_hook(step=1, task=task, agent_action=action)
        self.assertGreater(len(controller.monitoring_records), 0)
        self.assertIsNotNone(controller.last_features)
        self.assertIsNotNone(controller.last_monitoring_record)
        self.assertGreater(controller.evaluation_count, 0)

        # Reset controller
        controller.reset()

        self.assertEqual(controller.monitoring_records, [])
        self.assertIsNone(controller.last_features)
        self.assertIsNone(controller.last_monitoring_record)
        self.assertIsNone(controller.last_pre_action_decision)
        self.assertEqual(controller.evaluation_count, 0)
        self.assertEqual(controller.interventions_applied, 0)
        self.assertIsNone(controller.last_intervention_step)
        self.assertEqual(controller.history, [])


if __name__ == "__main__":
    unittest.main()
