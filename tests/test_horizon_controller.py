"""Tests for Horizon Estimator Audit and Controller Integration (Phase 7.4).

Verifies:
1. HorizonEstimatorInterface audit results reflect Phase 5 findings:
   - Population reliable horizon H* = 0 under Policy 2 (Moderate)
   - Prefix-specific remaining horizon is None (unvalidated by offline traces)
   - active_for_decision is strictly False
2. Unavailable or null horizon estimates cannot independently trigger an intervention or halt.
3. Risk-gated intervention rules (ACT_1 to ACT_5) operate strictly based on verified risk events.
4. Fail-safe isolation: exceptions in horizon estimator fail safely to ACT_0 without crashing.
5. End-to-end trajectory logging serializes horizon telemetry accurately in step logs.
"""

import json
import os
import shutil
import tempfile
import unittest
from typing import Dict, Any, List, Optional

from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from trajectories.logger import TrajectoryLogger
from agents.loop import run_agent_loop
from agents.horizon import (
    HorizonEstimatorInterface,
    HorizonEstimationResult
)
from agents.risk_predictor import (
    FrozenRiskPredictor,
    RiskPredictionResult
)
from agents.interventions import (
    ACT_0,
    ACT_1,
    ACT_2,
    ACT_3,
    ACT_4,
    ACT_5,
    RiskGatedSupervisoryController
)


class TestHorizonEstimatorAudit(unittest.TestCase):
    """Verifies that HorizonEstimatorInterface codifies the audited Phase 5 findings."""

    def setUp(self):
        self.estimator = HorizonEstimatorInterface()

    def test_default_interface_contract(self):
        """Interface must report H*=0, estimate=None, status='UNVALIDATED_NULL_RESULT', active=False."""
        result = self.estimator.evaluate_remaining_horizon(step=1)

        self.assertIsInstance(result, HorizonEstimationResult)
        self.assertEqual(result.h_star_population, 0)
        self.assertIsNone(result.remaining_horizon_estimate)
        self.assertEqual(result.status, "UNVALIDATED_NULL_RESULT")
        self.assertEqual(result.qualification_policy, "Policy 2 (Moderate)")
        self.assertFalse(result.active_for_decision)
        self.assertFalse(result.is_valid)
        self.assertIn("reason", result.metadata)
        self.assertTrue(result.metadata.get("substitutions_prohibited"))

    def test_interface_preserves_null_across_steps_and_histories(self):
        """Null status must remain invariant across varying steps, tasks, and histories."""
        dummy_task = {"task_id": "test_01", "difficulty": 3}
        dummy_history = [{"step": 1, "tool_name": "run_command", "error": "file not found"}]

        for step in [1, 4, 7, 10, 15]:
            res = self.estimator.evaluate_remaining_horizon(
                step=step,
                task=dummy_task,
                history=dummy_history,
                context={"workspace": None}
            )
            self.assertEqual(res.h_star_population, 0)
            self.assertIsNone(res.remaining_horizon_estimate)
            self.assertFalse(res.active_for_decision)
            self.assertFalse(res.is_valid)


class TestHorizonControllerIntegration(unittest.TestCase):
    """Verifies integration of HorizonEstimatorInterface with RiskGatedSupervisoryController."""

    def setUp(self):
        self.controller = RiskGatedSupervisoryController()

    def test_controller_initialization(self):
        """Controller initializes with default HorizonEstimatorInterface and inactive lookahead."""
        self.assertIsInstance(self.controller.horizon_estimator, HorizonEstimatorInterface)
        self.assertFalse(self.controller.horizon_lookahead_active)
        self.assertIsNone(self.controller.last_horizon_prediction)

    def test_pre_action_telemetry_emission(self):
        """Pre-action hook evaluates horizon and populates horizon_telemetry in metadata."""
        task = {"task_id": "test_task", "difficulty": 1}
        action = {"name": "read_file", "kwargs": {"path": "test.txt"}}

        dec = self.controller.pre_action_hook(
            step=1,
            task=task,
            agent_action=action,
            context={"workspace": None}
        )

        self.assertIsNotNone(self.controller.last_horizon_prediction)
        self.assertEqual(self.controller.last_horizon_prediction.h_star_population, 0)
        self.assertIsNone(self.controller.last_horizon_prediction.remaining_horizon_estimate)

        meta = dec.metadata
        self.assertIn("horizon_telemetry", meta)
        h_telemetry = meta["horizon_telemetry"]
        self.assertEqual(h_telemetry["h_star_population"], 0)
        self.assertIsNone(h_telemetry["remaining_horizon_estimate"])
        self.assertEqual(h_telemetry["status"], "UNVALIDATED_NULL_RESULT")
        self.assertFalse(h_telemetry["active_for_decision"])

    def test_post_execution_telemetry_emission(self):
        """Post-execution hook populates horizon_telemetry in metadata."""
        task = {"task_id": "test_task", "difficulty": 1}
        action = {"name": "read_file", "kwargs": {"path": "test.txt"}}
        result = {"success": True, "result": "file contents"}

        obs, dec = self.controller.post_execution_hook(
            step=1,
            task=task,
            agent_action=action,
            tool_result=result,
            observation="Result: file contents"
        )

        meta = dec.metadata
        self.assertIn("horizon_telemetry", meta)
        h_telemetry = meta["horizon_telemetry"]
        self.assertEqual(h_telemetry["h_star_population"], 0)
        self.assertFalse(h_telemetry["active_for_decision"])

    def test_unavailable_horizon_cannot_trigger_intervention_or_halt(self):
        """Null/unavailable horizon telemetry must not independently trigger an intervention or halt."""
        task = {"task_id": "test_task", "difficulty": 1}
        action = {"name": "read_file", "kwargs": {"path": "clean.txt"}}

        # On clean turn with low risk, controller must permit execution (ACT_0)
        dec = self.controller.pre_action_hook(
            step=1,
            task=task,
            agent_action=action,
            context={"workspace": None}
        )
        self.assertEqual(dec.action_id, ACT_0)
        self.assertFalse(dec.abort_episode)
        self.assertFalse(dec.block_execution)

    def test_risk_rules_preserve_operation_with_horizon_telemetry(self):
        """Risk-gated rules (ACT_1 to ACT_5) trigger identically based on risk events."""
        class TriggerRepetitionPredictor(FrozenRiskPredictor):
            def predict_risks(self, features):
                return RiskPredictionResult(
                    p_imminent=0.60,
                    p_terminal=0.75,
                    is_valid=True,
                    status="ok"
                )

        ctrl = RiskGatedSupervisoryController(risk_predictor=TriggerRepetitionPredictor())
        action = {"name": "read_file", "kwargs": {"path": "loop.txt"}}
        ctrl.history = [{"agent_action": action}, {"agent_action": action}]

        # Step 3 with 2 previous repetitions -> streak = 3 -> triggers ACT_4
        dec = ctrl.pre_action_hook(
            step=3,
            task={"id": "test_rep"},
            agent_action=action
        )
        self.assertEqual(dec.action_id, ACT_4)
        self.assertTrue(dec.block_execution)
        self.assertIn("horizon_telemetry", dec.metadata)
        self.assertFalse(dec.metadata["horizon_telemetry"]["active_for_decision"])

    def test_fault_tolerant_horizon_exception_isolation(self):
        """If horizon estimator raises an exception, controller handles it safely without crashing."""
        class BrokenHorizonEstimator(HorizonEstimatorInterface):
            def evaluate_remaining_horizon(self, step, task=None, history=None, context=None):
                raise RuntimeError("Simulated horizon estimator crash")

        faulty_controller = RiskGatedSupervisoryController(
            horizon_estimator=BrokenHorizonEstimator()
        )

        task = {"task_id": "test_task", "difficulty": 1}
        action = {"name": "read_file", "kwargs": {"path": "test.txt"}}

        # pre_action_hook must not raise exception
        dec = faulty_controller.pre_action_hook(
            step=1,
            task=task,
            agent_action=action,
            context={"workspace": None}
        )
        self.assertEqual(dec.action_id, ACT_0)
        self.assertIn("horizon_telemetry", dec.metadata)
        self.assertEqual(dec.metadata["horizon_telemetry"]["status"], "ERROR")
        self.assertFalse(dec.metadata["horizon_telemetry"]["active_for_decision"])

        # post_execution_hook must not raise exception
        obs, post_dec = faulty_controller.post_execution_hook(
            step=1,
            task=task,
            agent_action=action,
            tool_result={"success": True, "result": "ok"},
            observation="Result: ok"
        )
        self.assertEqual(post_dec.action_id, ACT_0)
        self.assertEqual(post_dec.metadata["horizon_telemetry"]["status"], "ERROR")


class TestEndToEndHorizonTelemetryLogging(unittest.TestCase):
    """Verifies that horizon telemetry is faithfully serialized into trajectory logs."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_horizon_logging_")
        self.logger = TrajectoryLogger(self.temp_dir)
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()
        self.tools = Tools(self.workspace)

    def tearDown(self):
        self.workspace.cleanup()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_trajectory_json_contains_horizon_telemetry(self):
        """Running the agent loop with RiskGatedSupervisoryController records horizon_telemetry in JSON."""
        self.logger.start_trajectory("exp_hz", "traj_hz_01", {"id": "task_hz_01", "difficulty": 2}, "test-model")

        step_counter = 0

        def agent_fn(task, observation):
            nonlocal step_counter
            step_counter += 1
            if step_counter == 1:
                return {"action": {"name": "read_file", "kwargs": {"path": "clean.txt"}}, "tokens": {"input": 1200, "output": 10}}
            else:
                return {"action": {"name": "finish", "kwargs": {}}, "tokens": {"input": 1000, "output": 5}}

        controller = RiskGatedSupervisoryController()

        status = run_agent_loop(
            task={"id": "task_hz_01", "difficulty": 2},
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=4,
            intervention_handler=controller
        )

        self.assertEqual(status, "finished")
        self.logger.finish_trajectory({"success": True}, "finished", "state_ok")
        self.logger.save()

        # Verify step 1 has horizon_telemetry in logger memory
        step1_interv = self.logger.steps[0]["intervention"]
        meta1 = step1_interv["metadata"]
        self.assertIn("horizon_telemetry", meta1)
        h_telemetry = meta1["horizon_telemetry"]
        self.assertEqual(h_telemetry["h_star_population"], 0)
        self.assertIsNone(h_telemetry["remaining_horizon_estimate"])
        self.assertEqual(h_telemetry["status"], "UNVALIDATED_NULL_RESULT")
        self.assertEqual(h_telemetry["qualification_policy"], "Policy 2 (Moderate)")
        self.assertFalse(h_telemetry["active_for_decision"])

        # Verify raw JSON saved on disk contains horizon_telemetry
        json_path = os.path.join(self.temp_dir, "raw", "traj_hz_01.json")
        self.assertTrue(os.path.exists(json_path))
        with open(json_path, "r") as f:
            data = json.load(f)

        step0 = data["steps"][0]
        meta_on_disk = step0["intervention"]["metadata"]
        self.assertIn("horizon_telemetry", meta_on_disk)
        self.assertEqual(meta_on_disk["horizon_telemetry"]["h_star_population"], 0)
        self.assertFalse(meta_on_disk["horizon_telemetry"]["active_for_decision"])


if __name__ == "__main__":
    unittest.main()
