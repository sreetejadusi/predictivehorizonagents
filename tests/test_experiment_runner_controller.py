"""Tests for Connecting Supervisory Controller to Agent Execution (Phase 7.5).

Verifies:
1. ExperimentRunner constructs and connects RiskGatedSupervisoryController when supervision is enabled.
2. Standard-agent baseline configuration remains completely unassisted when supervision is disabled.
3. Controller decisions reach the correct pre-action and post-execution hooks during agent execution.
4. Tool calls are blocked (ACT_3, ACT_4), augmented (ACT_1, ACT_2), or halted (ACT_5) according to intervention semantics.
5. Fail-open behavior: invalid predictions or controller exceptions fail open to unhindered execution (ACT_0).
6. Horizon telemetry cannot independently trigger or modify controller decisions (active_for_decision=False).
7. Structured intervention and controller telemetry are persisted correctly in trajectory JSON files.
8. State isolation: repeated runs do not leak controller state across consecutive trajectories.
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
from agents.horizon import HorizonEstimatorInterface
from agents.risk_predictor import FrozenRiskPredictor, RiskPredictionResult
from agents.interventions import (
    ACT_0,
    ACT_1,
    ACT_2,
    ACT_3,
    ACT_4,
    ACT_5,
    ACT_1_PROMPT,
    ACT_2_PROMPT,
    ACT_4_PROMPT,
    InterventionDecision,
    RiskGatedSupervisoryController
)


class TestExperimentRunnerControllerConstruction(unittest.TestCase):
    """Verifies construction and configuration of supervisory controller in ExperimentRunner."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="test_runner_construct_")

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_standard_agent_baseline_disabled_by_default(self):
        """When supervisory_control is False, intervention_handler is None and baseline is preserved."""
        config = ExperimentConfig(
            output_dir=self.tmp_dir,
            supervisory_control=False
        )
        dummy_agent = lambda task, obs: {"action": {"name": "finish", "kwargs": {}}}
        runner = ExperimentRunner(config, dummy_agent)

        self.assertIsNone(runner.intervention_handler)

    def test_controller_constructed_when_supervisory_control_enabled(self):
        """When supervisory_control is True, RiskGatedSupervisoryController is constructed."""
        config = ExperimentConfig(
            output_dir=self.tmp_dir,
            supervisory_control=True
        )
        dummy_agent = lambda task, obs: {"action": {"name": "finish", "kwargs": {}}}
        runner = ExperimentRunner(config, dummy_agent)

        self.assertIsNotNone(runner.intervention_handler)
        self.assertIsInstance(runner.intervention_handler, RiskGatedSupervisoryController)
        self.assertEqual(runner.intervention_handler.max_interventions, 2)
        self.assertEqual(runner.intervention_handler.cooldown_steps, 2)

    def test_controller_configuration_kwargs_passed(self):
        """Controller configuration dictionary in config overrides default parameters."""
        config = ExperimentConfig(
            output_dir=self.tmp_dir,
            supervisory_control=True,
            controller_configuration={
                "tau_immin": 0.45,
                "tau_halt": 0.85,
                "max_interventions": 1,
                "cooldown_steps": 3
            }
        )
        dummy_agent = lambda task, obs: {"action": {"name": "finish", "kwargs": {}}}
        runner = ExperimentRunner(config, dummy_agent)

        ctrl = runner.intervention_handler
        self.assertEqual(ctrl.tau_immin, 0.45)
        self.assertEqual(ctrl.tau_halt, 0.85)
        self.assertEqual(ctrl.max_interventions, 1)
        self.assertEqual(ctrl.cooldown_steps, 3)

    def test_explicit_handler_injection_preserved(self):
        """Explicitly passed intervention_handler takes precedence over config."""
        config = ExperimentConfig(output_dir=self.tmp_dir, supervisory_control=False)
        custom_ctrl = RiskGatedSupervisoryController(max_interventions=5)
        dummy_agent = lambda task, obs: {"action": {"name": "finish", "kwargs": {}}}
        runner = ExperimentRunner(config, dummy_agent, intervention_handler=custom_ctrl)

        self.assertIs(runner.intervention_handler, custom_ctrl)
        self.assertEqual(runner.intervention_handler.max_interventions, 5)

    def test_construction_failure_fails_open_safely(self):
        """Invalid controller configuration parameters fail open to unassisted baseline without crashing."""
        config = ExperimentConfig(
            output_dir=self.tmp_dir,
            supervisory_control=True,
            controller_configuration={"invalid_unsupported_param": 999}
        )
        dummy_agent = lambda task, obs: {"action": {"name": "finish", "kwargs": {}}}
        runner = ExperimentRunner(config, dummy_agent)

        # Must fail open safely to None
        self.assertIsNone(runner.intervention_handler)


class TestExecutionPathInterventions(unittest.TestCase):
    """Verifies that controller decisions are properly executed in the agent loop."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="test_exec_path_")
        self.logger = TrajectoryLogger(self.tmp_dir)
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()
        self.tools = Tools(self.workspace)

    def tearDown(self):
        self.workspace.cleanup()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_repetition_blocking_consumed_by_agent(self):
        """ACT_4 blocks tool dispatch and passes synthetic warning observation to agent."""
        class MockElevatedRiskPredictor(FrozenRiskPredictor):
            def predict_risks(self, features):
                return RiskPredictionResult(
                    p_imminent=0.65,
                    p_terminal=0.70,
                    is_valid=True,
                    status="ok"
                )

        controller = RiskGatedSupervisoryController(risk_predictor=MockElevatedRiskPredictor())

        # Agent repeats read_file(bad.txt) until blocked, then switches tool
        observations_received = []
        step_count = 0

        def agent_fn(task, observation):
            nonlocal step_count
            step_count += 1
            observations_received.append(observation)
            if "blocked by repetition gate" in observation:
                # Agent consumes supervisory guidance and breaks deadlock
                return {"action": {"name": "write_file", "kwargs": {"path": "ok.txt", "content": "done"}}}
            else:
                return {"action": {"name": "read_file", "kwargs": {"path": "bad.txt"}}}

        # Create file so initial turns succeed without error (isolates repetition trigger)
        with open(self.workspace.get_path("bad.txt"), "w") as f:
            f.write("content")

        task = {"id": "t_rep", "difficulty": 2}
        self.logger.start_trajectory("exp_rep", "traj_rep_01", task, "model")
        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=5,
            intervention_handler=controller
        )

        # At step 3, repetition streak reached 3 and p_immin=0.65 >= 0.50 -> ACT_4 triggered
        self.assertEqual(controller.interventions_applied, 1)
        self.assertEqual(controller.last_intervention_step, 3)

        # Verify step 3 tool was blocked and synthetic observation was recorded
        step3 = self.logger.steps[2]
        self.assertEqual(step3["intervention"]["action_id"], ACT_4)
        self.assertTrue(step3["intervention"]["blocked"])

        # Verify agent received synthetic notice at step 4
        self.assertIn("blocked by repetition gate", observations_received[3])

    def test_post_execution_diagnostic_guidance_consumed(self):
        """ACT_2 augments observation with approach reassessment prompt upon error with high terminal risk."""
        class MockErrorRiskPredictor(FrozenRiskPredictor):
            def predict_risks(self, features):
                return RiskPredictionResult(
                    p_imminent=0.10,
                    p_terminal=0.80,
                    is_valid=True,
                    status="ok"
                )

        controller = RiskGatedSupervisoryController(risk_predictor=MockErrorRiskPredictor())
        observations_received = []

        def agent_fn(task, observation):
            observations_received.append(observation)
            if "[SUPERVISOR NOTICE]" in observation:
                return {"action": {"name": "finish", "kwargs": {}}}
            return {"action": {"name": "read_file", "kwargs": {"path": "missing_file.txt"}}}

        task = {"id": "t_diag", "difficulty": 3}
        self.logger.start_trajectory("exp_diag", "traj_diag_01", task, "model")
        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=4,
            intervention_handler=controller
        )

        # Step 1 errored and p_term=0.80 >= 0.65 -> ACT_2 triggered
        self.assertEqual(controller.interventions_applied, 1)
        step1 = self.logger.steps[0]
        self.assertEqual(step1["intervention"]["action_id"], ACT_2)
        self.assertTrue(step1["intervention"]["prompt_injected"])

        # Agent at step 2 received the augmented observation
        self.assertIn("[SUPERVISOR NOTICE]: The previous tool call failed with an error", observations_received[1])

    def test_safe_halt_aborts_episode(self):
        """ACT_5 immediately aborts episode and returns supervisor_halt."""
        with open(self.workspace.get_path("stuck.txt"), "w") as f:
            f.write("content")

        class StepGatedPredictor(FrozenRiskPredictor):
            def predict_risks(self, features):
                step = int(features.get("budget_fraction", 0) * 15)
                if step >= 5:
                    return RiskPredictionResult(p_imminent=0.60, p_terminal=0.95, is_valid=True, status="ok")
                return RiskPredictionResult(p_imminent=0.20, p_terminal=0.50, is_valid=True, status="ok")

        controller = RiskGatedSupervisoryController(risk_predictor=StepGatedPredictor())
        action = {"name": "read_file", "kwargs": {"path": "stuck.txt"}}

        task = {"id": "t_halt", "difficulty": 4}
        self.logger.start_trajectory("exp_halt", "traj_halt_01", task, "model")
        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=lambda t, o: {"action": action},
            budget=10,
            intervention_handler=controller
        )

        self.assertEqual(status, "supervisor_halt")
        self.assertEqual(controller.interventions_applied, 1)

        last_step = self.logger.steps[-1]
        self.assertEqual(last_step["intervention"]["action_id"], ACT_5)
        self.assertTrue(last_step["intervention"]["blocked"])
        self.assertIn("Execution halted by supervisory controller (ACT_5)", last_step["error"])


class TestStateIsolationAcrossTrajectories(unittest.TestCase):
    """Verifies that controller state is completely isolated across consecutive trajectories."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="test_isolation_")

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_reset_clears_controller_state_between_runs(self):
        """Intervention history, counters, and cooldowns do not leak from Task 1 to Task 2."""
        config = ExperimentConfig(
            output_dir=self.tmp_dir,
            supervisory_control=True,
            execution_budget=3
        )

        class TriggerRepetitionPredictor(FrozenRiskPredictor):
            def predict_risks(self, features):
                return RiskPredictionResult(
                    p_imminent=0.60,
                    p_terminal=0.75,
                    is_valid=True,
                    status="ok"
                )

        controller = RiskGatedSupervisoryController(risk_predictor=TriggerRepetitionPredictor())

        # Prepare 2 tasks
        tasks = [
            {"id": "task_isolation_01", "difficulty": 2},
            {"id": "task_isolation_02", "difficulty": 2}
        ]
        task_source_path = os.path.join(self.tmp_dir, "test_tasks.json")
        with open(task_source_path, "w") as f:
            json.dump(tasks, f)
        config.task_source = task_source_path

        # Scripted agent that executes 3 identical actions (triggers ACT_4 on step 3)
        def agent_fn(task, obs):
            return {"action": {"name": "read_file", "kwargs": {"path": "loop.txt"}}}

        runner = ExperimentRunner(config, agent_fn, intervention_handler=controller)
        runner.run()

        # Both tasks should have triggered exactly 2 interventions (ACT_2 at step 1, ACT_4 at step 3)
        # If state had leaked, Task 2 would have seen K_max exhausted and triggered 0 interventions
        raw_dir = os.path.join(self.tmp_dir, "raw")
        log_files = [f for f in os.listdir(raw_dir) if f.endswith(".json")]
        self.assertEqual(len(log_files), 2)

        for log_file in log_files:
            with open(os.path.join(raw_dir, log_file), "r") as f:
                data = json.load(f)
            meta = data.get("metadata", {})
            self.assertEqual(meta.get("supervisory_control"), True)
            self.assertEqual(meta.get("controller_type"), "RiskGatedSupervisoryController")
            self.assertEqual(meta.get("total_interventions"), 2)
            self.assertEqual(meta.get("intervention_types", {}).get(ACT_2), 1)
            self.assertEqual(meta.get("intervention_types", {}).get(ACT_4), 1)


class TestFailOpenAndHorizonIntegrity(unittest.TestCase):
    """Verifies fail-open safety and horizon neutrality under execution conditions."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="test_fail_open_")
        self.logger = TrajectoryLogger(self.tmp_dir)
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()
        self.tools = Tools(self.workspace)

    def tearDown(self):
        self.workspace.cleanup()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_invalid_risk_prediction_fails_open_to_act_0(self):
        """When risk prediction returns invalid or non-finite values, controller allows unhindered continuation."""
        class InvalidRiskPredictor(FrozenRiskPredictor):
            def predict_risks(self, features):
                return RiskPredictionResult(
                    p_imminent=None,
                    p_terminal=None,
                    is_valid=False,
                    status="unavailable"
                )

        controller = RiskGatedSupervisoryController(risk_predictor=InvalidRiskPredictor())
        action = {"name": "read_file", "kwargs": {"path": "clean.txt"}}

        dec = controller.pre_action_hook(step=1, task={"id": "t"}, agent_action=action)
        self.assertEqual(dec.action_id, ACT_0)
        self.assertEqual(dec.metadata["reason"], "risk_estimates_unavailable_safe_fallback")

        obs, post_dec = controller.post_execution_hook(
            step=1,
            task={"id": "t"},
            agent_action=action,
            tool_result={"result": "ok"},
            observation="Result: ok"
        )
        self.assertEqual(post_dec.action_id, ACT_0)
        self.assertEqual(obs, "Result: ok")

    def test_horizon_telemetry_neutrality_in_agent_loop(self):
        """Horizon telemetry has active_for_decision=False and cannot independently cause interventions."""
        controller = RiskGatedSupervisoryController()

        # Clean agent that finishes cleanly
        def agent_fn(task, obs):
            return {"action": {"name": "finish", "kwargs": {}}}

        task = {"id": "t_clean", "difficulty": 1}
        self.logger.start_trajectory("exp_clean", "traj_clean_01", task, "model")
        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=3,
            intervention_handler=controller
        )

        self.assertEqual(status, "finished")
        step0 = self.logger.steps[0]
        h_telemetry = step0["intervention"]["metadata"]["horizon_telemetry"]
        self.assertEqual(h_telemetry["h_star_population"], 0)
        self.assertIsNone(h_telemetry["remaining_horizon_estimate"])
        self.assertEqual(h_telemetry["status"], "UNVALIDATED_NULL_RESULT")
        self.assertFalse(h_telemetry["active_for_decision"])
        self.assertEqual(step0["intervention"]["action_id"], ACT_0)


if __name__ == "__main__":
    unittest.main()
