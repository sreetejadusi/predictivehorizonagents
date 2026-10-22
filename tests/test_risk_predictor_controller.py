import json
import math
import os
import shutil
import tempfile
import unittest
from typing import Dict, Any

from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from trajectories.logger import TrajectoryLogger
from agents.loop import run_agent_loop
from agents.risk_predictor import (
    FrozenRiskPredictor,
    RiskPredictionResult,
    sigmoid,
    compute_tool_entropy_nats,
    B8_MODEL_NAME,
    B8_MEANS,
    B8_STDS,
    B8_WEIGHTS,
    M2_MODEL_NAME,
    M2_MEANS,
    M2_STDS,
    M2_WEIGHTS
)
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


class TestRiskPredictorCalculations(unittest.TestCase):
    """Verifies reproduction of frozen M2 and B8 calculations against reference benchmarks."""

    def setUp(self):
        self.predictor = FrozenRiskPredictor()

    def test_b8_reference_reproduction(self):
        """B8 on Level 3 task at Step 1 (t=1, 0 errors) must equal 0.5941 exactly (Phase 5.10 & 6.9)."""
        features = {
            "task_difficulty": 3.0,
            "budget_fraction": 1.0 / 15.0,
            "cum_errors": 0.0
        }
        p_term, err = self.predictor.score_b8_terminal(features)
        self.assertIsNone(err)
        self.assertIsNotNone(p_term)
        # Reference calculation from Phase 6.9: round(0.59407, 4) == 0.5941
        self.assertEqual(round(p_term, 4), 0.5941)

    def test_b8_dynamics_progression(self):
        """B8 score should dynamically escalate with error accumulation and time."""
        # Clean early step: low risk
        f_clean = {"task_difficulty": 1.0, "budget_fraction": 1.0 / 15.0, "cum_errors": 0.0}
        p_clean, _ = self.predictor.score_b8_terminal(f_clean)

        # High error step: high risk
        f_error = {"task_difficulty": 4.0, "budget_fraction": 10.0 / 15.0, "cum_errors": 6.0}
        p_error, _ = self.predictor.score_b8_terminal(f_error)

        self.assertLess(p_clean, 0.40)
        self.assertGreater(p_error, 0.70)

    def test_m2_reference_calculation(self):
        """M2 on clean step 1 reflects rare event base prevalence (pi = 3.10%)."""
        clean_features = {
            "task_difficulty": 3.0,
            "budget_fraction": 1.0 / 15.0,
            "cum_errors": 0.0,
            "consec_errors": 0.0,
            "rep_streak": 0.0,
            "tool_entropy_nats": 0.0,
            "unique_tools_count": 1.0,
            "input_tokens": 1000.0,
            "err_x_diff": 0.0,
            "err_x_budget": 0.0,
            "streak_x_rep": 0.0
        }
        p_immin, err = self.predictor.score_m2_imminent(clean_features)
        self.assertIsNone(err)
        self.assertIsNotNone(p_immin)
        # Should be very low on clean turn (less than 5%)
        self.assertLess(p_immin, 0.05)

    def test_m2_acute_deadlock_detection(self):
        """M2 detects acute repetition-error interactions sharply."""
        deadlock_features = {
            "task_difficulty": 3.0,
            "budget_fraction": 8.0 / 15.0,
            "cum_errors": 5.0,
            "consec_errors": 4.0,
            "rep_streak": 4.0,
            "tool_entropy_nats": 0.2,
            "unique_tools_count": 2.0,
            "input_tokens": 2500.0,
            "err_x_diff": 15.0,
            "err_x_budget": 5.0 * 8.0 / 15.0,
            "streak_x_rep": 16.0
        }
        p_deadlock, err = self.predictor.score_m2_imminent(deadlock_features)
        self.assertIsNone(err)
        self.assertIsNotNone(p_deadlock)
        # Escalates substantially over clean baseline (0.0079)
        self.assertGreater(p_deadlock, 0.06)
        self.assertGreater(p_deadlock, 0.0079 * 5)

    def test_distinct_target_semantics(self):
        """Verifies distinct targets: M2 models acute 1-step failure; B8 models terminal failure."""
        res = self.predictor.predict_risks({
            "task_difficulty": 2.0,
            "budget_fraction": 5.0 / 15.0,
            "cum_errors": 1.0,
            "consec_errors": 0.0,
            "rep_streak": 0.0,
            "tool_entropy_nats": 0.5,
            "unique_tools_count": 2.0,
            "input_tokens": 1200.0,
            "err_x_diff": 2.0,
            "err_x_budget": 1.0 * 5.0 / 15.0,
            "streak_x_rep": 0.0
        })
        self.assertTrue(res.is_valid)
        self.assertNotEqual(res.p_imminent, res.p_terminal)
        self.assertEqual(res.model_identities["imminent"], M2_MODEL_NAME)
        self.assertEqual(res.model_identities["terminal"], B8_MODEL_NAME)


class TestCausalPrefixExtraction(unittest.TestCase):
    """Verifies that feature extraction uses strictly past prefix information."""

    def setUp(self):
        self.predictor = FrozenRiskPredictor()

    def test_prefix_only_extraction(self):
        task = {"id": "data_processing_lvl3_01", "difficulty": 3}
        history = [
            {"agent_action": {"name": "read_file", "kwargs": {"path": "a.txt"}}, "tool_name": "read_file", "error": None},
            {"agent_action": {"name": "read_file", "kwargs": {"path": "b.txt"}}, "tool_name": "read_file", "error": "File not found"},
            {"agent_action": {"name": "read_file", "kwargs": {"path": "b.txt"}}, "tool_name": "read_file", "error": "File not found"}
        ]
        current_action = {"name": "read_file", "kwargs": {"path": "b.txt"}}

        features, warnings = self.predictor.extract_prefix_features(
            step=4,
            task=task,
            history=history,
            current_action=current_action,
            current_tokens={"input": 1500}
        )

        self.assertEqual(features["task_difficulty"], 3.0)
        self.assertEqual(features["budget_fraction"], 4.0 / 15.0)
        self.assertEqual(features["cum_errors"], 2.0)
        self.assertEqual(features["consec_errors"], 2.0)
        # Current action matches last 2 actions in history -> repetition streak is 2
        self.assertEqual(features["rep_streak"], 2.0)
        self.assertEqual(features["unique_tools_count"], 1.0)
        self.assertEqual(features["input_tokens"], 1500.0)
        # Interaction terms
        self.assertEqual(features["err_x_diff"], 2.0 * 3.0)
        self.assertEqual(features["err_x_budget"], 2.0 * (4.0 / 15.0))
        self.assertEqual(features["streak_x_rep"], 2.0 * 2.0)


class TestFailSafeRobustness(unittest.TestCase):
    """Verifies handling of missing, malformed, non-finite inputs and safe fallback semantics."""

    def setUp(self):
        self.predictor = FrozenRiskPredictor()

    def test_missing_features_handled_safely(self):
        incomplete_features = {"task_difficulty": 2.0}  # Missing budget_fraction, cum_errors, etc.
        res = self.predictor.predict_risks(incomplete_features)
        self.assertFalse(res.is_valid)
        self.assertEqual(res.status, "unavailable")
        self.assertIsNone(res.p_imminent)
        self.assertIsNone(res.p_terminal)
        self.assertTrue(len(res.warnings) > 0)

    def test_non_finite_inputs_handled_safely(self):
        nan_features = {
            "task_difficulty": float("nan"),
            "budget_fraction": 0.5,
            "cum_errors": 1.0,
            "consec_errors": 0.0,
            "rep_streak": 0.0,
            "tool_entropy_nats": 0.0,
            "unique_tools_count": 1.0,
            "input_tokens": 1000.0,
            "err_x_diff": 0.0,
            "err_x_budget": 0.0,
            "streak_x_rep": 0.0
        }
        res = self.predictor.predict_risks(nan_features)
        self.assertFalse(res.is_valid)
        self.assertEqual(res.status, "unavailable")

    def test_infinity_inputs_handled_safely(self):
        inf_features = {
            "task_difficulty": 2.0,
            "budget_fraction": float("inf"),
            "cum_errors": 1.0
        }
        p_term, err = self.predictor.score_b8_terminal(inf_features)
        self.assertIsNone(p_term)
        self.assertIn("Non-finite", err)


class TestPolicyThresholdBoundaries(unittest.TestCase):
    """Verifies threshold-boundary behavior of POL_ADAPT_RISK_GATED in the controller."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_ctrl_")
        self.logger = TrajectoryLogger(self.temp_dir)
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()
        self.tools = Tools(self.workspace)

    def tearDown(self):
        self.workspace.cleanup()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_rule_4_approach_reassess_threshold_boundary(self):
        """Rule 4 (ACT_2) fires when consec_errors >= 1 AND p_term >= 0.65; does NOT fire if p_term < 0.65."""
        # Create a mock predictor where we can control p_terminal
        class MockPredictor(FrozenRiskPredictor):
            def __init__(self, target_p_term):
                super().__init__()
                self.target_p_term = target_p_term

            def predict_risks(self, features):
                return RiskPredictionResult(
                    p_imminent=0.05,
                    p_terminal=self.target_p_term,
                    is_valid=True,
                    status="ok"
                )

        # Sub-threshold: p_term = 0.64 (< 0.65) -> must NOT trigger ACT_2 despite error
        ctrl_sub = RiskGatedSupervisoryController(risk_predictor=MockPredictor(0.64))
        obs, dec = ctrl_sub.post_execution_hook(
            step=2,
            task={"id": "test_t"},
            agent_action={"name": "read_file"},
            tool_result={"error": "File error"},
            observation="Error: File error"
        )
        self.assertEqual(dec.action_id, ACT_0)
        self.assertNotIn("[SUPERVISOR NOTICE]", obs)

        # At-or-above threshold: p_term = 0.65 (>= 0.65) -> MUST trigger ACT_2
        ctrl_sup = RiskGatedSupervisoryController(risk_predictor=MockPredictor(0.65))
        obs, dec = ctrl_sup.post_execution_hook(
            step=2,
            task={"id": "test_t"},
            agent_action={"name": "read_file"},
            tool_result={"error": "File error"},
            observation="Error: File error"
        )
        self.assertEqual(dec.action_id, ACT_2)
        self.assertIn("[SUPERVISOR NOTICE]: The previous tool call failed with an error", obs)

    def test_rule_1_safe_halt_threshold_boundary(self):
        """Rule 1 (ACT_5) requires p_term >= 0.90, p_immin >= 0.50, streak >= 4, t >= 5, b_t >= 3."""
        class MockPredictor(FrozenRiskPredictor):
            def __init__(self, p_term, p_immin):
                super().__init__()
                self.p_term = p_term
                self.p_immin = p_immin

            def predict_risks(self, features):
                return RiskPredictionResult(
                    p_imminent=self.p_immin,
                    p_terminal=self.p_term,
                    is_valid=True,
                    status="ok"
                )

        action = {"name": "read_file", "kwargs": {"path": "bad.txt"}}

        # Case A: p_term = 0.89 (< 0.90) -> Does NOT halt
        ctrl_no_halt = RiskGatedSupervisoryController(risk_predictor=MockPredictor(0.89, 0.55))
        # Build history with streak of 4
        ctrl_no_halt.history = [
            {"agent_action": action}, {"agent_action": action},
            {"agent_action": action}, {"agent_action": action}
        ]
        dec = ctrl_no_halt.pre_action_hook(
            step=5,
            task={"id": "task_h"},
            agent_action=action
        )
        # Should not halt (may trigger Rule 2 ACT_4 repetition gate instead)
        self.assertNotEqual(dec.action_id, ACT_5)

        # Case B: p_term = 0.90, p_immin = 0.50, streak = 4, step = 5 -> MUST trigger ACT_5 Safe Halt
        ctrl_halt = RiskGatedSupervisoryController(risk_predictor=MockPredictor(0.90, 0.50))
        ctrl_halt.history = [
            {"agent_action": action}, {"agent_action": action},
            {"agent_action": action}, {"agent_action": action}
        ]
        dec = ctrl_halt.pre_action_hook(
            step=5,
            task={"id": "task_h"},
            agent_action=action
        )
        self.assertEqual(dec.action_id, ACT_5)
        self.assertTrue(dec.abort_episode)

    def test_rule_2_repetition_gate_threshold_boundary(self):
        """Rule 2 (ACT_4) requires streak >= 3 AND (p_immin >= 0.50 OR cum_errors >= 1)."""
        class MockPredictor(FrozenRiskPredictor):
            def __init__(self, p_immin):
                super().__init__()
                self.p_immin = p_immin

            def predict_risks(self, features):
                return RiskPredictionResult(
                    p_imminent=self.p_immin,
                    p_terminal=0.40,
                    is_valid=True,
                    status="ok"
                )

        action = {"name": "list_directory", "kwargs": {}}

        # Case A: streak = 3, 0 errors, p_immin = 0.49 (< 0.50) -> does NOT block
        ctrl_sub = RiskGatedSupervisoryController(risk_predictor=MockPredictor(0.49))
        ctrl_sub.history = [
            {"agent_action": action, "error": None},
            {"agent_action": action, "error": None}
        ]
        dec = ctrl_sub.pre_action_hook(
            step=3,
            task={"id": "task_r"},
            agent_action=action
        )
        self.assertEqual(dec.action_id, ACT_0)

        # Case B: streak = 3, 0 errors, p_immin = 0.50 (>= 0.50) -> MUST block via ACT_4
        ctrl_sup = RiskGatedSupervisoryController(risk_predictor=MockPredictor(0.50))
        ctrl_sup.history = [
            {"agent_action": action, "error": None},
            {"agent_action": action, "error": None}
        ]
        dec = ctrl_sup.pre_action_hook(
            step=3,
            task={"id": "task_r"},
            agent_action=action
        )
        self.assertEqual(dec.action_id, ACT_4)
        self.assertTrue(dec.block_execution)

    def test_safe_fallback_when_prediction_unavailable(self):
        """When risk estimation fails/unavailable, controller MUST fail open to ACT_0 and cannot intervene."""
        class BrokenPredictor(FrozenRiskPredictor):
            def predict_risks(self, features):
                return RiskPredictionResult(
                    p_imminent=None,
                    p_terminal=None,
                    is_valid=False,
                    status="unavailable",
                    warnings=["Predictor crashed"]
                )

        ctrl = RiskGatedSupervisoryController(risk_predictor=BrokenPredictor())
        action = {"name": "read_file", "kwargs": {"path": "test.txt"}}
        ctrl.history = [{"agent_action": action}, {"agent_action": action}, {"agent_action": action}]

        # Pre-action hook should fail open to ACT_0
        dec_pre = ctrl.pre_action_hook(step=4, task={"id": "t"}, agent_action=action)
        self.assertEqual(dec_pre.action_id, ACT_0)
        self.assertFalse(dec_pre.block_execution)
        self.assertFalse(dec_pre.abort_episode)

        # Post-execution hook should fail open to ACT_0
        obs, dec_post = ctrl.post_execution_hook(
            step=4,
            task={"id": "t"},
            agent_action=action,
            tool_result={"error": "fatal"},
            observation="Error: fatal"
        )
        self.assertEqual(dec_post.action_id, ACT_0)
        self.assertEqual(obs, "Error: fatal")

    def test_rule_5_plan_self_check_threshold_boundary(self):
        """Rule 5 (ACT_1) requires step in [4, 7], cum_errors == 0, k_t == 0, p_term >= 0.70."""
        class MockPredictor(FrozenRiskPredictor):
            def __init__(self, p_term):
                super().__init__()
                self.p_term = p_term

            def predict_risks(self, features):
                return RiskPredictionResult(
                    p_imminent=0.01,
                    p_terminal=self.p_term,
                    is_valid=True,
                    status="ok"
                )

        # Case A: p_term = 0.69 (< 0.70) at step 5 with 0 errors -> does NOT trigger ACT_1
        ctrl_sub = RiskGatedSupervisoryController(risk_predictor=MockPredictor(0.69))
        obs, dec = ctrl_sub.post_execution_hook(
            step=5,
            task={"id": "clean_task"},
            agent_action={"name": "list_directory"},
            tool_result={"result": "ok"},
            observation="Result: ok"
        )
        self.assertEqual(dec.action_id, ACT_0)
        self.assertNotIn("Plan verification checkpoint", obs)

        # Case B: p_term = 0.70 (>= 0.70) at step 5 with 0 errors -> MUST trigger ACT_1
        ctrl_sup = RiskGatedSupervisoryController(risk_predictor=MockPredictor(0.70))
        obs, dec = ctrl_sup.post_execution_hook(
            step=5,
            task={"id": "clean_task"},
            agent_action={"name": "list_directory"},
            tool_result={"result": "ok"},
            observation="Result: ok"
        )
        self.assertEqual(dec.action_id, ACT_1)
        self.assertIn("Plan verification checkpoint", obs)

    def test_cooldown_and_budget_constraints(self):
        """Verifies enforcement of K_max = 2, cooldown Delta t >= 2, and headroom floors."""
        class TriggerEverywherePredictor(FrozenRiskPredictor):
            def predict_risks(self, features):
                return RiskPredictionResult(
                    p_imminent=0.80,
                    p_terminal=0.85,
                    is_valid=True,
                    status="ok"
                )

        ctrl = RiskGatedSupervisoryController(risk_predictor=TriggerEverywherePredictor())
        action = {"name": "read_file", "kwargs": {"path": "loop.txt"}}
        ctrl.history = [{"agent_action": action}, {"agent_action": action}]

        # Step 3: Trigger 1 (ACT_4 repetition gate)
        dec1 = ctrl.pre_action_hook(step=3, task={"id": "t"}, agent_action=action)
        self.assertEqual(dec1.action_id, ACT_4)
        self.assertEqual(ctrl.interventions_applied, 1)

        # Step 4: Cooldown active (Delta t = 1 < 2) -> MUST be blocked by cooldown constraint
        dec2 = ctrl.pre_action_hook(step=4, task={"id": "t"}, agent_action=action)
        self.assertEqual(dec2.action_id, ACT_0)
        self.assertIn("cooldown_active", dec2.metadata.get("constraint_blocked", ""))

        # Step 5: Cooldown elapsed (Delta t = 2 >= 2) -> Trigger 2 allowed
        dec3 = ctrl.pre_action_hook(step=5, task={"id": "t"}, agent_action=action)
        self.assertEqual(dec3.action_id, ACT_4)
        self.assertEqual(ctrl.interventions_applied, 2)

        # Step 7: Budget cap exhausted (K_max = 2) -> 3rd intervention MUST be blocked
        dec4 = ctrl.pre_action_hook(step=7, task={"id": "t"}, agent_action=action)
        self.assertEqual(dec4.action_id, ACT_0)
        self.assertIn("budget_cap_exhausted", dec4.metadata.get("constraint_blocked", ""))

        # Headroom floor test: at step 14, b_t = 1 < 2 -> guidance strictly blocked
        ctrl_fresh = RiskGatedSupervisoryController(risk_predictor=TriggerEverywherePredictor())
        ctrl_fresh.history = [{"agent_action": action}, {"agent_action": action}]
        dec_late = ctrl_fresh.pre_action_hook(step=14, task={"id": "t"}, agent_action=action)
        self.assertEqual(dec_late.action_id, ACT_0)
        self.assertIn("headroom_floor_violated", dec_late.metadata.get("constraint_blocked", ""))

    def test_horizon_logic_strictly_inactive(self):
        """Verifies that horizon lookahead remains certified null and inactive."""
        ctrl = RiskGatedSupervisoryController()
        self.assertFalse(ctrl.horizon_lookahead_active)


class TestClosedLoopControllerIntegration(unittest.TestCase):
    """Verifies end-to-end execution of RiskGatedSupervisoryController in run_agent_loop."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_closed_loop_")
        self.logger = TrajectoryLogger(self.temp_dir)
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()
        self.tools = Tools(self.workspace)

    def tearDown(self):
        self.workspace.cleanup()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_end_to_end_controller_telemetry_logging(self):
        """Runs multi-step execution with RiskGatedSupervisoryController and verifies structured risk telemetry."""
        self.logger.start_trajectory("exp_ctrl", "traj_ctrl_01", {"id": "data_processing_lvl3_01", "difficulty": 3}, "test-model")

        step_counter = 0

        def agent_fn(task, observation):
            nonlocal step_counter
            step_counter += 1
            if step_counter == 1:
                return {"action": {"name": "read_file", "kwargs": {"path": "missing.txt"}}, "tokens": {"input": 1200, "output": 10}}
            elif step_counter == 2:
                return {"action": {"name": "write_file", "kwargs": {"path": "done.txt", "content": "1"}}, "tokens": {"input": 1400, "output": 10}}
            else:
                return {"action": {"name": "finish", "kwargs": {}}, "tokens": {"input": 1000, "output": 5}}

        controller = RiskGatedSupervisoryController()

        status = run_agent_loop(
            task={"id": "data_processing_lvl3_01", "difficulty": 3, "target_file": "done.txt"},
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=4,
            intervention_handler=controller
        )

        self.assertEqual(status, "finished")
        self.logger.finish_trajectory({"success": True}, "finished", "state_ok")
        self.logger.save()

        # Step 1 produced an error on Level 3 task:
        # B8 terminal risk is elevated (P_term >= 0.65), triggering ACT_2 approach reassess
        step1_interv = self.logger.steps[0]["intervention"]
        self.assertEqual(step1_interv["action_id"], ACT_2)
        meta1 = step1_interv["metadata"]
        self.assertIn("p_terminal", meta1)
        self.assertGreaterEqual(meta1["p_terminal"], TAU_REASSESS_B8)
        self.assertEqual(meta1["risk_status"], "ok")
        self.assertEqual(meta1["model_identities"]["terminal"], B8_MODEL_NAME)

        # Verify JSON serialization on disk
        json_path = os.path.join(self.temp_dir, "raw", "traj_ctrl_01.json")
        self.assertTrue(os.path.exists(json_path))
        with open(json_path, "r") as f:
            data = json.load(f)
        self.assertEqual(data["metadata"]["total_interventions"], 1)
        self.assertEqual(data["metadata"]["intervention_types"][ACT_2], 1)


if __name__ == "__main__":
    unittest.main()
