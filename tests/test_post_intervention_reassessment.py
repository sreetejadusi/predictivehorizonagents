"""Tests for Post-Intervention Reassessment (Phase 7.6).

Verifies:
1. Reassessment for all intervention types:
   - ACT_1 (Plan self-check)
   - ACT_2 (Approach reassess)
   - ACT_3 (Deliverable gate)
   - ACT_4 (Repetition gate)
   - ACT_5 (Execution budget safe halt)
2. Intervention lifecycle state progression:
   - DECISION_GENERATED -> INTERVENTION_APPLIED -> OBSERVATION_RECEIVED -> REASSESSMENT_COMPLETED.
3. Observable state transition evaluation:
   - tool_switched, repeated_streak_broken, prior_error_resolved, deliverable_status_changed, headroom_remaining.
4. Recomputed risk telemetry:
   - M2 imminent risk, B8 terminal risk, risk_delta_imminent, risk_delta_terminal strictly from prefix features.
5. Input unavailability & fail-open resilience:
   - Unavailable risk predictor returns UNAVAILABLE status without crashing.
   - Exceptions inside reassessment produce FAILED status and fail open to ACT_0.
6. Cooldown enforcement:
   - High risk at step t+1 does not cause immediate repeated intervention (cooldown Delta t >= 2 enforced).
7. Trajectory logger and telemetry integration:
   - Reassessments properly recorded in logger metadata and serialized to trajectory JSON.
8. State isolation:
   - Controller reset() clears all pending and historical reassessment state across runs.
"""

import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch
from typing import Dict, Any, List

from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from trajectories.logger import TrajectoryLogger
from agents.loop import run_agent_loop
from agents.risk_predictor import FrozenRiskPredictor, RiskPredictionResult
from agents.reassessment import (
    InterventionLifecycleState,
    InterventionRecord,
    ReassessmentResult,
    compute_observable_state_transition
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


class MockConstantRiskPredictor(FrozenRiskPredictor):
    """Predictor returning constant risk values for predictable test scenarios."""

    def __init__(self, p_imminent: float = 0.60, p_terminal: float = 0.75, is_valid: bool = True):
        super().__init__()
        self._p_imminent = p_imminent
        self._p_terminal = p_terminal
        self._is_valid = is_valid

    def predict_risks(self, features: Dict[str, float]) -> RiskPredictionResult:
        if not self._is_valid:
            return RiskPredictionResult(
                p_imminent=None,
                p_terminal=None,
                is_valid=False,
                status="unavailable"
            )
        return RiskPredictionResult(
            p_imminent=self._p_imminent,
            p_terminal=self._p_terminal,
            is_valid=True,
            status="ok"
        )


class MockDynamicRiskPredictor(FrozenRiskPredictor):
    """Predictor returning step-dependent risk values to verify risk deltas."""

    def __init__(self, step_risks: Dict[int, tuple]):
        super().__init__()
        self.step_risks = step_risks

    def predict_risks(self, features: Dict[str, float]) -> RiskPredictionResult:
        budget_frac = features.get("budget_fraction", 1.0 / 15.0)
        step = int(round(budget_frac * 15.0))
        p_immin, p_term = self.step_risks.get(step, (0.20, 0.30))
        return RiskPredictionResult(
            p_imminent=p_immin,
            p_terminal=p_term,
            is_valid=True,
            status="ok"
        )


class TestPostInterventionReassessment(unittest.TestCase):
    """Test suite covering post-intervention reassessment mechanism (Phase 7.6)."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="test_reassess_")
        self.logger = TrajectoryLogger(self.tmp_dir)
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()
        self.tools = Tools(self.workspace)

    def tearDown(self):
        self.workspace.cleanup()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_reassessment_act4_repetition_gate(self):
        """ACT_4 triggered on repetition: verifies lifecycle progression and observable transition at t+1."""
        step_risks = {
            1: (0.10, 0.20),
            2: (0.10, 0.20),
            3: (0.65, 0.70),  # Triggers ACT_4 (total_streak >= 3, p_immin >= 0.50)
            4: (0.15, 0.35)   # Post-intervention reassessment step
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockDynamicRiskPredictor(step_risks)
        )

        with open(self.workspace.get_path("data.txt"), "w") as f:
            f.write("test data")

        def agent_fn(task, observation):
            if "blocked by repetition gate" in observation:
                return {"action": {"name": "write_file", "kwargs": {"path": "ok.txt", "content": "done"}}}
            return {"action": {"name": "read_file", "kwargs": {"path": "data.txt"}}}

        task = {"id": "t_rep_reassess", "difficulty": 2}
        self.logger.start_trajectory("exp_reassess", "traj_rep_reassess_01", task, "model")

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=5,
            intervention_handler=controller
        )

        # 1. Verify intervention applied at step 3
        self.assertEqual(controller.interventions_applied, 1)
        self.assertEqual(controller.last_intervention_step, 3)
        self.assertEqual(len(controller.intervention_records), 1)

        int_rec = controller.intervention_records[0]
        self.assertEqual(int_rec.action_id, ACT_4)
        self.assertEqual(int_rec.step_initiated, 3)
        self.assertEqual(int_rec.lifecycle_state, InterventionLifecycleState.REASSESSMENT_COMPLETED)
        self.assertIsNotNone(int_rec.reassessment)

        # 2. Verify reassessment result evaluated at step 4
        reassess = int_rec.reassessment
        self.assertEqual(reassess.status, "COMPLETED")
        self.assertEqual(reassess.step_evaluated, 4)
        self.assertEqual(reassess.target_action_id, ACT_4)

        # Pre vs Post risks
        self.assertEqual(reassess.pre_p_imminent, 0.65)
        self.assertEqual(reassess.pre_p_terminal, 0.70)
        self.assertEqual(reassess.post_p_imminent, 0.15)
        self.assertEqual(reassess.post_p_terminal, 0.35)
        self.assertAlmostEqual(reassess.risk_delta_imminent, -0.50, places=4)
        self.assertAlmostEqual(reassess.risk_delta_terminal, -0.35, places=4)

        # Observable state transitions
        self.assertTrue(reassess.tool_switched)  # read_file -> write_file
        self.assertTrue(reassess.repeated_streak_broken)  # Streak reset
        self.assertTrue(reassess.prior_error_resolved)
        self.assertEqual(reassess.headroom_remaining, 11)  # 15 - 4 = 11
        self.assertEqual(reassess.subsequent_decision, ACT_0)

        # 3. Verify telemetry captured in controller records and logger metadata
        self.assertEqual(len(controller.reassessment_records), 1)
        self.assertIs(controller.last_reassessment, reassess)
        self.assertEqual(self.logger.metadata["total_reassessments"], 1)
        self.assertEqual(len(self.logger.metadata["reassessments"]), 1)
        self.assertEqual(self.logger.metadata["reassessments"][0]["status"], "COMPLETED")

    def test_reassessment_act3_deliverable_gate(self):
        """ACT_3 deliverable gate: verifies deliverable_status_changed when missing file is created at t+1."""
        step_risks = {
            1: (0.10, 0.75),  # Agent attempts finish prematurely
            2: (0.10, 0.25)   # Agent writes required deliverable
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockDynamicRiskPredictor(step_risks)
        )

        task = {
            "id": "t_deliv_reassess",
            "target_file": "final_output.txt"
        }

        step_idx = 0
        def agent_fn(task, observation):
            nonlocal step_idx
            step_idx += 1
            if step_idx == 1:
                return {"action": {"name": "finish", "kwargs": {}}}
            elif step_idx == 2:
                return {"action": {"name": "write_file", "kwargs": {"path": "final_output.txt", "content": "complete"}}}
            return {"action": {"name": "finish", "kwargs": {}}}

        self.logger.start_trajectory("exp_deliv", "traj_deliv_01", task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=4,
            intervention_handler=controller
        )

        self.assertEqual(controller.interventions_applied, 1)
        self.assertEqual(controller.last_intervention_step, 1)

        int_rec = controller.intervention_records[0]
        self.assertEqual(int_rec.action_id, ACT_3)
        self.assertEqual(int_rec.lifecycle_state, InterventionLifecycleState.REASSESSMENT_COMPLETED)

        reassess = int_rec.reassessment
        self.assertIsNotNone(reassess)
        self.assertEqual(reassess.status, "COMPLETED")
        self.assertEqual(reassess.step_evaluated, 2)
        self.assertTrue(reassess.tool_switched)  # finish -> write_file
        self.assertTrue(reassess.deliverable_status_changed)  # final_output.txt now exists!
        self.assertAlmostEqual(reassess.risk_delta_terminal, -0.50, places=4)

    def test_reassessment_act2_approach_reassess(self):
        """ACT_2 approach reassess: verifies post-execution diagnostic guidance and prior_error_resolved at t+1."""
        step_risks = {
            1: (0.20, 0.80),  # Error occurs with high terminal risk -> ACT_2 triggered
            2: (0.10, 0.30)   # Step 2 succeeds
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockDynamicRiskPredictor(step_risks)
        )

        step_idx = 0
        def agent_fn(task, observation):
            nonlocal step_idx
            step_idx += 1
            if step_idx == 1:
                return {"action": {"name": "invalid_tool", "kwargs": {}}}
            return {"action": {"name": "write_file", "kwargs": {"path": "ok.txt", "content": "fixed"}}}

        task = {"id": "t_err_reassess"}
        self.logger.start_trajectory("exp_err", "traj_err_01", task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=2,
            intervention_handler=controller
        )

        self.assertEqual(controller.interventions_applied, 1)
        self.assertEqual(controller.last_intervention_step, 1)

        int_rec = controller.intervention_records[0]
        self.assertEqual(int_rec.action_id, ACT_2)
        self.assertEqual(int_rec.lifecycle_state, InterventionLifecycleState.REASSESSMENT_COMPLETED)

        reassess = int_rec.reassessment
        self.assertEqual(reassess.status, "COMPLETED")
        self.assertEqual(reassess.step_evaluated, 2)
        self.assertTrue(reassess.prior_error_resolved)
        self.assertAlmostEqual(reassess.risk_delta_terminal, -0.50, places=4)

    def test_reassessment_act1_plan_self_check(self):
        """ACT_1 plan self-check: triggers at step 4 without error and reassesses at step 5."""
        step_risks = {
            1: (0.10, 0.20),
            2: (0.10, 0.20),
            3: (0.10, 0.20),
            4: (0.10, 0.72),  # step in [4, 7], cum_err==0, p_term >= 0.70 -> ACT_1
            5: (0.10, 0.30)   # Reassessment step
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockDynamicRiskPredictor(step_risks)
        )

        def agent_fn(task, observation):
            return {"action": {"name": "write_file", "kwargs": {"path": "note.txt", "content": "active"}}}

        task = {"id": "t_plan_reassess"}
        self.logger.start_trajectory("exp_plan", "traj_plan_01", task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=6,
            intervention_handler=controller
        )

        self.assertEqual(controller.interventions_applied, 1)
        self.assertEqual(controller.last_intervention_step, 4)

        int_rec = controller.intervention_records[0]
        self.assertEqual(int_rec.action_id, ACT_1)
        self.assertEqual(int_rec.lifecycle_state, InterventionLifecycleState.REASSESSMENT_COMPLETED)

        reassess = int_rec.reassessment
        self.assertEqual(reassess.status, "COMPLETED")
        self.assertEqual(reassess.step_evaluated, 5)
        self.assertEqual(reassess.headroom_remaining, 10)  # 15 - 5 = 10
        self.assertAlmostEqual(reassess.risk_delta_terminal, -0.42, places=4)

    def test_reassessment_act5_safe_halt_enforcement(self):
        """ACT_5 safe halt: immediately generates terminal reassessment confirming enforcement."""
        step_risks = {
            1: (0.10, 0.20),
            2: (0.10, 0.20),
            3: (0.10, 0.20),
            4: (0.10, 0.20),
            5: (0.60, 0.95)   # step >= 5, total_streak >= 4, p_immin >= 0.50, p_term >= 0.90 -> ACT_5
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockDynamicRiskPredictor(step_risks)
        )

        with open(self.workspace.get_path("file.txt"), "w") as f:
            f.write("content")

        def agent_fn(task, observation):
            return {"action": {"name": "read_file", "kwargs": {"path": "file.txt"}}}

        task = {"id": "t_halt_reassess"}
        self.logger.start_trajectory("exp_halt", "traj_halt_01", task, "model")
        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=10,
            intervention_handler=controller
        )

        self.assertEqual(status, "supervisor_halt")
        self.assertEqual(controller.interventions_applied, 1)
        self.assertEqual(controller.last_intervention_step, 5)

        int_rec = controller.intervention_records[0]
        self.assertEqual(int_rec.action_id, ACT_5)
        self.assertEqual(int_rec.lifecycle_state, InterventionLifecycleState.REASSESSMENT_COMPLETED)

        reassess = int_rec.reassessment
        self.assertIsNotNone(reassess)
        self.assertEqual(reassess.status, "TERMINATION_ENFORCED")
        self.assertEqual(reassess.subsequent_decision, "ABORT_EPISODE")
        self.assertEqual(reassess.step_evaluated, 5)
        self.assertEqual(reassess.headroom_remaining, 10)  # 15 - 5 = 10

        last_step = self.logger.steps[-1]
        self.assertEqual(last_step["intervention"]["action_id"], ACT_5)
        self.assertEqual(last_step["intervention"]["metadata"]["reassessment"]["status"], "TERMINATION_ENFORCED")

    def test_reassessment_unavailable_when_risk_predictor_invalid(self):
        """When post-intervention risk estimates are unavailable, reassessment records UNAVAILABLE status safely."""
        class MockFailingRiskPredictor(FrozenRiskPredictor):
            def predict_risks(self, features):
                budget_frac = features.get("budget_fraction", 1.0 / 15.0)
                step = int(round(budget_frac * 15.0))
                if step <= 3:
                    return RiskPredictionResult(
                        p_imminent=0.60,
                        p_terminal=0.75,
                        is_valid=True,
                        status="ok"
                    )
                else:
                    return RiskPredictionResult(
                        p_imminent=None,
                        p_terminal=None,
                        is_valid=False,
                        status="unavailable"
                    )

        controller = RiskGatedSupervisoryController(
            risk_predictor=MockFailingRiskPredictor()
        )

        with open(self.workspace.get_path("test.txt"), "w") as f:
            f.write("text")

        def agent_fn(task, observation):
            return {"action": {"name": "read_file", "kwargs": {"path": "test.txt"}}}

        task = {"id": "t_unavail"}
        self.logger.start_trajectory("exp_unavail", "traj_unavail_01", task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=5,
            intervention_handler=controller
        )

        self.assertEqual(len(controller.intervention_records), 1)
        int_rec = controller.intervention_records[0]
        self.assertEqual(int_rec.lifecycle_state, InterventionLifecycleState.REASSESSMENT_UNAVAILABLE)

        reassess = int_rec.reassessment
        self.assertEqual(reassess.status, "UNAVAILABLE")
        self.assertIn("unavailable", reassess.failure_reason)
        self.assertIsNone(reassess.post_p_imminent)
        self.assertIsNone(reassess.post_p_terminal)
        self.assertIsNone(reassess.risk_delta_imminent)

    def test_reassessment_exception_fails_open_safely(self):
        """If reassessment computation raises an exception, controller handles it as FAILED and fails open."""
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockConstantRiskPredictor(p_imminent=0.60, p_terminal=0.75)
        )

        target_rec = InterventionRecord(
            intervention_id="INT_TEST_EXC",
            action_id=ACT_4,
            step_initiated=2,
            lifecycle_state=InterventionLifecycleState.INTERVENTION_APPLIED,
            pre_risk_imminent=0.60,
            pre_risk_terminal=0.75
        )
        controller.pending_reassessment = target_rec
        controller.intervention_records.append(target_rec)

        # Patch compute_observable_state_transition to simulate an unexpected error during reassessment
        with patch("agents.interventions.compute_observable_state_transition", side_effect=RuntimeError("Reassessment internal error")):
            obs, dec = controller.post_execution_hook(
                step=3,
                task={"id": "t"},
                agent_action={"name": "read_file", "kwargs": {"path": "file.txt"}},
                tool_result={"result": "data"},
                observation="Obs text"
            )

        self.assertEqual(target_rec.lifecycle_state, InterventionLifecycleState.REASSESSMENT_FAILED)
        self.assertEqual(target_rec.reassessment.status, "FAILED")
        self.assertIn("Reassessment internal error", target_rec.reassessment.failure_reason)
        self.assertEqual(dec.action_id, ACT_0)

    def test_cooldown_prevents_immediate_repeated_intervention(self):
        """High risk at step t+1 does NOT cause repeated intervention due to cooldown Delta t >= 2."""
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockConstantRiskPredictor(p_imminent=0.60, p_terminal=0.75)
        )

        with open(self.workspace.get_path("file.txt"), "w") as f:
            f.write("content")

        def agent_fn(task, observation):
            return {"action": {"name": "read_file", "kwargs": {"path": "file.txt"}}}

        task = {"id": "t_cooldown"}
        self.logger.start_trajectory("exp_cd", "traj_cd_01", task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=5,
            intervention_handler=controller
        )

        # ACT_4 triggers at step 3
        step3 = self.logger.steps[2]
        self.assertEqual(step3["intervention"]["action_id"], ACT_4)

        # At step 4, cooldown elapsed = 1 < 2 -> no new intervention possible
        step4 = self.logger.steps[3]
        self.assertEqual(step4["intervention"]["action_id"], ACT_0)
        self.assertIn("cooldown_active", step4["intervention"]["metadata"].get("constraint_blocked", ""))

    def test_reassessment_serialization_and_disk_persistence(self):
        """Verifies full serialization to dict and JSON file persistence on disk."""
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockConstantRiskPredictor(p_imminent=0.60, p_terminal=0.75)
        )

        with open(self.workspace.get_path("data.txt"), "w") as f:
            f.write("hello")

        def agent_fn(task, observation):
            return {"action": {"name": "read_file", "kwargs": {"path": "data.txt"}}}

        task = {"id": "t_json"}
        traj_id = "traj_json_01"
        self.logger.start_trajectory("exp_json", traj_id, task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=5,
            intervention_handler=controller
        )

        self.logger.finish_trajectory(evaluator_result={"success": False}, termination_reason="completed", final_env_state={})
        self.logger.save()

        json_path = os.path.join(self.tmp_dir, "raw", f"{traj_id}.json")
        self.assertTrue(os.path.exists(json_path))

        with open(json_path, "r") as f:
            data = json.load(f)

        meta = data["metadata"]
        self.assertIn("reassessments", meta)
        self.assertEqual(meta["total_reassessments"], 1)
        reassess_json = meta["reassessments"][0]
        self.assertEqual(reassess_json["status"], "COMPLETED")
        self.assertEqual(reassess_json["target_action_id"], ACT_4)
        self.assertIn("post_p_imminent", reassess_json)
        self.assertIn("post_p_terminal", reassess_json)

    def test_controller_reset_clears_all_reassessment_state(self):
        """Controller reset() completely purges pending and recorded reassessment tracking."""
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockConstantRiskPredictor(p_imminent=0.60, p_terminal=0.75)
        )

        target_rec = InterventionRecord(
            intervention_id="INT_RESET_01",
            action_id=ACT_4,
            step_initiated=2,
            lifecycle_state=InterventionLifecycleState.INTERVENTION_APPLIED
        )
        controller.pending_reassessment = target_rec
        controller.intervention_records.append(target_rec)
        controller.reassessment_records.append(
            ReassessmentResult(
                reassessment_id="REASSESS_RESET_01",
                target_intervention_id="INT_RESET_01",
                target_action_id=ACT_4,
                step_evaluated=3,
                status="COMPLETED"
            )
        )
        controller.last_reassessment = controller.reassessment_records[0]

        # Call reset
        controller.reset()

        self.assertEqual(controller.intervention_records, [])
        self.assertEqual(controller.reassessment_records, [])
        self.assertIsNone(controller.pending_reassessment)
        self.assertIsNone(controller.last_reassessment)
        self.assertEqual(controller.interventions_applied, 0)
        self.assertIsNone(controller.last_intervention_step)
        self.assertEqual(controller.history, [])


if __name__ == "__main__":
    unittest.main()
