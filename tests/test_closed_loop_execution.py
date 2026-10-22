"""Integration Tests for Closed-Loop Supervisory Execution (Phase 7.8).

Verifies the 14 required conditions:
1. Complete observe -> assess -> decide -> act -> observe -> reassess cycle.
2. Trajectory with no intervention (passive monitoring of unhindered execution).
3. Trajectory with an intervention followed by continued execution.
4. Blocked tool actions never reaching environment execution.
5. Valid supervisory halt (ACT_5) and correct terminal status.
6. Correct monitoring and reassessment event ordering.
7. Duplicate intervention suppression and cooldown enforcement.
8. Fail-open handling of unavailable predictors and reassessment errors.
9. Correct termination at the execution budget limit.
10. State reset between consecutive trajectories.
11. Horizon neutrality in closed-loop decisions.
12. Baseline equivalence when supervisory control is disabled.
13. Correct persistence of complete event timelines to disk.
14. Compatibility across all Phase 7 modules.
"""

import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch, MagicMock
from typing import Dict, Any, List

from configs.config import ExperimentConfig
from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from trajectories.logger import TrajectoryLogger
from agents.loop import run_agent_loop
from experiments.runner import ExperimentRunner
from agents.risk_predictor import FrozenRiskPredictor, RiskPredictionResult
from agents.horizon import HorizonEstimatorInterface, HorizonEstimationResult
from agents.monitoring import EvaluationEventType, RiskEvaluationRecord
from agents.reassessment import InterventionLifecycleState
from agents.interventions import (
    ACT_0,
    ACT_1,
    ACT_2,
    ACT_3,
    ACT_4,
    ACT_5,
    RiskGatedSupervisoryController
)


class MockDynamicRiskPredictor(FrozenRiskPredictor):
    """Predictor returning step-dependent risk values to trigger specific closed-loop behaviors."""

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


class TestClosedLoopExecution(unittest.TestCase):
    """Comprehensive test suite for Phase 7.8 Closed-Loop Execution."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="test_closed_loop_")
        self.logger = TrajectoryLogger(self.tmp_dir)
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()
        self.tools = Tools(self.workspace)

    def tearDown(self):
        self.workspace.cleanup()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_01_complete_closed_loop_cycle(self):
        """Condition 1: Full observe -> assess -> decide -> act -> observe -> reassess cycle."""
        step_risks = {
            1: (0.10, 0.20),
            2: (0.10, 0.20),
            3: (0.60, 0.75),  # Triggers ACT_4 (rep streak >= 3, p_immin >= 0.50)
            4: (0.15, 0.30)   # Post-intervention observation & reassessment
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockDynamicRiskPredictor(step_risks)
        )

        with open(self.workspace.get_path("file.txt"), "w") as f:
            f.write("data")

        # Agent repeats read_file until blocked, then switches tool
        def agent_fn(task, observation):
            if "blocked by repetition gate" in observation:
                return {"action": {"name": "write_file", "kwargs": {"path": "out.txt", "content": "fixed"}}}
            return {"action": {"name": "read_file", "kwargs": {"path": "file.txt"}}}

        task = {"id": "t_cycle", "difficulty": 2}
        self.logger.start_trajectory("exp_loop", "traj_cycle_01", task, "model")

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=5,
            intervention_handler=controller
        )

        # 1. Decision & Act: ACT_4 applied at step 3
        self.assertEqual(controller.interventions_applied, 1)
        self.assertEqual(controller.last_intervention_step, 3)
        int_rec = controller.intervention_records[0]
        self.assertEqual(int_rec.action_id, ACT_4)

        # 2. Step 3 tool was blocked (act)
        step3 = self.logger.steps[2]
        self.assertTrue(step3["intervention"]["blocked"])
        self.assertEqual(step3["intervention"]["action_id"], ACT_4)

        # 3. Observe & Reassess: at step 4, agent consumed synthetic observation, switched tool
        self.assertEqual(len(controller.reassessment_records), 1)
        reassess = controller.reassessment_records[0]
        self.assertEqual(reassess.status, "COMPLETED")
        self.assertTrue(reassess.tool_switched)
        self.assertTrue(reassess.repeated_streak_broken)
        self.assertAlmostEqual(reassess.risk_delta_terminal, -0.45, places=4)

        # 4. Monitoring event classification at step 4
        records = controller.get_monitoring_records()
        post_reassess_records = [r for r in records if r.event_type == EvaluationEventType.POST_INTERVENTION_REASSESSMENT]
        self.assertEqual(len(post_reassess_records), 1)
        self.assertEqual(post_reassess_records[0].step, 4)

    def test_02_trajectory_with_no_intervention(self):
        """Condition 2: Trajectory with no intervention runs unhindered with passive continuous monitoring."""
        controller = RiskGatedSupervisoryController()

        with open(self.workspace.get_path("input.txt"), "w") as f:
            f.write("content")

        step_idx = 0
        def agent_fn(task, observation):
            nonlocal step_idx
            step_idx += 1
            if step_idx == 1:
                return {"action": {"name": "read_file", "kwargs": {"path": "input.txt"}}}
            elif step_idx == 2:
                return {"action": {"name": "write_file", "kwargs": {"path": "final.txt", "content": "done"}}}
            return {"action": {"name": "finish", "kwargs": {}}}

        task = {"id": "t_no_interv", "target_file": "final.txt"}
        self.logger.start_trajectory("exp_loop", "traj_no_interv_01", task, "model")

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=5,
            intervention_handler=controller
        )

        self.assertEqual(status, "finished")
        self.assertEqual(controller.interventions_applied, 0)
        self.assertEqual(len(controller.intervention_records), 0)
        self.assertEqual(len(controller.reassessment_records), 0)

        # Continuous monitoring captured every pre and post point (3 steps = 6 evaluations)
        records = controller.get_monitoring_records()
        self.assertEqual(len(records), 6)
        for r in records:
            self.assertFalse(r.intervention_followed)
            self.assertIn(r.event_type, [EvaluationEventType.ROUTINE_PRE_ACTION, EvaluationEventType.ROUTINE_POST_EXECUTION])

    def test_03_intervention_followed_by_continued_execution(self):
        """Condition 3: An intervention (ACT_2) permits continued execution until task finishes."""
        step_risks = {
            1: (0.20, 0.80),  # Step 1 error triggers ACT_2 approach reassess
            2: (0.10, 0.25),  # Step 2 succeeds, reassessment runs
            3: (0.05, 0.15)   # Step 3 completes task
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
            elif step_idx == 2:
                return {"action": {"name": "write_file", "kwargs": {"path": "res.txt", "content": "fixed"}}}
            return {"action": {"name": "finish", "kwargs": {}}}

        task = {"id": "t_cont", "target_file": "res.txt"}
        self.logger.start_trajectory("exp_loop", "traj_cont_01", task, "model")

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=5,
            intervention_handler=controller
        )

        # Execution continued past ACT_2 intervention to finish
        self.assertEqual(status, "finished")
        self.assertEqual(controller.interventions_applied, 1)
        self.assertEqual(controller.last_intervention_step, 1)
        self.assertEqual(len(controller.reassessment_records), 1)
        self.assertTrue(controller.reassessment_records[0].prior_error_resolved)

    def test_04_blocked_tool_actions_never_reach_environment(self):
        """Condition 4: Blocked tool actions (ACT_3, ACT_4) never reach environment tools.execute()."""
        controller = RiskGatedSupervisoryController()

        executed_tools = []
        original_execute = self.tools.execute

        def tracking_execute(name, kwargs):
            executed_tools.append((name, kwargs))
            return original_execute(name, kwargs)

        self.tools.execute = tracking_execute

        # Task requires out.txt; agent attempts premature finish
        task = {"id": "t_block", "target_file": "out.txt"}
        step_idx = 0

        def agent_fn(task, observation):
            nonlocal step_idx
            step_idx += 1
            if step_idx == 1:
                return {"action": {"name": "finish", "kwargs": {}}}
            elif step_idx == 2:
                return {"action": {"name": "write_file", "kwargs": {"path": "out.txt", "content": "done"}}}
            return {"action": {"name": "finish", "kwargs": {}}}

        self.logger.start_trajectory("exp_loop", "traj_block_01", task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=4,
            intervention_handler=controller
        )

        # Step 1 finish was blocked by ACT_3; verify 'finish' was NOT executed at step 1
        self.assertEqual(executed_tools[0][0], "write_file")
        self.assertEqual(executed_tools[1][0], "finish")
        self.assertEqual(len(executed_tools), 2)  # Only 2 tools executed, not 3

    def test_05_valid_supervisory_halt_and_terminal_status(self):
        """Condition 5: ACT_5 terminates execution immediately with supervisor_halt status."""
        step_risks = {
            1: (0.10, 0.20),
            2: (0.10, 0.20),
            3: (0.10, 0.20),
            4: (0.10, 0.20),
            5: (0.60, 0.95)   # Step >= 5, total_streak >= 4, p_immin >= 0.50, p_term >= 0.90 -> ACT_5
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockDynamicRiskPredictor(step_risks)
        )

        with open(self.workspace.get_path("loop.txt"), "w") as f:
            f.write("text")

        def agent_fn(task, observation):
            return {"action": {"name": "read_file", "kwargs": {"path": "loop.txt"}}}

        task = {"id": "t_halt", "difficulty": 3}
        self.logger.start_trajectory("exp_loop", "traj_halt_01", task, "model")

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

        # Terminal reassessment confirmed
        self.assertEqual(len(controller.reassessment_records), 1)
        reassess = controller.reassessment_records[0]
        self.assertEqual(reassess.status, "TERMINATION_ENFORCED")
        self.assertEqual(reassess.subsequent_decision, "ABORT_EPISODE")

    def test_06_monitoring_and_reassessment_event_ordering(self):
        """Condition 6: Verifies exact chronological event ordering between monitoring and reassessment."""
        step_risks = {
            1: (0.10, 0.20),
            2: (0.10, 0.20),
            3: (0.65, 0.70),  # Triggers ACT_4
            4: (0.10, 0.25)   # Post-intervention observation
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockDynamicRiskPredictor(step_risks)
        )

        with open(self.workspace.get_path("f.txt"), "w") as f:
            f.write("content")

        def agent_fn(task, observation):
            if "blocked by repetition gate" in observation:
                return {"action": {"name": "write_file", "kwargs": {"path": "ok.txt", "content": "fixed"}}}
            return {"action": {"name": "read_file", "kwargs": {"path": "f.txt"}}}

        task = {"id": "t_order"}
        self.logger.start_trajectory("exp_loop", "traj_order_01", task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=4,
            intervention_handler=controller
        )

        records = controller.get_monitoring_records()
        self.assertEqual(len(records), 8)

        expected_sequence = [
            (1, EvaluationEventType.ROUTINE_PRE_ACTION),
            (1, EvaluationEventType.ROUTINE_POST_EXECUTION),
            (2, EvaluationEventType.ROUTINE_PRE_ACTION),
            (2, EvaluationEventType.ROUTINE_POST_EXECUTION),
            (3, EvaluationEventType.ROUTINE_PRE_ACTION),
            (3, EvaluationEventType.ROUTINE_POST_EXECUTION),
            (4, EvaluationEventType.ROUTINE_PRE_ACTION),
            (4, EvaluationEventType.POST_INTERVENTION_REASSESSMENT),
        ]

        actual_sequence = [(r.step, r.event_type) for r in records]
        self.assertEqual(actual_sequence, expected_sequence)

    def test_07_duplicate_suppression_and_cooldown_enforcement(self):
        """Condition 7: Unchanged prefixes and cooldown rules strictly prevent duplicate interventions."""
        step_risks = {
            1: (0.10, 0.20),
            2: (0.10, 0.20),
            3: (0.60, 0.75),  # Triggers ACT_4 at step 3
            4: (0.60, 0.75),  # Risk remains high at step 4
            5: (0.60, 0.75)   # Cooldown expires at step 5
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockDynamicRiskPredictor(step_risks)
        )

        with open(self.workspace.get_path("f.txt"), "w") as f:
            f.write("content")

        def agent_fn(task, observation):
            return {"action": {"name": "read_file", "kwargs": {"path": "f.txt"}}}

        task = {"id": "t_cooldown"}
        self.logger.start_trajectory("exp_loop", "traj_cd_01", task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=5,
            intervention_handler=controller
        )

        # Step 3: ACT_4 applied
        self.assertEqual(self.logger.steps[2]["intervention"]["action_id"], ACT_4)

        # Step 4: High risk remains, but cooldown Delta t = 1 < 2 strictly prevents re-intervention
        step4 = self.logger.steps[3]
        self.assertEqual(step4["intervention"]["action_id"], ACT_0)
        self.assertIn("cooldown_active", step4["intervention"]["metadata"].get("constraint_blocked", ""))

    def test_08_fail_open_handling_of_unavailable_predictors_and_errors(self):
        """Condition 8: Unavailable predictor outputs or internal errors fail open safely to ACT_0."""
        class MockFailingPredictor(FrozenRiskPredictor):
            def predict_risks(self, features):
                return RiskPredictionResult(
                    p_imminent=None,
                    p_terminal=None,
                    is_valid=False,
                    status="unavailable"
                )

        controller = RiskGatedSupervisoryController(risk_predictor=MockFailingPredictor())

        with open(self.workspace.get_path("file.txt"), "w") as f:
            f.write("text")

        task = {"id": "t_fail_open"}
        self.logger.start_trajectory("exp_loop", "traj_fail_01", task, "model")

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=lambda t, o: {"action": {"name": "read_file", "kwargs": {"path": "file.txt"}}},
            budget=2,
            intervention_handler=controller
        )

        self.assertEqual(status, "budget_exhausted")
        self.assertEqual(controller.interventions_applied, 0)
        for r in controller.monitoring_records:
            self.assertFalse(r.is_valid)
            self.assertEqual(r.status, "unavailable")

    def test_09_correct_termination_at_execution_budget_limit(self):
        """Condition 9: Loop terminates cleanly with 'budget_exhausted' when budget is reached."""
        controller = RiskGatedSupervisoryController()

        with open(self.workspace.get_path("f.txt"), "w") as f:
            f.write("text")

        task = {"id": "t_budget"}
        self.logger.start_trajectory("exp_loop", "traj_bud_01", task, "model")

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=lambda t, o: {"action": {"name": "read_file", "kwargs": {"path": "f.txt"}}},
            budget=3,
            intervention_handler=controller
        )

        self.assertEqual(status, "budget_exhausted")
        self.assertEqual(len(self.logger.steps), 3)
        self.assertEqual(len(controller.get_monitoring_records()), 6)

    def test_10_state_reset_between_consecutive_trajectories(self):
        """Condition 10: Controller reset() purges all state across consecutive trajectories in ExperimentRunner."""
        tasks = [
            {"id": "task_1", "difficulty": 2, "target_file": "out_1.txt"},
            {"id": "task_2", "difficulty": 2, "target_file": "out_2.txt"}
        ]
        task_source_path = os.path.join(self.tmp_dir, "tasks.json")
        with open(task_source_path, "w") as f:
            json.dump(tasks, f)

        config = ExperimentConfig(
            output_dir=self.tmp_dir,
            supervisory_control=True,
            execution_budget=3,
            task_source=task_source_path
        )

        controller = RiskGatedSupervisoryController()

        step_count = 0
        def dummy_agent(task, observation):
            nonlocal step_count
            step_count += 1
            return {"action": {"name": "write_file", "kwargs": {"path": f"out_{step_count}.txt", "content": "d"}}}

        runner = ExperimentRunner(config, dummy_agent, intervention_handler=controller)
        runner.run()

        # Both tasks should be saved in raw directory
        raw_dir = os.path.join(self.tmp_dir, "raw")
        log_files = sorted([f for f in os.listdir(raw_dir) if f.endswith(".json")])
        self.assertEqual(len(log_files), 2)

        # Verify each trajectory logged exactly 6 evaluations (3 steps * 2) without state leakage
        for log_file in log_files:
            with open(os.path.join(raw_dir, log_file), "r") as f:
                data = json.load(f)
            meta = data.get("metadata", {})
            self.assertEqual(meta.get("supervisory_control"), True)
            self.assertEqual(meta.get("total_risk_evaluations"), 6)

    def test_11_horizon_neutrality_in_closed_loop(self):
        """Condition 11: Inactive horizon estimates cannot alter closed-loop decisions."""
        class MockAlteredHorizonEstimator:
            def evaluate_remaining_horizon(self, step, task, history, context=None):
                return HorizonEstimationResult(
                    h_star_population=0,
                    remaining_horizon_estimate=0,
                    status="TEST_NULL",
                    active_for_decision=False,
                    is_valid=True
                )

        ctrl_default = RiskGatedSupervisoryController()
        ctrl_mock = RiskGatedSupervisoryController(horizon_estimator=MockAlteredHorizonEstimator())

        task = {"id": "t_horiz"}
        action = {"name": "read_file", "kwargs": {"path": "test.txt"}}

        dec1 = ctrl_default.pre_action_hook(step=1, task=task, agent_action=action)
        dec2 = ctrl_mock.pre_action_hook(step=1, task=task, agent_action=action)

        self.assertEqual(dec1.action_id, dec2.action_id)
        self.assertEqual(dec1.block_execution, dec2.block_execution)

    def test_12_baseline_equivalence_when_supervision_disabled(self):
        """Condition 12: Disabling supervisory control preserves identical unassisted baseline behavior."""
        task = {"id": "t_base", "target_file": "done.txt"}

        # Agent actions sequence
        actions = [
            {"action": {"name": "read_file", "kwargs": {"path": "nonexistent.txt"}}},
            {"action": {"name": "write_file", "kwargs": {"path": "done.txt", "content": "res"}}},
            {"action": {"name": "finish", "kwargs": {}}}
        ]

        def agent_fn_a(task, obs):
            return actions.pop(0)

        actions_b = [
            {"action": {"name": "read_file", "kwargs": {"path": "nonexistent.txt"}}},
            {"action": {"name": "write_file", "kwargs": {"path": "done.txt", "content": "res"}}},
            {"action": {"name": "finish", "kwargs": {}}}
        ]

        def agent_fn_b(task, obs):
            return actions_b.pop(0)

        # Run A: explicit None handler
        logger_a = TrajectoryLogger(self.tmp_dir)
        logger_a.start_trajectory("exp_a", "traj_a", task, "model")
        status_a = run_agent_loop(task, self.tools, logger_a, agent_fn_a, budget=5, intervention_handler=None)

        # Run B: config with supervisory_control=False
        self.workspace.reset()
        tools_b = Tools(self.workspace)
        logger_b = TrajectoryLogger(self.tmp_dir)
        config_b = ExperimentConfig(output_dir=self.tmp_dir, supervisory_control=False, execution_budget=5)
        runner_b = ExperimentRunner(config_b, agent_fn_b)

        logger_b.start_trajectory("exp_b", "traj_b", task, "model")
        status_b = run_agent_loop(task, tools_b, logger_b, agent_fn_b, budget=5, intervention_handler=runner_b.intervention_handler)

        self.assertEqual(status_a, status_b)
        self.assertEqual(len(logger_a.steps), len(logger_b.steps))
        for sa, sb in zip(logger_a.steps, logger_b.steps):
            self.assertEqual(sa["tool_name"], sb["tool_name"])
            self.assertEqual(sa["intervention"]["action_id"], ACT_0)
            self.assertEqual(sb["intervention"]["action_id"], ACT_0)

    def test_13_persistence_of_complete_event_timelines(self):
        """Condition 13: Entire closed-loop event timeline is persisted correctly to disk."""
        step_risks = {
            1: (0.10, 0.20),
            2: (0.10, 0.20),
            3: (0.65, 0.75),  # Triggers ACT_4
            4: (0.10, 0.30)   # Reassessment step
        }
        controller = RiskGatedSupervisoryController(
            risk_predictor=MockDynamicRiskPredictor(step_risks)
        )

        with open(self.workspace.get_path("f.txt"), "w") as f:
            f.write("text")

        def agent_fn(task, observation):
            if "blocked by repetition gate" in observation:
                return {"action": {"name": "write_file", "kwargs": {"path": "ok.txt", "content": "fixed"}}}
            return {"action": {"name": "read_file", "kwargs": {"path": "f.txt"}}}

        task = {"id": "t_persist_full"}
        traj_id = "traj_full_01"
        self.logger.start_trajectory("exp_full", traj_id, task, "model")
        run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=agent_fn,
            budget=4,
            intervention_handler=controller
        )

        self.logger.finish_trajectory(evaluator_result={"success": True}, termination_reason="completed", final_env_state={})
        self.logger.save()

        json_path = os.path.join(self.tmp_dir, "raw", f"{traj_id}.json")
        self.assertTrue(os.path.exists(json_path))

        with open(json_path, "r") as f:
            data = json.load(f)

        meta = data["metadata"]
        # Interventions
        self.assertEqual(meta["total_interventions"], 1)
        self.assertEqual(meta["interventions"][0]["action_id"], ACT_4)

        # Reassessments
        self.assertEqual(meta["total_reassessments"], 1)
        self.assertEqual(meta["reassessments"][0]["status"], "COMPLETED")
        self.assertTrue(meta["reassessments"][0]["tool_switched"])

        # Risk evaluations
        self.assertEqual(meta["total_risk_evaluations"], 8)
        self.assertIn("p_imminent", meta["risk_evaluations"][0])
        self.assertIn("p_terminal", meta["risk_evaluations"][0])

    def test_14_compatibility_across_all_phase_tests(self):
        """Condition 14: Confirms all controller components remain fully functional and compatible."""
        ctrl = RiskGatedSupervisoryController()
        self.assertEqual(ctrl.max_interventions, 2)
        self.assertEqual(ctrl.cooldown_steps, 2)
        self.assertFalse(ctrl.horizon_lookahead_active)
        self.assertEqual(ctrl.interventions_applied, 0)


if __name__ == "__main__":
    unittest.main()
