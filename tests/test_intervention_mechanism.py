import json
import os
import shutil
import tempfile
import unittest
from typing import Dict, Any

from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from trajectories.logger import TrajectoryLogger
from agents.loop import run_agent_loop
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
    InterventionHandler,
    DynamicInterventionHandler,
    check_task_deliverables,
    is_repeated_action
)


class TestControlledWorkspaceCheckpointing(unittest.TestCase):
    """Verifies that ControlledWorkspace snapshot and restore work cleanly and isolate state."""

    def setUp(self):
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()

    def tearDown(self):
        self.workspace.cleanup()

    def test_snapshot_and_restore(self):
        # 1. Write initial file
        path_a = self.workspace.get_path("file_a.txt")
        with open(path_a, "w") as f:
            f.write("Initial state A")

        # 2. Snapshot checkpoint 1
        snap_dir = self.workspace.snapshot("ckpt_1")
        self.assertTrue(os.path.exists(snap_dir))
        self.assertTrue(self.workspace.has_snapshot("ckpt_1"))
        self.assertIn("ckpt_1", self.workspace.list_snapshots())

        # 3. Mutate workspace (overwrite file_a, create file_b)
        with open(path_a, "w") as f:
            f.write("Mutated state A")
        path_b = self.workspace.get_path("file_b.txt")
        with open(path_b, "w") as f:
            f.write("New file B")

        with open(path_a, "r") as f:
            self.assertEqual(f.read(), "Mutated state A")
        self.assertTrue(os.path.exists(path_b))

        # 4. Restore checkpoint 1
        self.workspace.restore("ckpt_1")

        # 5. Verify restored state
        with open(path_a, "r") as f:
            self.assertEqual(f.read(), "Initial state A")
        self.assertFalse(os.path.exists(path_b))

    def test_cleanup_removes_snapshots(self):
        snap_dir = self.workspace.snapshot("ckpt_temp")
        self.assertTrue(os.path.exists(snap_dir))
        self.workspace.cleanup()
        self.assertFalse(os.path.exists(snap_dir))
        self.assertIsNone(self.workspace.workspace_dir)


class TestInterventionHelperFunctions(unittest.TestCase):
    """Verifies deliverable checking and repetition detection logic."""

    def setUp(self):
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()

    def tearDown(self):
        self.workspace.cleanup()

    def test_check_task_deliverables(self):
        task = {
            "id": "test_task",
            "target_file": "output.txt",
            "evaluation_procedure": {
                "rules": [
                    {"type": "file_exists", "path": "output.txt"},
                    {"type": "file_exists", "path": "data/results.csv"}
                ]
            }
        }
        # Initially missing
        all_exist, missing = check_task_deliverables(task, self.workspace)
        self.assertFalse(all_exist)
        self.assertIn("output.txt", missing)
        self.assertIn("data/results.csv", missing)

        # Create one file
        with open(self.workspace.get_path("output.txt"), "w") as f:
            f.write("done")
        all_exist, missing = check_task_deliverables(task, self.workspace)
        self.assertFalse(all_exist)
        self.assertEqual(missing, ["data/results.csv"])

        # Create second file
        os.makedirs(os.path.dirname(self.workspace.get_path("data/results.csv")), exist_ok=True)
        with open(self.workspace.get_path("data/results.csv"), "w") as f:
            f.write("col1,col2")
        all_exist, missing = check_task_deliverables(task, self.workspace)
        self.assertTrue(all_exist)
        self.assertEqual(missing, [])

    def test_is_repeated_action(self):
        action = {"name": "read_file", "kwargs": {"path": "test.txt"}}
        history = [
            {"agent_action": {"name": "read_file", "kwargs": {"path": "test.txt"}}},
            {"agent_action": {"name": "read_file", "kwargs": {"path": "test.txt"}}}
        ]
        # With threshold=3, history having 2 identical preceding actions makes this the 3rd repetition
        self.assertTrue(is_repeated_action(history, action, threshold=3))

        # Different kwargs should not match
        action_diff = {"name": "read_file", "kwargs": {"path": "other.txt"}}
        self.assertFalse(is_repeated_action(history, action_diff, threshold=3))

        # Different tool should not match
        action_diff_tool = {"name": "list_directory", "kwargs": {}}
        self.assertFalse(is_repeated_action(history, action_diff_tool, threshold=3))


class TestInterventionActions(unittest.TestCase):
    """Verifies each approved supervisory action (ACT_0 through ACT_5) during agent execution."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_logger_")
        self.logger = TrajectoryLogger(self.temp_dir)
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()
        self.tools = Tools(self.workspace)

    def tearDown(self):
        self.workspace.cleanup()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_act_0_passive_continuation(self):
        """ACT_0 executes completely unmodified baseline loop."""
        self.logger.start_trajectory("exp_test", "traj_act_0", {"id": "task_0"}, "test-model")

        def dummy_agent(task, observation):
            return {
                "action": {"name": "write_file", "kwargs": {"path": "hello.txt", "content": "world"}},
                "tokens": {"input": 10, "output": 5, "total": 15}
            }

        handler = DynamicInterventionHandler()
        status = run_agent_loop(
            task={"id": "task_0"},
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=dummy_agent,
            budget=2,
            intervention_handler=handler
        )

        self.assertEqual(status, "budget_exhausted")
        self.assertEqual(len(self.logger.steps), 2)
        # Verify ACT_0 recorded
        for step in self.logger.steps:
            self.assertEqual(step["intervention"]["action_id"], ACT_0)
            self.assertFalse(step["intervention"]["blocked"])
            self.assertFalse(step["intervention"]["prompt_injected"])
        self.assertEqual(self.logger.metadata["total_interventions"], 0)

    def test_act_1_plan_self_check(self):
        """ACT_1 injects plan self-check prompt on target milestone step."""
        self.logger.start_trajectory("exp_test", "traj_act_1", {"id": "task_1"}, "test-model")
        observed_prompts = []

        def dummy_agent(task, observation):
            observed_prompts.append(observation)
            return {
                "action": {"name": "list_directory", "kwargs": {"path": "."}},
                "tokens": {"input": 10, "output": 5, "total": 15}
            }

        handler = DynamicInterventionHandler(
            enable_plan_self_check=True,
            plan_self_check_step=1
        )

        status = run_agent_loop(
            task={"id": "task_1"},
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=dummy_agent,
            budget=2,
            intervention_handler=handler
        )

        self.assertEqual(status, "budget_exhausted")
        # Step 1 should trigger ACT_1
        self.assertEqual(self.logger.steps[0]["intervention"]["action_id"], ACT_1)
        self.assertTrue(self.logger.steps[0]["intervention"]["prompt_injected"])
        self.assertEqual(self.logger.steps[0]["intervention"]["injected_tokens"], 45)
        # Agent on turn 2 must observe ACT_1 notice
        self.assertIn("[SUPERVISOR NOTICE]: Plan verification checkpoint", observed_prompts[1])

    def test_act_2_approach_reassess(self):
        """ACT_2 injects diagnostic reassessment prompt when a tool returns an error."""
        self.logger.start_trajectory("exp_test", "traj_act_2", {"id": "task_2"}, "test-model")
        observed_prompts = []

        def failing_agent(task, observation):
            observed_prompts.append(observation)
            return {
                "action": {"name": "read_file", "kwargs": {"path": "non_existent_file.txt"}},
                "tokens": {"input": 10, "output": 5, "total": 15}
            }

        handler = DynamicInterventionHandler(
            enable_approach_reassess=True
        )

        status = run_agent_loop(
            task={"id": "task_2"},
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=failing_agent,
            budget=2,
            intervention_handler=handler
        )

        self.assertEqual(status, "budget_exhausted")
        # Step 1 produced an error, ACT_2 should fire
        self.assertEqual(self.logger.steps[0]["intervention"]["action_id"], ACT_2)
        self.assertTrue(self.logger.steps[0]["intervention"]["prompt_injected"])
        self.assertEqual(self.logger.steps[0]["intervention"]["injected_tokens"], 75)
        # Next turn observation includes ACT_2 prompt
        self.assertIn("[SUPERVISOR NOTICE]: The previous tool call failed with an error", observed_prompts[1])

    def test_act_3_deliverable_gate_blocks_finish(self):
        """ACT_3 blocks premature finish when required deliverable is missing."""
        self.logger.start_trajectory("exp_test", "traj_act_3_block", {"id": "task_3_b"}, "test-model")
        task = {
            "id": "task_3_b",
            "target_file": "final_report.txt"
        }

        def premature_agent(task, observation):
            return {"action": {"name": "finish", "kwargs": {}}, "tokens": {"input": 10, "output": 5, "total": 15}}

        handler = DynamicInterventionHandler(
            enable_deliverable_gate=True
        )

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=premature_agent,
            budget=1,
            intervention_handler=handler
        )

        # Loop must NOT finish because finish was blocked
        self.assertEqual(status, "budget_exhausted")
        self.assertFalse(self.tools.is_finished)
        self.assertEqual(self.logger.steps[0]["intervention"]["action_id"], ACT_3)
        self.assertTrue(self.logger.steps[0]["intervention"]["blocked"])
        self.assertIn("final_report.txt", self.logger.steps[0]["error"])

    def test_act_3_deliverable_gate_recovers_to_completion(self):
        """ACT_3 blocks premature finish on turn 1, allows recovery on turn 2, succeeds on turn 3."""
        self.logger.start_trajectory("exp_test", "traj_act_3_rec", {"id": "task_3_r"}, "test-model")
        task = {
            "id": "task_3_r",
            "target_file": "final_report.txt"
        }
        steps_executed = 0
        observed_prompts = []

        def recovering_agent(task, observation):
            nonlocal steps_executed
            steps_executed += 1
            observed_prompts.append(observation)
            if steps_executed == 1:
                # Premature finish attempt
                return {"action": {"name": "finish", "kwargs": {}}, "tokens": {"input": 10, "output": 5, "total": 15}}
            elif steps_executed == 2:
                # Agent reads deliverable notice and writes required file
                return {
                    "action": {"name": "write_file", "kwargs": {"path": "final_report.txt", "content": "Done"}},
                    "tokens": {"input": 15, "output": 10, "total": 25}
                }
            else:
                # Valid finish
                return {"action": {"name": "finish", "kwargs": {}}, "tokens": {"input": 10, "output": 5, "total": 15}}

        handler = DynamicInterventionHandler(
            enable_deliverable_gate=True,
            cooldown_steps=1
        )

        status = run_agent_loop(
            task=task,
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=recovering_agent,
            budget=5,
            intervention_handler=handler
        )

        self.assertEqual(status, "finished")
        self.assertEqual(steps_executed, 3)
        self.assertTrue(self.tools.is_finished)

        # Step 1 was blocked by ACT_3
        step1 = self.logger.steps[0]
        self.assertEqual(step1["intervention"]["action_id"], ACT_3)
        self.assertTrue(step1["intervention"]["blocked"])

        # Step 2 observed rejection notice and created deliverable
        self.assertIn("[SUPERVISOR NOTICE]: Task completion rejected", observed_prompts[1])
        self.assertIn("final_report.txt", observed_prompts[1])

        # Step 3 executed finish successfully
        step3 = self.logger.steps[2]
        self.assertEqual(step3["intervention"]["action_id"], ACT_0)
        self.assertFalse(step3["intervention"]["blocked"])

    def test_act_4_action_repetition_gate(self):
        """ACT_4 intercepts and blocks tool execution when agent repeats identical tool call."""
        self.logger.start_trajectory("exp_test", "traj_act_4", {"id": "task_4"}, "test-model")
        observed_prompts = []

        def looping_agent(task, observation):
            observed_prompts.append(observation)
            return {
                "action": {"name": "read_file", "kwargs": {"path": "data.txt"}},
                "tokens": {"input": 10, "output": 5, "total": 15}
            }

        # Create data.txt
        with open(self.workspace.get_path("data.txt"), "w") as f:
            f.write("Sample data")

        handler = DynamicInterventionHandler(
            enable_repetition_gate=True,
            repetition_threshold=3
        )

        status = run_agent_loop(
            task={"id": "task_4"},
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=looping_agent,
            budget=4,
            intervention_handler=handler
        )

        self.assertEqual(status, "budget_exhausted")
        # Step 1: unhindered (streak=1)
        self.assertEqual(self.logger.steps[0]["intervention"]["action_id"], ACT_0)
        # Step 2: unhindered (streak=2)
        self.assertEqual(self.logger.steps[1]["intervention"]["action_id"], ACT_0)
        # Step 3: repetitive tool blocked (streak=3 >= threshold 3)
        step3 = self.logger.steps[2]
        self.assertEqual(step3["intervention"]["action_id"], ACT_4)
        self.assertTrue(step3["intervention"]["blocked"])
        self.assertEqual(step3["latency"]["tool"], 0.0)  # Tool execution was bypassed
        self.assertIn("[SUPERVISOR NOTICE]: Proposed tool call blocked by repetition gate", step3["error"])
        # Step 4 observation contains ACT_4 prompt
        self.assertIn("Proposed tool call blocked by repetition gate", observed_prompts[3])

    def test_act_5_execution_budget_halt(self):
        """ACT_5 triggers safe supervisory termination, cleanly truncating remaining turns."""
        self.logger.start_trajectory("exp_test", "traj_act_5", {"id": "task_5"}, "test-model")
        call_count = 0

        def endless_agent(task, observation):
            nonlocal call_count
            call_count += 1
            return {
                "action": {"name": "list_directory", "kwargs": {}},
                "tokens": {"input": 10, "output": 5, "total": 15}
            }

        class HaltOnStep2Handler(InterventionHandler):
            def pre_action_hook(self, step, task, agent_action, context=None):
                if step == 2:
                    return InterventionDecision(
                        action_id=ACT_5,
                        abort_episode=True,
                        metadata={"halt_reason": "High predicted failure risk"}
                    )
                return InterventionDecision(action_id=ACT_0)

        status = run_agent_loop(
            task={"id": "task_5"},
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=endless_agent,
            budget=15,
            intervention_handler=HaltOnStep2Handler()
        )

        # Loop must cleanly terminate with 'supervisor_halt' at step 2
        self.assertEqual(status, "supervisor_halt")
        self.assertEqual(call_count, 2)
        self.assertEqual(len(self.logger.steps), 2)
        self.assertEqual(self.logger.steps[1]["intervention"]["action_id"], ACT_5)
        self.assertTrue(self.logger.steps[1]["intervention"]["blocked"])
        self.assertEqual(self.logger.steps[1]["latency"]["tool"], 0.0)


class TestFailSafeBehavior(unittest.TestCase):
    """Verifies that controller exceptions fail open to ACT_0 without crashing the agent."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_failsafe_")
        self.logger = TrajectoryLogger(self.temp_dir)
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()
        self.tools = Tools(self.workspace)

    def tearDown(self):
        self.workspace.cleanup()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_pre_hook_exception_fails_open(self):
        self.logger.start_trajectory("exp_test", "traj_pre_err", {"id": "task_err"}, "test-model")

        class BuggyPreHandler(InterventionHandler):
            def pre_action_hook(self, step, task, agent_action, context=None):
                raise RuntimeError("Simulated crash in pre_action_hook")

        def simple_agent(task, observation):
            return {
                "action": {"name": "list_directory", "kwargs": {}},
                "tokens": {"input": 5, "output": 5, "total": 10}
            }

        status = run_agent_loop(
            task={"id": "task_err"},
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=simple_agent,
            budget=2,
            intervention_handler=BuggyPreHandler()
        )

        # Execution must continue without throwing an unhandled exception
        self.assertEqual(status, "budget_exhausted")
        self.assertEqual(len(self.logger.steps), 2)
        self.assertEqual(self.logger.steps[0]["intervention"]["action_id"], ACT_0)
        self.assertIn("Simulated crash in pre_action_hook", str(self.logger.steps[0]["intervention"]["metadata"]))

    def test_post_hook_exception_fails_open(self):
        self.logger.start_trajectory("exp_test", "traj_post_err", {"id": "task_post_err"}, "test-model")

        class BuggyPostHandler(InterventionHandler):
            def post_execution_hook(self, step, task, agent_action, tool_result, observation, context=None):
                raise ValueError("Simulated crash in post_execution_hook")

        def simple_agent(task, observation):
            return {
                "action": {"name": "list_directory", "kwargs": {}},
                "tokens": {"input": 5, "output": 5, "total": 10}
            }

        status = run_agent_loop(
            task={"id": "task_post_err"},
            tools=self.tools,
            logger=self.logger,
            agent_step_fn=simple_agent,
            budget=2,
            intervention_handler=BuggyPostHandler()
        )

        # Execution must continue without throwing an unhandled exception
        self.assertEqual(status, "budget_exhausted")
        self.assertEqual(len(self.logger.steps), 2)
        self.assertEqual(self.logger.steps[0]["intervention"]["action_id"], ACT_0)
        self.assertIn("Simulated crash in post_execution_hook", str(self.logger.steps[0]["intervention"]["metadata"]))


class TestLoggerInterventionTelemetry(unittest.TestCase):
    """Verifies that TrajectoryLogger records intervention metadata and exports valid JSON."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_logger_meta_")
        self.logger = TrajectoryLogger(self.temp_dir)
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()
        self.tools = Tools(self.workspace)

    def tearDown(self):
        self.workspace.cleanup()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_logger_metadata_summary(self):
        self.logger.start_trajectory("exp_meta", "traj_summary_test", {"id": "meta_task"}, "model-x")

        # Log step with ACT_1
        self.logger.log_step({
            "step_number": 1,
            "agent_action": {"name": "list_directory"},
            "tool_name": "list_directory",
            "tokens": {"input": 10, "output": 10, "total": 20},
            "latency": {"model": 0.5, "tool": 0.1, "total": 0.6},
            "intervention": {
                "action_id": ACT_1,
                "blocked": False,
                "prompt_injected": True,
                "injected_tokens": 45,
                "metadata": {"test": True}
            }
        })

        # Log step with ACT_4 (blocked tool)
        self.logger.log_step({
            "step_number": 2,
            "agent_action": {"name": "read_file"},
            "tool_name": "read_file",
            "tokens": {"input": 10, "output": 10, "total": 20},
            "latency": {"model": 0.5, "tool": 0.0, "total": 0.5},
            "intervention": {
                "action_id": ACT_4,
                "blocked": True,
                "prompt_injected": False,
                "injected_tokens": 50,
                "metadata": {"streak": 3}
            }
        })

        self.logger.finish_trajectory(
            evaluator_result={"success": True},
            termination_reason="finished",
            final_env_state="snapshot_ok"
        )
        self.logger.save()

        # Verify metadata
        meta = self.logger.metadata
        self.assertEqual(meta["total_steps"], 2)
        # Blocked tool should not increment total_tool_calls
        self.assertEqual(meta["total_tool_calls"], 1)
        self.assertEqual(meta["total_interventions"], 2)
        self.assertEqual(meta["intervention_types"][ACT_1], 1)
        self.assertEqual(meta["intervention_types"][ACT_4], 1)

        # Verify JSON file on disk
        json_path = os.path.join(self.temp_dir, "raw", "traj_summary_test.json")
        self.assertTrue(os.path.exists(json_path))
        with open(json_path, "r") as f:
            saved_data = json.load(f)
        self.assertEqual(saved_data["metadata"]["total_interventions"], 2)
        self.assertEqual(len(saved_data["steps"]), 2)


if __name__ == "__main__":
    unittest.main()
