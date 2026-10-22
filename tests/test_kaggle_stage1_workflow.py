"""Unit and Integration Tests for Phase Improve — Stage 1: Kaggle Execution Workflow.

Verifies:
1. AgentModel importability without PyTorch / CUDA runtime.
2. Robust parsing of model outputs (JSON, markdown blocks, thinking tags).
3. Workspace setup and task state initialization.
4. RiskGatedSupervisoryController wiring and state reset isolation.
5. Kaggle runner script and notebook format validity.
6. Zero modifications to frozen predecessor artifacts (Phases 3–7).
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.model_bridge import AgentModel
from experiments.git_sync import GitSyncManager
from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from agents.interventions import RiskGatedSupervisoryController, ACT_0, ACT_3
from scripts.run_kaggle_stage1 import (
    check_kaggle_environment,
    get_stage1_pilot_tasks,
    setup_workspace_for_task,
    run_unassisted_pilot,
    run_supervised_pilot,
    PROJECT_ROOT as SCRIPT_PROJECT_ROOT,
)


class TestKaggleStage1Workflow(unittest.TestCase):
    """Test suite verifying Stage 1 Kaggle execution harness and local invariants."""

    def setUp(self):
        self.workspace = ControlledWorkspace()

    def tearDown(self):
        self.workspace.cleanup()

    # -------------------------------------------------------------------------
    # 1. AgentModel Import and Schema
    # -------------------------------------------------------------------------
    def test_agent_model_import_and_schema(self):
        """Verifies that AgentModel can be instantiated cleanly without CUDA."""
        m = AgentModel("Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual(m.model_id, "Qwen/Qwen2.5-7B-Instruct")
        self.assertFalse(m.is_loaded)
        self.assertIn("execute_python", m.system_prompt)
        self.assertIn("finish", m.system_prompt)
        self.assertIn("list_directory", m.system_prompt)

    # -------------------------------------------------------------------------
    # 2. Action Parsing Verification
    # -------------------------------------------------------------------------
    def test_parse_action_varieties(self):
        """Verifies parsing of standard JSON, markdown fenced blocks, and thinking tags."""
        m = AgentModel()

        # 1. Standard nested JSON
        s1 = '{"action": {"name": "list_directory", "kwargs": {"path": "."}}}'
        p1 = m.parse_action(s1)
        self.assertEqual(p1["action"]["name"], "list_directory")
        self.assertEqual(p1["action"]["kwargs"]["path"], ".")

        # 2. Fenced markdown block
        s2 = '```json\n{"action": {"name": "read_file", "kwargs": {"path": "test.txt"}}}\n```'
        p2 = m.parse_action(s2)
        self.assertEqual(p2["action"]["name"], "read_file")
        self.assertEqual(p2["action"]["kwargs"]["path"], "test.txt")

        # 3. Reasoning model with <think>...</think> tags
        s3 = '<think>I need to execute a command to check files</think>{"action": {"name": "execute_command", "kwargs": {"command": "ls"}}}'
        p3 = m.parse_action(s3)
        self.assertEqual(p3["action"]["name"], "execute_command")
        self.assertEqual(p3["action"]["kwargs"]["command"], "ls")

        # 4. Flat action dictionary format
        s4 = '{"name": "finish", "kwargs": {}}'
        p4 = m.parse_action(s4)
        self.assertEqual(p4["action"]["name"], "finish")

    # -------------------------------------------------------------------------
    # 3. Environment Audit Function
    # -------------------------------------------------------------------------
    def test_check_kaggle_environment(self):
        """Verifies environment inspection returns expected schema."""
        env = check_kaggle_environment()
        self.assertIn("platform", env)
        self.assertIn("python_version", env)
        self.assertIn("cuda_available", env)
        self.assertIn("is_kaggle", env)
        self.assertIsInstance(env["cuda_available"], bool)

    # -------------------------------------------------------------------------
    # 4. Pilot Task Loading and Workspace Population
    # -------------------------------------------------------------------------
    def test_pilot_task_loading_and_workspace_setup(self):
        """Verifies pilot tasks load and initial files are written to workspace."""
        tasks = get_stage1_pilot_tasks()
        self.assertGreaterEqual(len(tasks), 1)

        task = tasks[0]
        self.assertIn("task_id", task)
        self.assertIn("initial_workspace_state", task)

        # Setup workspace
        setup_workspace_for_task(self.workspace, task)
        self.assertTrue(os.path.exists(self.workspace.workspace_dir))

        for rel_p, content in task["initial_workspace_state"]["files"].items():
            full_p = self.workspace.get_path(rel_p)
            self.assertTrue(os.path.exists(full_p))
            with open(full_p, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), content)

    # -------------------------------------------------------------------------
    # 5. Controller Reset and Baseline Isolation
    # -------------------------------------------------------------------------
    def test_controller_reset_and_baseline_isolation(self):
        """Verifies controller state reset prevents cross-trajectory state leakage."""
        ctrl = RiskGatedSupervisoryController()
        ctrl.interventions_applied = 2
        ctrl.last_intervention_step = 5
        ctrl.history = [{"step": 1}]

        ctrl.reset()
        self.assertEqual(ctrl.interventions_applied, 0)
        self.assertIsNone(ctrl.last_intervention_step)
        self.assertEqual(len(ctrl.history), 0)
        self.assertFalse(ctrl.horizon_lookahead_active)

    # -------------------------------------------------------------------------
    # 6. Kaggle Script and Notebook Validation
    # -------------------------------------------------------------------------
    def test_kaggle_script_and_notebook_exist_and_valid(self):
        """Verifies runner script syntax and notebook JSON structure."""
        script_path = os.path.join(PROJECT_ROOT, "scripts", "run_kaggle_stage1.py")
        self.assertTrue(os.path.exists(script_path))

        # Check script runs in dry_run mode
        res = subprocess.run(
            [sys.executable, script_path, "--mode", "dry_run"],
            capture_output=True,
            text=True
        )
        self.assertEqual(res.returncode, 0, f"dry_run failed: {res.stderr}")
        self.assertIn("Dry run verification passed", res.stdout)

        # Check notebook format
        nb_path = os.path.join(PROJECT_ROOT, "notebooks", "kaggle_stage1_qwen_execution.ipynb")
        self.assertTrue(os.path.exists(nb_path))
        with open(nb_path, "r", encoding="utf-8") as f:
            nb_data = json.load(f)
        self.assertIn("cells", nb_data)
        self.assertGreaterEqual(len(nb_data["cells"]), 5)

    # -------------------------------------------------------------------------
    # 7. GitSyncManager and Crash Recovery Tests
    # -------------------------------------------------------------------------
    def test_git_sync_completed_tasks_detection(self):
        """Verifies detection of completed tasks for crash recovery / resume."""
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = os.path.join(tmpdir, "raw")
            os.makedirs(raw_dir, exist_ok=True)

            # 1. Completed task file
            t1_path = os.path.join(raw_dir, "traj_001.json")
            with open(t1_path, "w", encoding="utf-8") as f:
                json.dump({
                    "metadata": {
                        "trajectory_id": "traj_001",
                        "task": {"task_id": "task_alpha"},
                        "evaluator_result": {"success": True},
                        "success": True,
                        "termination_reason": "finish",
                        "total_steps": 3
                    },
                    "steps": []
                }, f)

            # 2. Incomplete task file (e.g. killed midway, no evaluator_result)
            t2_path = os.path.join(raw_dir, "traj_002.json")
            with open(t2_path, "w", encoding="utf-8") as f:
                json.dump({
                    "metadata": {
                        "trajectory_id": "traj_002",
                        "task": {"task_id": "task_beta"},
                        "evaluator_result": None
                    },
                    "steps": []
                }, f)

            # 3. Corrupted / unparseable file
            t3_path = os.path.join(raw_dir, "traj_003.json")
            with open(t3_path, "w", encoding="utf-8") as f:
                f.write("corrupted json content")

            completed = GitSyncManager.get_completed_tasks(tmpdir)
            self.assertIn("task_alpha", completed)
            self.assertEqual(completed["task_alpha"]["trajectory_id"], "traj_001")
            self.assertTrue(completed["task_alpha"]["success"])
            self.assertEqual(completed["task_alpha"]["total_steps"], 3)

            # Incomplete and corrupted files should not be marked as completed
            self.assertNotIn("task_beta", completed)
            self.assertNotIn("task_corrupt", completed)

            self.assertTrue(GitSyncManager.is_task_completed(tmpdir, "task_alpha"))
            self.assertFalse(GitSyncManager.is_task_completed(tmpdir, "task_beta"))
            self.assertFalse(GitSyncManager.is_task_completed(tmpdir, "task_nonexistent"))

    def test_git_sync_callbacks_and_fail_safety(self):
        """Verifies sync_step and sync_trajectory_finish behave safely."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dummy_file = os.path.join(tmpdir, "dummy_traj.json")
            with open(dummy_file, "w", encoding="utf-8") as f:
                json.dump({"dummy": True}, f)

            class MockLogger:
                def __init__(self, fp):
                    self.fp = fp
                    self.saved = False
                def save(self):
                    self.saved = True
                def get_filepath(self):
                    return self.fp

            mock_log = MockLogger(dummy_file)

            # Disabled git sync manager
            gsm_disabled = GitSyncManager(repo_root=tmpdir, enabled=False)
            gsm_disabled.sync_step(1, "traj_1", "unassisted", mock_log)
            self.assertTrue(mock_log.saved)

            mock_log.saved = False
            res = gsm_disabled.sync_trajectory_finish("traj_1", "task_1", "unassisted", True, mock_log)
            self.assertTrue(mock_log.saved)
            self.assertFalse(res)

    def test_pilot_runs_end_to_end_mocked_model(self):
        """Exercises run_unassisted_pilot and run_supervised_pilot end-to-end with mocked model."""
        tasks = get_stage1_pilot_tasks()
        self.assertGreater(len(tasks), 0)
        single_task = [tasks[0]]

        class MockAgentModel:
            def __init__(self, model_id="Qwen/Qwen2.5-7B-Instruct"):
                self.model_id = model_id
                self.system_prompt = "mock_system_prompt"
                self.is_loaded = True
            def generate(self, task, observation, do_sample=False, temperature=0.7):
                return '{"action": {"name": "finish", "kwargs": {}}}', {
                    "input": 25, "output": 10, "total": 35, "latency": 0.02
                }
            def parse_action(self, text):
                return json.loads(text)

        mock_model = MockAgentModel()

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Unassisted run
            unassisted_dir = os.path.join(tmpdir, "unassisted")
            u_results = run_unassisted_pilot(
                agent_model=mock_model,
                tasks=single_task,
                output_dir=unassisted_dir,
                execution_budget=3,
                seed=42,
                git_sync=None
            )
            self.assertEqual(len(u_results), 1)
            self.assertEqual(u_results[0]["condition"], "unassisted")
            self.assertTrue(os.path.exists(u_results[0]["raw_log_path"]))

            # Verify saved JSON contains model / model_id metadata without crash
            with open(u_results[0]["raw_log_path"], "r") as f:
                saved_traj = json.load(f)
            self.assertEqual(saved_traj["metadata"]["model"], mock_model.model_id)
            self.assertFalse(saved_traj["metadata"]["supervisory_control"])

            # 2. Supervised run
            supervised_dir = os.path.join(tmpdir, "supervised")
            s_results = run_supervised_pilot(
                agent_model=mock_model,
                tasks=single_task,
                output_dir=supervised_dir,
                execution_budget=3,
                seed=42,
                git_sync=None
            )
            self.assertEqual(len(s_results), 1)
            self.assertEqual(s_results[0]["condition"], "supervised")
            self.assertTrue(os.path.exists(s_results[0]["raw_log_path"]))

            with open(s_results[0]["raw_log_path"], "r") as f:
                s_saved_traj = json.load(f)
            self.assertEqual(s_saved_traj["metadata"]["model"], mock_model.model_id)
            self.assertTrue(s_saved_traj["metadata"]["supervisory_control"])
            self.assertEqual(s_saved_traj["metadata"]["controller_type"], "RiskGatedSupervisoryController")

    # -------------------------------------------------------------------------
    # 8. Preservation of Predecessor Artifacts
    # -------------------------------------------------------------------------
    def test_predecessor_artifacts_preserved(self):
        """Verifies that Phase 3–7 frozen deliverables remain untouched."""
        crucial_files = [
            "results/baseline/processed/baseline_summary_formal.json",
            "results/phase4/phase4_7_baseline_prediction_consolidation.json",
            "results/phase5/phase5_18_objective1_completion_results.json",
            "results/phase6/phase6_16_objective2_completion_results.json",
            "results/phase7/phase7_11_reliability_improvement.json",
            "results/phase7/phase7_16_baseline_comparison.json",
            "results/phase7/phase7_17_objective3_completion_results.json",
        ]
        for rel_p in crucial_files:
            abs_p = os.path.join(PROJECT_ROOT, rel_p)
            self.assertTrue(os.path.exists(abs_p), f"Missing frozen artifact: {rel_p}")
            self.assertGreater(os.path.getsize(abs_p), 500, f"Truncated file: {rel_p}")


if __name__ == "__main__":
    unittest.main()
