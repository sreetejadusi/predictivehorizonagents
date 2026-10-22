"""Unit and Integration Tests for Phase Improve Combined Stages 4, 5, and 6.

Verifies:
1. ImprovedSupervisoryController initialization and calibrated default thresholds.
2. Operational horizon lookahead calculation H_op(s_t).
3. Consecutive error streak circuit breaker triggering ACT_2.
4. Dedicated JSON parse error diagnostic prompt injection.
5. Deliverable checking expansion:
   - Detecting missing files required by non-file_exists rules (e.g. json_equals).
   - Detecting unmodified target scripts (when script_fixed or files_modified is expected).
6. Stage 4-6 task loading and condition factory functions.
7. Dry-run execution of run_kaggle_stage4_6.py with mock models.
"""

import json
import os
import shutil
import sys
import tempfile
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from agents.interventions import (
    ACT_0, ACT_1, ACT_2, ACT_3, ACT_4, ACT_5,
    RiskGatedSupervisoryController,
    ImprovedSupervisoryController,
    check_task_deliverables,
    CALIBRATED_TAU_IMMINENT_M2,
    CALIBRATED_TAU_REASSESS_B8,
    CALIBRATED_TAU_PLAN_B8,
    CALIBRATED_TAU_HALT_B8
)
from scripts.run_kaggle_stage4_6 import (
    get_stage4_6_tasks,
    create_condition_handler,
    setup_workspace_for_task,
    run_condition_trial,
    check_kaggle_environment,
    BENCHMARK_TASK_SPECS
)


class MockAgentModel:
    """Mock agent model providing predictable tool calls for fast local unit testing."""
    def __init__(self, model_id: str = "mock-qwen-7b"):
        self.model_id = model_id
    def generate(self, task, observation, do_sample=False, temperature=0.7):
        return '{"action": {"name": "finish", "kwargs": {}}}', {
            "input": 50, "output": 10, "total": 60, "latency": 0.005
        }
    def parse_action(self, text):
        return json.loads(text)


class TestImprovedSupervisoryController(unittest.TestCase):
    """Verifies the ImprovedSupervisoryController policy rules and mechanisms."""

    def setUp(self):
        self.workspace = ControlledWorkspace()
        self.workspace.initialize()

    def tearDown(self):
        self.workspace.cleanup()

    def test_01_initialization_and_calibrated_thresholds(self):
        """Verifies default parameters match empirical calibration findings."""
        ctrl = ImprovedSupervisoryController()
        self.assertEqual(ctrl.tau_immin, CALIBRATED_TAU_IMMINENT_M2)
        self.assertEqual(ctrl.tau_reassess, CALIBRATED_TAU_REASSESS_B8)
        self.assertEqual(ctrl.tau_plan, CALIBRATED_TAU_PLAN_B8)
        self.assertEqual(ctrl.tau_halt, CALIBRATED_TAU_HALT_B8)
        self.assertEqual(ctrl.consec_errors_gate, 2)
        self.assertEqual(ctrl.max_interventions, 2)

    def test_02_operational_horizon_computation(self):
        """Verifies H_op(s_t) formula under varying risk levels and steps."""
        ctrl = ImprovedSupervisoryController(max_budget=15)

        # Step 5, low risk (0.10) -> (1 - 0.10) * 10 = 9
        h1 = ctrl.compute_operational_horizon(step=5, p_terminal=0.10)
        self.assertEqual(h1, 9)

        # Step 5, moderate risk (0.50) -> (1 - 0.50) * 10 = 5
        h2 = ctrl.compute_operational_horizon(step=5, p_terminal=0.50)
        self.assertEqual(h2, 5)

        # Step 12, elevated risk (0.70) -> (1 - 0.70) * 3 = floor(0.9) = 0
        h3 = ctrl.compute_operational_horizon(step=12, p_terminal=0.70)
        self.assertEqual(h3, 0)

        # Budget exhausted (step 15) -> 0
        h4 = ctrl.compute_operational_horizon(step=15, p_terminal=0.0)
        self.assertEqual(h4, 0)

    def test_03_consecutive_error_streak_triggers_act2(self):
        """Verifies that consecutive tool errors trigger ACT_2 via circuit breaker."""
        # Set tau_reassess high (0.80) so single errors do not trigger Rule 4
        ctrl = ImprovedSupervisoryController(tau_reassess=0.80, consec_errors_gate=2)
        task = {"task_id": "test_debug", "target_file": "none"}

        # Step 1 error: consec_errors = 1 (p_term < 0.80 -> ACT_0)
        obs1, dec1 = ctrl.post_execution_hook(
            step=1,
            task=task,
            agent_action={"name": "execute_command", "kwargs": {"command": "bad1"}},
            tool_result={"error": "Command not found", "success": False},
            observation="error: not found"
        )
        self.assertEqual(dec1.action_id, ACT_0)

        # Step 2 error: consec_errors = 2 -> circuit breaker fires ACT_2
        obs2, dec2 = ctrl.post_execution_hook(
            step=2,
            task=task,
            agent_action={"name": "execute_command", "kwargs": {"command": "bad2"}},
            tool_result={"error": "Syntax error", "success": False},
            observation="error: syntax"
        )
        self.assertEqual(dec2.action_id, ACT_2)
        self.assertIn("[SUPERVISOR NOTICE]", obs2)
        self.assertEqual(ctrl.interventions_applied, 1)

    def test_04_json_parse_error_guidance_prompt(self):
        """Verifies dedicated parse error prompt when parse_error occurs."""
        ctrl = ImprovedSupervisoryController()
        task = {"task_id": "test_json", "target_file": "none"}

        # First failure with parse_error
        obs, dec = ctrl.post_execution_hook(
            step=1,
            task=task,
            agent_action={"name": "parse_error", "kwargs": {"error": "JSON error"}},
            tool_result={"error": "Failed to parse JSON string", "success": False},
            observation="parse failure"
        )
        self.assertEqual(dec.action_id, ACT_2)
        self.assertIn("JSON parsing error", obs)
        self.assertIn("avoid nesting", obs.lower())

    def test_05_deliverable_checking_on_json_equals_rule(self):
        """Verifies deliverable gate checks rules like json_equals."""
        task = {
            "task_id": "data_proc_test",
            "evaluation_procedure": {
                "rules": [
                    {"type": "json_equals", "path": "reorder.json", "expected": []}
                ]
            }
        }
        # File does not exist initially
        all_exist, missing = check_task_deliverables(task, self.workspace)
        self.assertFalse(all_exist)
        self.assertIn("reorder.json", missing)

        # Create file
        with open(self.workspace.get_path("reorder.json"), "w") as f:
            f.write("[]")

        all_exist, missing = check_task_deliverables(task, self.workspace)
        self.assertTrue(all_exist)
        self.assertEqual(missing, [])

    def test_06_unmodified_target_script_detection(self):
        """Verifies deliverable gate blocks finish if target script is unmodified."""
        task = {
            "task_id": "debug_test",
            "initial_workspace_state": {
                "files": {
                    "counter.py": "s = 'broken code'\n"
                }
            },
            "expected_final_state": {
                "script_fixed": True
            }
        }
        # Populate workspace with initial broken code
        with open(self.workspace.get_path("counter.py"), "w") as f:
            f.write("s = 'broken code'\n")

        # Calling deliverable check while code is untouched -> detects unmodified
        all_exist, missing = check_task_deliverables(task, self.workspace)
        self.assertFalse(all_exist)
        self.assertTrue(any("counter.py" in m and "unmodified" in m for m in missing))

        # Now simulate agent modifying the file
        with open(self.workspace.get_path("counter.py"), "w") as f:
            f.write("s = 'fixed code'\n")

        all_exist, missing = check_task_deliverables(task, self.workspace)
        self.assertTrue(all_exist)
        self.assertEqual(missing, [])


class TestKaggleStage46Harness(unittest.TestCase):
    """Verifies the runner harness and environment utilities."""

    def test_01_check_kaggle_environment(self):
        env = check_kaggle_environment()
        self.assertIn("platform", env)
        self.assertIn("cuda_available", env)
        self.assertIn("is_kaggle", env)

    def test_02_load_benchmark_tasks(self):
        tasks = get_stage4_6_tasks(mode="main")
        self.assertEqual(len(tasks), 10)
        task_ids = [t["task_id"] for t in tasks]
        self.assertIn("file_manipulation_lvl1_01", task_ids)
        self.assertIn("composite_lvl2_01", task_ids)

    def test_03_create_condition_handlers(self):
        h_unassisted = create_condition_handler("unassisted")
        self.assertIsNone(h_unassisted)

        h_orig = create_condition_handler("supervised_original")
        self.assertIsInstance(h_orig, RiskGatedSupervisoryController)

        h_imp = create_condition_handler("supervised_improved")
        self.assertIsInstance(h_imp, ImprovedSupervisoryController)

    def test_04_dry_run_trial_execution(self):
        """Executes a single task in a temporary directory using MockAgentModel."""
        tmp_dir = tempfile.mkdtemp(prefix="test_stage4_6_")
        try:
            tasks = get_stage4_6_tasks(mode="validation")
            task = tasks[0]
            mock_model = MockAgentModel(model_id="mock-qwen-7b")

            result = run_condition_trial(
                condition="supervised_improved",
                task=task,
                agent_model=mock_model,
                output_dir=tmp_dir,
                step_budget=2,
                seed=42,
                reuse_stage23=False
            )
            self.assertEqual(result["condition"], "supervised_improved")
            self.assertIn(result["termination_reason"], ["finished", "budget_exhausted"])
            self.assertTrue(os.path.exists(result["raw_log_path"]))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
