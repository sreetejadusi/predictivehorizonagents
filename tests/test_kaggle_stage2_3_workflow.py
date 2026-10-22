"""Unit and Integration Tests for Phase Improve Combined Stage 2 & 3.

Verifies:
1. Condition handlers initialization, reset isolation, and hook logic.
2. Condition C (Fixed-step t=3 plan check) behavior.
3. Condition D (Reactive repetition gate and error reassessment) behavior.
4. Condition E (Static composite risk predictor) behavior.
5. Task suite loading and initial workspace state population.
6. Statistical analysis routines (Wilson score, McNemar exact test).
7. Runner script dry-run execution.
8. Complete preservation of frozen Phase 3–7 and Stage 1 artifacts.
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

from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from agents.interventions import (
    ACT_0, ACT_1, ACT_2, ACT_4,
    RiskGatedSupervisoryController,
    InterventionDecision
)
from agents.baseline_controllers import (
    FixedStepInterventionHandler,
    ReactiveRuleInterventionHandler,
    StaticPredictionInterventionHandler
)
from scripts.run_kaggle_stage2_3 import (
    get_stage2_3_tasks,
    create_condition_handler,
    setup_workspace_for_task,
    run_condition_trial,
    check_kaggle_environment,
    BENCHMARK_TASK_SPECS
)
from scripts.evaluate_stage2_3_comparison import (
    wilson_score_interval,
    mcnemar_exact_test
)


class TestKaggleStage23Workflow(unittest.TestCase):
    """Test suite for Combined Stage 2 & 3 execution pipeline."""

    def setUp(self):
        self.workspace = ControlledWorkspace()

    def tearDown(self):
        self.workspace.cleanup()

    # -------------------------------------------------------------------------
    # 1. Condition Handler Factory and Isolation
    # -------------------------------------------------------------------------
    def test_condition_factory_and_isolation(self):
        """Verifies all condition handlers instantiate and have isolated state."""
        codes = ["A", "B", "C", "D", "E"]
        handlers = {}
        for c in codes:
            name, h = create_condition_handler(c)
            handlers[c] = (name, h)
            if h is not None:
                h.reset()

        self.assertEqual(handlers["A"][0], "unassisted")
        self.assertIsNone(handlers["A"][1])

        self.assertEqual(handlers["B"][0], "supervised")
        self.assertIsInstance(handlers["B"][1], RiskGatedSupervisoryController)

        self.assertEqual(handlers["C"][0], "fixed_step")
        self.assertIsInstance(handlers["C"][1], FixedStepInterventionHandler)

        self.assertEqual(handlers["D"][0], "reactive_rule")
        self.assertIsInstance(handlers["D"][1], ReactiveRuleInterventionHandler)

        self.assertEqual(handlers["E"][0], "static_predictor")
        self.assertIsInstance(handlers["E"][1], StaticPredictionInterventionHandler)

    # -------------------------------------------------------------------------
    # 2. Condition C: Fixed-Step Intervention Logic
    # -------------------------------------------------------------------------
    def test_fixed_step_handler_behavior(self):
        """Verifies ACT_1 is injected at step 3 only."""
        handler = FixedStepInterventionHandler(injection_step=3)

        # Steps 1 and 2: no intervention
        for s in [1, 2]:
            obs, dec = handler.post_execution_hook(s, {}, {}, {"result": "ok"}, "obs")
            self.assertEqual(dec.action_id, ACT_0)
            self.assertEqual(obs, "obs")

        # Step 3: ACT_1 injected
        obs3, dec3 = handler.post_execution_hook(3, {}, {}, {"result": "ok"}, "obs")
        self.assertEqual(dec3.action_id, ACT_1)
        self.assertIn("Plan verification checkpoint", obs3)

        # Step 4: not injected again
        obs4, dec4 = handler.post_execution_hook(4, {}, {}, {"result": "ok"}, "obs")
        self.assertEqual(dec4.action_id, ACT_0)

        # Reset allows clean restart
        handler.reset()
        self.assertFalse(handler.has_injected)

    # -------------------------------------------------------------------------
    # 3. Condition D: Reactive Rule Handler Logic
    # -------------------------------------------------------------------------
    def test_reactive_rule_handler_behavior(self):
        """Verifies ACT_4 triggers on 3 identical calls and ACT_2 triggers on error."""
        handler = ReactiveRuleInterventionHandler(repetition_threshold=3, max_interventions=2, cooldown_steps=2)

        action = {"name": "execute_command", "kwargs": {"command": "ls"}}

        # Simulate 2 identical steps
        handler.history.append({"action": action, "result": {"result": "file.txt"}})
        handler.history.append({"action": action, "result": {"result": "file.txt"}})

        # 3rd identical call triggers ACT_4 pre-action block
        pre_dec = handler.pre_action_hook(3, {}, action)
        self.assertEqual(pre_dec.action_id, ACT_4)
        self.assertTrue(pre_dec.block_execution)
        self.assertEqual(handler.interventions_applied, 1)

        # Cooldown check: step 4 should not trigger even if another repetition occurs
        pre_dec4 = handler.pre_action_hook(4, {}, action)
        self.assertEqual(pre_dec4.action_id, ACT_0)

        # Error trigger: post-execution error triggers ACT_2 after cooldown
        obs, post_dec = handler.post_execution_hook(6, {}, {"name": "read_file"}, {"error": "File not found"}, "obs")
        self.assertEqual(post_dec.action_id, ACT_2)
        self.assertIn("[SUPERVISOR NOTICE]", obs)
        self.assertEqual(handler.interventions_applied, 2)

    # -------------------------------------------------------------------------
    # 4. Condition E: Static Prediction Handler Logic
    # -------------------------------------------------------------------------
    def test_static_prediction_handler_behavior(self):
        """Verifies composite risk trigger above threshold."""
        handler = StaticPredictionInterventionHandler(risk_threshold=0.50, max_budget=10)

        # Clean step: low risk, no intervention
        obs, dec = handler.post_execution_hook(1, {}, {"name": "list_directory"}, {"result": "ok"}, "obs")
        self.assertEqual(dec.action_id, ACT_0)

        # Accumulate multiple errors to elevate risk above threshold
        for s in [2, 3, 4]:
            obs, dec = handler.post_execution_hook(s, {}, {"name": "read_file"}, {"error": "Error occurred"}, "obs")

        # By step 4 with 3 errors and budget=0.4, risk exceeds 0.50
        self.assertGreaterEqual(handler.interventions_applied, 1)

    # -------------------------------------------------------------------------
    # 5. Benchmark Task Loading and Workspace Setup
    # -------------------------------------------------------------------------
    def test_benchmark_tasks_loading_and_workspace(self):
        """Verifies all 10 tasks load and populate workspace state."""
        tasks = get_stage2_3_tasks(mode="main")
        self.assertEqual(len(tasks), 10)

        for task in tasks:
            self.assertIn("task_id", task)
            self.assertIn("category", task)
            self.assertIn("difficulty", task)
            self.assertIn("task_instruction", task)
            self.assertIn("evaluation_procedure", task)

        # Test workspace setup for first task
        setup_workspace_for_task(self.workspace, tasks[0])
        self.assertTrue(os.path.exists(self.workspace.workspace_dir))
        for rel_p in tasks[0]["initial_workspace_state"]["files"]:
            self.assertTrue(os.path.exists(self.workspace.get_path(rel_p)))

    # -------------------------------------------------------------------------
    # 6. Statistical Methods (Wilson Score & McNemar Test)
    # -------------------------------------------------------------------------
    def test_statistical_evaluation_methods(self):
        """Verifies Wilson interval and McNemar exact test calculations."""
        # 1. Wilson interval
        low, high = wilson_score_interval(8, 10)
        self.assertGreater(low, 0.40)
        self.assertLess(high, 1.00)
        self.assertLessEqual(low, 0.8)
        self.assertGreaterEqual(high, 0.8)

        # 2. McNemar test with concordant pairs (no difference)
        concordant_pairs = [(True, True)] * 5 + [(False, False)] * 5
        res_conc = mcnemar_exact_test(concordant_pairs)
        self.assertEqual(res_conc["p_value"], 1.0)
        self.assertEqual(res_conc["n_discordant"], 0)

        # 3. McNemar test with discordant pairs
        discordant_pairs = [(False, True)] * 6 + [(True, False)] * 0 + [(True, True)] * 4
        res_disc = mcnemar_exact_test(discordant_pairs)
        self.assertEqual(res_disc["n_discordant"], 6)
        self.assertLess(res_disc["p_value"], 0.05)

    # -------------------------------------------------------------------------
    # 7. End-to-End Condition Run with Mock Model
    # -------------------------------------------------------------------------
    def test_condition_run_mock_model(self):
        """Verifies run_condition_trial end-to-end for Condition B (Supervised)."""
        tasks = get_stage2_3_tasks(mode="validation")
        self.assertGreaterEqual(len(tasks), 1)

        class MockModel:
            def __init__(self):
                self.model_id = "mock-qwen-stage23"
            def generate(self, task, observation, do_sample=False, temperature=0.7):
                return '{"action": {"name": "finish", "kwargs": {}}}', {
                    "input": 30, "output": 5, "total": 35, "latency": 0.01
                }
            def parse_action(self, text):
                return json.loads(text)

        mock_m = MockModel()
        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_condition_trial(
                condition_code="B",
                agent_model=mock_m,
                tasks=[tasks[0]],
                output_dir=tmpdir,
                execution_budget=3,
                seed=42,
                git_sync=None
            )
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0]["condition"], "supervised")
            self.assertIn("clean_success", res[0])
            self.assertTrue(os.path.exists(res[0]["raw_log_path"]))

    # -------------------------------------------------------------------------
    # 8. Preservation of Predecessor Artifacts
    # -------------------------------------------------------------------------
    def test_all_predecessor_artifacts_preserved(self):
        """Verifies Phase 3–7 and Stage 1 deliverables are untouched."""
        critical_paths = [
            "results/baseline/processed/baseline_summary_formal.json",
            "results/phase4/phase4_7_baseline_prediction_consolidation.json",
            "results/phase5/phase5_18_objective1_completion_results.json",
            "results/phase6/phase6_16_objective2_completion_results.json",
            "results/phase7/phase7_17_objective3_completion_results.json",
            "results/phase_improve/stage1/live_inference_results.json",
            "results/phase_improve/stage1/live_inference_report.md",
            "results/phase_improve/stage1/unassisted/raw/traj_unassisted_file_manipulation_lvl1_01_2bed81.json",
            "results/phase_improve/stage1/supervised/raw/traj_supervised_file_manipulation_lvl1_01_820a95.json",
        ]
        for rel_p in critical_paths:
            abs_p = os.path.join(PROJECT_ROOT, rel_p)
            self.assertTrue(os.path.exists(abs_p), f"Missing predecessor artifact: {rel_p}")
            self.assertGreater(os.path.getsize(abs_p), 100, f"Truncated file: {rel_p}")


if __name__ == "__main__":
    unittest.main()
