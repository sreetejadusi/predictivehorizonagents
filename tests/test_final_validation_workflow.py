"""Unit tests for Phase Improve Final Validation Sprint workflow and statistical tools."""

import json
import os
import shutil
import tempfile
import unittest

from scripts.run_kaggle_final_validation import (
    FINAL_BENCHMARK_TASK_SPECS,
    get_final_validation_tasks,
    run_single_matched_trial,
    setup_workspace_for_task
)
from scripts.evaluate_final_validation import (
    wilson_score_interval,
    exact_mcnemar_test,
    paired_wilcoxon_signed_rank,
    evaluate_final_results
)
from environments.workspace import ControlledWorkspace
from evaluation.evaluator import Evaluator
from experiments.model_bridge import MockAgentModel


class TestFinalValidationSuite(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_benchmark_task_suite_integrity(self):
        """Validates all 12 benchmark tasks exist and meet specification criteria."""
        tasks = get_final_validation_tasks(mode="main")
        self.assertEqual(len(tasks), 12, "Should load exactly 12 benchmark tasks")

        categories = set(t["category"] for t in tasks)
        expected_categories = {
            "api_workflows",
            "file_manipulation",
            "data_processing",
            "programming_debugging",
            "composite",
            "multi_step_analysis"
        }
        self.assertEqual(categories, expected_categories, "Must cover all 6 operational categories")

        evaluator = Evaluator()
        for t in tasks:
            self.assertIn(t["difficulty"], [1, 2], f"Task {t['task_id']} must have difficulty 1 or 2")
            ws = ControlledWorkspace()
            setup_workspace_for_task(ws, t)
            res = evaluator.evaluate(t, ws)
            self.assertFalse(res["success"], f"Task {t['task_id']} must fail on initial clean workspace")
            ws.cleanup()

    def test_exact_mcnemar_calculation(self):
        """Verifies exact two-sided McNemar binomial probability calculation."""
        # Case 1: Identical outcomes
        p, stat, _ = exact_mcnemar_test(0, 0)
        self.assertEqual(p, 1.0)

        # Case 2: Symmetrical discordant pairs
        p, stat, _ = exact_mcnemar_test(5, 5)
        self.assertAlmostEqual(p, 1.0, places=4)

        # Case 3: Completely one-sided discordant pairs (10 vs 0)
        # sum for k=0 is (1/2)^10 * 2 = 2 / 1024 = 0.001953125
        p, stat, _ = exact_mcnemar_test(10, 0)
        self.assertAlmostEqual(p, 0.001953125, places=6)

    def test_wilson_score_interval(self):
        """Verifies Wilson 95% confidence interval boundaries."""
        lower, upper = wilson_score_interval(18, 36)  # 50%
        self.assertAlmostEqual(lower, 34.47, places=2)
        self.assertAlmostEqual(upper, 65.53, places=2)

    def test_end_to_end_trial_and_evaluation(self):
        """Tests trial execution with MockAgentModel and subsequent report generation."""
        tasks = get_final_validation_tasks(mode="validation")  # 2 tasks
        mock_model = MockAgentModel(model_id="mock-qwen-7b")

        # Run 2 tasks across 2 conditions
        for cond in ["unassisted", "supervised_improved"]:
            for t in tasks:
                res = run_single_matched_trial(
                    condition=cond,
                    task=t,
                    seed=42,
                    agent_model=mock_model,
                    output_dir=self.temp_dir,
                    step_budget=5,
                    git_sync=None,
                    force_rerun=False
                )
                self.assertIn("clean_success", res)
                self.assertIn("trajectory_id", res)
                self.assertTrue(os.path.exists(res["raw_log_path"]))

        # Run evaluation artifact generation
        eval_data = evaluate_final_results(self.temp_dir)
        self.assertIn("condition_metrics", eval_data)
        self.assertIn("statistical_comparisons", eval_data)

        # Verify output files exist
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "final_validation_evaluation.json")))
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "final_evaluation_report.md")))
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "table_main_results.tex")))


if __name__ == "__main__":
    unittest.main()
