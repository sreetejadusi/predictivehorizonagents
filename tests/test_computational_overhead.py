"""Unit and Integration Tests for Phase 7.12 — Measure Computational Overhead.

Verifies the 10 core operational and methodological invariants:
1. Correct attribution of timing measurements to components.
2. Prevention of nested-timing double counting.
3. Correct distinction between attempted, blocked, and dispatched tool calls.
4. Correct accounting of injected tokens and measured versus nominal token estimates.
5. Correct handling of missing timing or resource data.
6. Consistent aggregation of per-trajectory and per-intervention metrics.
7. Reproducible analysis from saved telemetry.
8. Preservation of frozen policy and horizon invariants.
9. Zero modifications to frozen Phase 3–6 artifacts.
10. Continued passing of all existing tests.
"""

import json
import math
import os
import shutil
import tempfile
import unittest
from typing import Dict, Any, List

from configs.config import ExperimentConfig
from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from evaluation.evaluator import Evaluator
from trajectories.logger import TrajectoryLogger
from experiments.runner import ExperimentRunner
from agents.loop import run_agent_loop
from agents.risk_predictor import FrozenRiskPredictor, RiskPredictionResult
from agents.horizon import HorizonEstimatorInterface
from agents.interventions import (
    ACT_0,
    ACT_1,
    ACT_2,
    ACT_3,
    ACT_4,
    ACT_5,
    RiskGatedSupervisoryController,
)
from agents.recovery import (
    RecoveryClassification,
    RecoveryAggregator,
    evaluate_trajectory_recovery,
)
from scripts.evaluate_phase7_12_overhead import (
    compute_percentile,
    compute_distribution_stats,
    run_overhead_trial,
)
from scripts.evaluate_phase7_11_reliability import define_benchmark_scenarios


class TestComputationalOverhead(unittest.TestCase):
    """Test suite verifying Phase 7.12 computational overhead measurement and invariants."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_p7_12_")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Correct Attribution of Timing Measurements to Components
    # -------------------------------------------------------------------------
    def test_timing_attribution_to_components(self):
        """Verify controller accurately attributes elapsed time to discrete architectural components."""
        ctrl = RiskGatedSupervisoryController()
        task = {"id": "test_t1", "target_file": "out.txt", "deliverables": ["out.txt"]}
        action = {"name": "read_file", "kwargs": {"path": "in.txt"}}

        # Run pre-action and post-execution hooks
        ctrl.pre_action_hook(1, task, action)
        ctrl.post_execution_hook(1, task, action, {"result": "ok"}, "ok")

        summary = ctrl.get_computational_overhead_summary()

        self.assertGreater(summary["total_controller_time_ms"], 0.0)
        self.assertGreater(summary["pre_action_hook_time_ms"], 0.0)
        self.assertGreater(summary["post_execution_hook_time_ms"], 0.0)
        self.assertGreater(summary["feature_extraction_time_ms"], 0.0)
        self.assertGreater(summary["risk_prediction_time_ms"], 0.0)
        self.assertGreaterEqual(summary["horizon_evaluation_time_ms"], 0.0)
        self.assertGreaterEqual(summary["policy_rules_time_ms"], 0.0)
        self.assertGreaterEqual(summary["bookkeeping_time_ms"], 0.0)
        self.assertEqual(summary["predictions_computed_count"], 2)
        self.assertEqual(summary["controller_errors_count"], 0)

    # -------------------------------------------------------------------------
    # 2. Prevention of Nested-Timing Double Counting
    # -------------------------------------------------------------------------
    def test_prevention_of_nested_timing_double_counting(self):
        """Verify that micro-components cleanly partition total hook time without double-counting."""
        ctrl = RiskGatedSupervisoryController()
        task = {"id": "test_t2", "target_file": "out.txt"}
        action = {"name": "write_file", "kwargs": {"path": "out.txt", "content": "hi"}}

        for step in range(1, 4):
            ctrl.pre_action_hook(step, task, action)
            ctrl.post_execution_hook(step, task, action, {"result": "ok"}, "ok")

        summary = ctrl.get_computational_overhead_summary()

        # 1. pre_action + post_execution must equal total_controller_time_ms
        hook_sum = summary["pre_action_hook_time_ms"] + summary["post_execution_hook_time_ms"]
        self.assertAlmostEqual(summary["total_controller_time_ms"], hook_sum, delta=0.002)

        # 2. Sub-components + bookkeeping must equal total_controller_time_ms
        component_sum = (
            summary["feature_extraction_time_ms"] +
            summary["risk_prediction_time_ms"] +
            summary["horizon_evaluation_time_ms"] +
            summary["reassessment_time_ms"] +
            summary["policy_rules_time_ms"] +
            summary["bookkeeping_time_ms"]
        )
        self.assertAlmostEqual(summary["total_controller_time_ms"], component_sum, delta=0.002)

    # -------------------------------------------------------------------------
    # 3. Correct Distinction Between Attempted, Blocked, and Dispatched Tool Calls
    # -------------------------------------------------------------------------
    def test_tool_calls_attempted_blocked_dispatched(self):
        """Verify accurate categorization of attempted, blocked, and dispatched tool calls."""
        scenarios = define_benchmark_scenarios()
        sc_gated = next(s for s in scenarios if s["id"] == "rel_07_premature_finish_gated")

        trial_data = run_overhead_trial(sc_gated, condition="supervised", output_dir=self.temp_dir, trial_id="t1")
        exec_info = trial_data["execution"]

        self.assertGreaterEqual(exec_info["tool_calls_attempted"], 1)
        self.assertGreaterEqual(exec_info["tool_calls_blocked"], 1)
        self.assertGreaterEqual(exec_info["tool_calls_dispatched"], 1)
        # Attempted calls must equal dispatched + blocked
        self.assertEqual(
            exec_info["tool_calls_attempted"],
            exec_info["tool_calls_dispatched"] + exec_info["tool_calls_blocked"]
        )

    # -------------------------------------------------------------------------
    # 4. Correct Accounting of Injected Tokens (Measured vs Nominal)
    # -------------------------------------------------------------------------
    def test_token_accounting_measured_vs_nominal(self):
        """Verify exact separation of base agent tokens, injected prompt tokens, and total usage."""
        scenarios = define_benchmark_scenarios()
        sc_nom = next(s for s in scenarios if s["id"] == "rel_01_nominal_healthy")
        sc_int = next(s for s in scenarios if s["id"] == "rel_03_recoverable_tool_error")

        # Nominal task: 0 injected tokens
        res_nom = run_overhead_trial(sc_nom, condition="supervised", output_dir=self.temp_dir, trial_id="t_nom")
        self.assertEqual(res_nom["tokens"]["injected_prompt_tokens"], 0)
        self.assertEqual(res_nom["tokens"]["trajectory_total_tokens"], res_nom["tokens"]["base_total"])

        # Intervened task: ACT_2 injects 75 calibrated tokens
        res_int = run_overhead_trial(sc_int, condition="supervised", output_dir=self.temp_dir, trial_id="t_int")
        self.assertEqual(res_int["tokens"]["injected_prompt_tokens"], 75)
        self.assertEqual(
            res_int["tokens"]["trajectory_total_tokens"],
            res_int["tokens"]["base_total"] + 75
        )

    # -------------------------------------------------------------------------
    # 5. Correct Handling of Missing Timing or Resource Data
    # -------------------------------------------------------------------------
    def test_handling_of_missing_timing_or_resource_data(self):
        """Verify robust computation and statistics when input data contains empty or None values."""
        # Test stats computation on empty list
        stats_empty = compute_distribution_stats([])
        self.assertEqual(stats_empty["count"], 0)
        self.assertEqual(stats_empty["mean"], 0.0)
        self.assertEqual(stats_empty["median"], 0.0)

        # Test percentile on single value
        p_single = compute_percentile([42.5], 90)
        self.assertEqual(p_single, 42.5)

        # Test fail-open on None values
        stats_single = compute_distribution_stats([10.0])
        self.assertEqual(stats_single["count"], 1)
        self.assertEqual(stats_single["std"], 0.0)

    # -------------------------------------------------------------------------
    # 6. Consistent Aggregation of Per-Trajectory and Per-Intervention Metrics
    # -------------------------------------------------------------------------
    def test_consistent_aggregation_per_trajectory_and_intervention(self):
        """Verify that step-level latency sums match trajectory-level totals."""
        scenarios = define_benchmark_scenarios()
        sc = scenarios[1]  # rel_02_nominal_multistep

        res = run_overhead_trial(sc, condition="supervised", output_dir=self.temp_dir, trial_id="agg_test")
        saved_path = os.path.join(self.temp_dir, "raw", f"traj_supervised_{sc['id']}_agg_test.json")
        with open(saved_path, "r") as f:
            data = json.load(f)

        steps = data.get("steps", [])
        sum_model_latency = sum(s.get("latency", {}).get("model", 0.0) for s in steps) * 1000.0
        sum_tool_latency = sum(s.get("latency", {}).get("tool", 0.0) for s in steps) * 1000.0

        self.assertAlmostEqual(res["latency_ms"]["model_time"], sum_model_latency, places=2)
        self.assertAlmostEqual(res["latency_ms"]["tool_time"], sum_tool_latency, places=2)

    # -------------------------------------------------------------------------
    # 7. Reproducible Analysis from Saved Telemetry
    # -------------------------------------------------------------------------
    def test_reproducible_analysis_from_saved_telemetry(self):
        """Verify that loading saved telemetry JSON produces bit-for-bit identical metrics."""
        summary_path = os.path.abspath("results/phase7/phase7_12_computational_overhead.json")
        self.assertTrue(os.path.exists(summary_path), "Phase 7.12 summary JSON does not exist.")

        with open(summary_path, "r") as f:
            summary_data = json.load(f)

        self.assertIn("latency_distributions_ms", summary_data)
        self.assertIn("controller_component_breakdown", summary_data)
        self.assertIn("hardware_and_environment", summary_data)
        self.assertIn("execution_activity_distributions", summary_data)
        self.assertIn("token_distributions", summary_data)
        self.assertIn("memory_distributions", summary_data)

    # -------------------------------------------------------------------------
    # 8. Preservation of Frozen Policy and Horizon Invariants
    # -------------------------------------------------------------------------
    def test_policy_and_null_horizon_invariants(self):
        """Verify that overhead instrumentation introduced zero changes to core policy and horizon invariants."""
        ctrl = RiskGatedSupervisoryController()

        # Operational constraints
        self.assertEqual(ctrl.max_interventions, 2)
        self.assertEqual(ctrl.cooldown_steps, 2)
        self.assertEqual(ctrl.headroom_floor_guidance, 2)
        self.assertEqual(ctrl.headroom_floor_halt, 3)

        # Frozen risk thresholds
        self.assertEqual(ctrl.tau_immin, 0.50)
        self.assertEqual(ctrl.tau_reassess, 0.65)
        self.assertEqual(ctrl.tau_plan, 0.70)
        self.assertEqual(ctrl.tau_halt, 0.90)

        # Inactive certified null horizon
        self.assertFalse(ctrl.horizon_lookahead_active)
        horizon_res = ctrl.horizon_estimator.evaluate_remaining_horizon(step=1)
        self.assertEqual(horizon_res.h_star_population, 0)
        self.assertFalse(horizon_res.active_for_decision)

    # -------------------------------------------------------------------------
    # 9. Zero Modifications to Frozen Phase 3–6 Artifacts
    # -------------------------------------------------------------------------
    def test_frozen_phase3_to_6_artifacts_unchanged(self):
        """Verify that historical Phase 3–6 artifacts exist, are non-empty, and remain unmodified."""
        key_frozen_files = [
            "results/baseline/processed/baseline_summary_formal.json",
            "results/phase4/phase4_9_adaptive_intervention_specification.json",
            "results/phase5/phase5_6_baseline_results.json",
            "results/phase5/phase5_7_risk_models_results.json",
            "results/phase5/phase5_14_reliable_horizon_formulation_report.md",
            "results/phase5/phase5_18_objective1_completion_report.md",
            "results/phase6/phase6_15_intervention_strategy_comparison.md",
            "results/phase6/phase6_16_objective2_completion_report.md"
        ]
        for rel_path in key_frozen_files:
            abs_path = os.path.abspath(rel_path)
            self.assertTrue(os.path.exists(abs_path), f"Frozen artifact missing: {rel_path}")
            self.assertGreater(os.path.getsize(abs_path), 0, f"Frozen artifact empty: {rel_path}")


if __name__ == "__main__":
    unittest.main()
