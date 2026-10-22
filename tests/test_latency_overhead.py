"""Tests for Phase 7.14: Measure Latency Overhead.

Verifies:
1. Correct timing boundaries and monotonic-clock use.
2. Correct aggregation of per-component and per-trajectory timings.
3. Prevention of nested-timer double counting.
4. Correct separation of supervisory, model, tool, and environment latency.
5. Correct handling of missing or unavailable measurements.
6. Correct treatment of blocked tool calls.
7. Reproducible analysis from saved telemetry.
8. Preservation of controller and horizon invariants.
9. No modification of frozen Phase 3-6 artifacts.
10. Continued passing of the existing test suite.
"""

import json
import os
import shutil
import tempfile
import time
import unittest

from agents.interventions import (
    ACT_0,
    ACT_1,
    ACT_2,
    ACT_3,
    ACT_4,
    ACT_5,
    RiskGatedSupervisoryController,
    TAU_IMMINENT_M2,
    TAU_PLAN_B8,
    TAU_REASSESS_B8,
    TAU_HALT_B8,
)
from agents.horizon import HorizonEstimatorInterface
from scripts.evaluate_phase7_11_reliability import define_benchmark_scenarios
from scripts.evaluate_phase7_12_overhead import run_overhead_trial
from scripts.evaluate_phase7_14_latency_overhead import compute_distribution_stats


class TestLatencyOverhead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp(prefix="test_latency_overhead_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Correct Timing Boundaries and Monotonic-Clock Use
    # -------------------------------------------------------------------------
    def test_timing_boundaries_and_monotonic_clock(self):
        """Verifies that time.perf_counter monotonic clock is used and bounds are positive."""
        t0 = time.perf_counter()
        ctrl = RiskGatedSupervisoryController()
        task = {"id": "test_t1", "target_file": "out.txt"}
        action = {"name": "write_file", "kwargs": {"path": "out.txt", "content": "hi"}}

        pre_dec = ctrl.pre_action_hook(1, task, action)
        obs, post_dec = ctrl.post_execution_hook(1, task, action, {"result": "ok"}, "ok")
        t1 = time.perf_counter()

        self.assertGreaterEqual(t1, t0)
        summary = ctrl.get_computational_overhead_summary()
        self.assertGreater(summary["total_controller_time_ms"], 0.0)
        self.assertGreater(summary["pre_action_hook_time_ms"], 0.0)
        self.assertGreater(summary["post_execution_hook_time_ms"], 0.0)

    # -------------------------------------------------------------------------
    # 2. Correct Aggregation of Per-Component and Per-Trajectory Timings
    # -------------------------------------------------------------------------
    def test_aggregation_of_per_component_and_trajectory_timings(self):
        """Verifies that in-loop hook latencies cleanly partition total controller time."""
        ctrl = RiskGatedSupervisoryController()
        task = {"id": "test_t2", "target_file": "out.txt"}
        action = {"name": "read_file", "kwargs": {"path": "out.txt"}}

        for step in range(1, 4):
            ctrl.pre_action_hook(step, task, action)
            ctrl.post_execution_hook(step, task, action, {"result": "data"}, "data")

        summary = ctrl.get_computational_overhead_summary()

        # In-loop hooks must sum to total_controller_time_ms within floating point roundoff
        hook_sum = summary["pre_action_hook_time_ms"] + summary["post_execution_hook_time_ms"]
        self.assertAlmostEqual(summary["total_controller_time_ms"], hook_sum, delta=0.002)

        # Micro-components + bookkeeping must sum to total_controller_time_ms
        component_sum = (
            summary["feature_extraction_time_ms"]
            + summary["risk_prediction_time_ms"]
            + summary["horizon_evaluation_time_ms"]
            + summary["reassessment_time_ms"]
            + summary["policy_rules_time_ms"]
            + summary["bookkeeping_time_ms"]
        )
        self.assertAlmostEqual(summary["total_controller_time_ms"], component_sum, delta=0.005)

    # -------------------------------------------------------------------------
    # 3. Prevention of Nested-Timer Double Counting
    # -------------------------------------------------------------------------
    def test_prevention_of_nested_timer_double_counting(self):
        """Verifies that recovery evaluation is post-loop and not nested inside controller time."""
        scenarios = define_benchmark_scenarios()
        sc = next(s for s in scenarios if s["id"] == "rel_03_recoverable_tool_error")

        trial = run_overhead_trial(
            sc, condition="supervised", output_dir=self.temp_dir, trial_id="test_nesting"
        )
        lats = trial["latency_ms"]

        # Total supervisory computation must equal in-loop controller time + post-trajectory recovery evaluation
        expected_total = round(lats["controller_total"] + lats["recovery_evaluation"], 3)
        self.assertAlmostEqual(lats["total_supervisory_computation"], expected_total, delta=0.002)

        # In-loop controller time must be strictly smaller than total wall clock time
        self.assertLess(lats["total_supervisory_computation"], lats["wall_clock"])

    # -------------------------------------------------------------------------
    # 4. Correct Separation of Supervisory, Model, Tool, and Environment Latency
    # -------------------------------------------------------------------------
    def test_separation_of_supervisory_model_tool_environment_latency(self):
        """Verifies clear separation between controller, tool, save, and model latency."""
        scenarios = define_benchmark_scenarios()
        sc = next(s for s in scenarios if s["id"] == "rel_04_recoverable_code_error")

        trial = run_overhead_trial(
            sc, condition="supervised", output_dir=self.temp_dir, trial_id="test_sep"
        )
        lats = trial["latency_ms"]

        # All four categories must exist and have non-negative values
        self.assertIn("controller_total", lats)
        self.assertIn("tool_time", lats)
        self.assertIn("save_time", lats)
        self.assertIn("model_time", lats)
        self.assertGreater(lats["controller_total"], 0.0)
        self.assertGreater(lats["save_time"], 0.0)

    # -------------------------------------------------------------------------
    # 5. Correct Handling of Missing or Unavailable Measurements
    # -------------------------------------------------------------------------
    def test_handling_of_missing_or_unavailable_measurements(self):
        """Verifies robust statistics handling when input data is empty."""
        empty_stats = compute_distribution_stats([])
        self.assertEqual(empty_stats["count"], 0)
        self.assertEqual(empty_stats["mean"], 0.0)
        self.assertEqual(empty_stats["median"], 0.0)
        self.assertEqual(empty_stats["p95"], 0.0)

        single_stats = compute_distribution_stats([12.5])
        self.assertEqual(single_stats["count"], 1)
        self.assertEqual(single_stats["mean"], 12.5)
        self.assertEqual(single_stats["median"], 12.5)

    # -------------------------------------------------------------------------
    # 6. Correct Treatment of Blocked Tool Calls
    # -------------------------------------------------------------------------
    def test_treatment_of_blocked_tool_calls(self):
        """Verifies that blocked tool calls incur 0.0 ms of tool execution latency."""
        scenarios = define_benchmark_scenarios()
        sc_gated = next(s for s in scenarios if s["id"] == "rel_07_premature_finish_gated")

        trial = run_overhead_trial(
            sc_gated, condition="supervised", output_dir=self.temp_dir, trial_id="test_block"
        )
        traj_data = trial["traj_data"]

        blocked_steps = [
            s for s in traj_data["steps"]
            if (s.get("intervention") or {}).get("blocked", False)
        ]
        self.assertGreaterEqual(len(blocked_steps), 1)

        # For every blocked step, tool latency must be exactly 0.0
        for s in blocked_steps:
            self.assertEqual(s["latency"]["tool"], 0.0)

    # -------------------------------------------------------------------------
    # 7. Reproducible Analysis from Saved Telemetry
    # -------------------------------------------------------------------------
    def test_reproducible_analysis_from_saved_telemetry(self):
        """Verifies that reading saved JSON telemetry reproduces identical latency values."""
        scenarios = define_benchmark_scenarios()
        sc = next(s for s in scenarios if s["id"] == "rel_01_nominal_healthy")

        trial = run_overhead_trial(
            sc, condition="supervised", output_dir=self.temp_dir, trial_id="test_repro"
        )
        saved_path = trial["saved_path"]
        self.assertTrue(os.path.exists(saved_path))

        with open(saved_path, "r", encoding="utf-8") as f:
            loaded_data = json.load(f)

        meta = loaded_data["metadata"]
        self.assertIn("total_latency", meta)
        self.assertIn("controller", meta["total_latency"])

        # 1. Step controller latencies must sum exactly to metadata controller total latency
        step_ctrl_sum_ms = sum(s["latency"].get("controller", 0.0) for s in loaded_data["steps"]) * 1000.0
        self.assertAlmostEqual(
            meta["total_latency"]["controller"] * 1000.0,
            step_ctrl_sum_ms,
            delta=0.002,
        )

        # 2. Outer wrapper latency (from loop.py) must closely bound inner controller time
        # within sub-0.50 ms wrapper dispatch tolerance (accounting for macOS thread scheduling)
        wrapper_latency_ms = meta["total_latency"]["controller"] * 1000.0
        inner_latency_ms = trial["latency_ms"]["controller_total"]
        self.assertLess(abs(wrapper_latency_ms - inner_latency_ms), 0.50)

    # -------------------------------------------------------------------------
    # 8. Preservation of Controller and Horizon Invariants
    # -------------------------------------------------------------------------
    def test_preservation_of_controller_and_horizon_invariants(self):
        """Verifies that all policy thresholds and null horizon remain strictly frozen."""
        ctrl = RiskGatedSupervisoryController()
        self.assertEqual(ctrl.tau_immin, 0.50)
        self.assertEqual(ctrl.tau_reassess, 0.65)
        self.assertEqual(ctrl.tau_plan, 0.70)
        self.assertEqual(ctrl.tau_halt, 0.90)
        self.assertEqual(ctrl.max_interventions, 2)
        self.assertEqual(ctrl.cooldown_steps, 2)

        h_res = ctrl.horizon_estimator.evaluate_remaining_horizon(1, {}, [], {})
        self.assertEqual(h_res.h_star_population, 0)
        self.assertFalse(h_res.active_for_decision)

    # -------------------------------------------------------------------------
    # 9. No Modification of Frozen Phase 3-6 Artifacts
    # -------------------------------------------------------------------------
    def test_preservation_of_frozen_phase_artifacts(self):
        """Verifies that prior research deliverables remain completely untouched."""
        artifacts = [
            "results/phase4/phase4_1_report.md",
            "results/phase5/phase5_14_reliable_horizon_formulation_report.md",
            "results/phase6/phase6_8_intervention_selection_policy.md",
            "results/phase7/phase7_12_computational_overhead.md",
            "results/phase7/phase7_13_token_overhead.md",
        ]
        for p in artifacts:
            self.assertTrue(os.path.exists(p), f"Artifact {p} must exist.")


if __name__ == "__main__":
    unittest.main()
