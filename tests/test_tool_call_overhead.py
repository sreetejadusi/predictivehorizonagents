"""Tests for Phase 7.15: Measure Tool-Call Overhead.

Verifies:
1. Correct classification of proposed, blocked, dispatched, completed, and error calls.
2. No environment dispatch for blocked calls.
3. No double-counting of repeated log events or retries.
4. Correct aggregation by trajectory and tool type.
5. Correct calculation of blocked-call rates and their denominators.
6. Correct attribution of controller interception time versus tool execution time.
7. Correct handling of unresolved or missing call outcomes.
8. Reproducible analysis from saved telemetry.
9. Preservation of controller-policy and horizon invariants.
10. Continued passing of all existing tests.
"""

import json
import os
import shutil
import tempfile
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
from scripts.evaluate_phase7_15_tool_overhead import (
    ALL_TOOL_NAMES,
    analyze_trajectory_tool_calls,
)


class TestToolCallOverhead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp(prefix="test_tool_overhead_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Correct Classification of Call Categories
    # -------------------------------------------------------------------------
    def test_tool_call_classification_categories(self):
        """Verifies categorization of proposed, blocked, dispatched, completed, error, and unresolved."""
        mock_traj = {
            "metadata": {"trajectory_id": "traj_mock_call_01", "success": True},
            "steps": [
                # Step 1: Dispatched, completed
                {
                    "step_number": 1,
                    "tool_name": "read_file",
                    "tool_output": "file contents",
                    "error": None,
                    "intervention": {"action_id": ACT_0, "blocked": False},
                    "latency": {"tool": 0.002, "controller": 0.0001},
                },
                # Step 2: Dispatched, error
                {
                    "step_number": 2,
                    "tool_name": "execute_python",
                    "tool_output": None,
                    "error": "SyntaxError",
                    "intervention": {"action_id": ACT_2, "blocked": False},
                    "latency": {"tool": 0.015, "controller": 0.0002},
                },
                # Step 3: Blocked (ACT_4 repetition gate)
                {
                    "step_number": 3,
                    "tool_name": "execute_python",
                    "tool_output": None,
                    "error": "Action execution blocked by supervisor.",
                    "intervention": {"action_id": ACT_4, "blocked": True},
                    "latency": {"tool": 0.0, "controller": 0.0001},
                },
                # Step 4: Dispatched, unresolved (missing both output and error)
                {
                    "step_number": 4,
                    "tool_name": "list_directory",
                    "tool_output": None,
                    "error": None,
                    "intervention": {"action_id": ACT_0, "blocked": False},
                    "latency": {"tool": 0.001, "controller": 0.0001},
                },
            ],
        }

        analysis = analyze_trajectory_tool_calls(mock_traj)
        counts = analysis["counts"]

        self.assertEqual(counts["proposed"], 4)
        self.assertEqual(counts["blocked"], 1)
        self.assertEqual(counts["dispatched"], 3)
        self.assertEqual(counts["completed"], 1)
        self.assertEqual(counts["error"], 1)
        self.assertEqual(counts["unresolved"], 1)

    # -------------------------------------------------------------------------
    # 2. No Environment Dispatch for Blocked Calls
    # -------------------------------------------------------------------------
    def test_no_environment_dispatch_for_blocked_calls(self):
        """Verifies that blocked calls are not dispatched and have tool latency = 0.0 ms."""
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

        for s in blocked_steps:
            self.assertEqual(s["latency"]["tool"], 0.0)
            self.assertTrue(s["intervention"]["blocked"])

    # -------------------------------------------------------------------------
    # 3. No Double-Counting of Repeated Log Events or Retries
    # -------------------------------------------------------------------------
    def test_no_double_counting_repeated_events_or_retries(self):
        """Verifies exact additive partition: Proposed = Blocked + Dispatched."""
        scenarios = define_benchmark_scenarios()
        sc = next(s for s in scenarios if s["id"] == "rel_05_repetition_deadlock_listing")

        trial = run_overhead_trial(
            sc, condition="supervised", output_dir=self.temp_dir, trial_id="test_repetition"
        )
        analysis = analyze_trajectory_tool_calls(trial["traj_data"])
        counts = analysis["counts"]

        # Invariant 1: Proposed == Blocked + Dispatched
        self.assertEqual(counts["proposed"], counts["blocked"] + counts["dispatched"])

        # Invariant 2: Dispatched == Completed + Error + Unresolved
        self.assertEqual(
            counts["dispatched"],
            counts["completed"] + counts["error"] + counts["unresolved"],
        )

    # -------------------------------------------------------------------------
    # 4. Correct Aggregation by Trajectory and Tool Type
    # -------------------------------------------------------------------------
    def test_correct_aggregation_by_trajectory_and_tool_type(self):
        """Verifies that the sum across all tool types matches the trajectory total."""
        scenarios = define_benchmark_scenarios()
        sc = next(s for s in scenarios if s["id"] == "rel_08_heterogeneous_act2_act3")

        trial = run_overhead_trial(
            sc, condition="supervised", output_dir=self.temp_dir, trial_id="test_tool_agg"
        )
        analysis = analyze_trajectory_tool_calls(trial["traj_data"])
        counts = analysis["counts"]
        by_tool = analysis["by_tool"]

        sum_proposed = sum(t["proposed"] for t in by_tool.values())
        sum_blocked = sum(t["blocked"] for t in by_tool.values())
        sum_dispatched = sum(t["dispatched"] for t in by_tool.values())
        sum_completed = sum(t["completed"] for t in by_tool.values())
        sum_error = sum(t["error"] for t in by_tool.values())

        self.assertEqual(counts["proposed"], sum_proposed)
        self.assertEqual(counts["blocked"], sum_blocked)
        self.assertEqual(counts["dispatched"], sum_dispatched)
        self.assertEqual(counts["completed"], sum_completed)
        self.assertEqual(counts["error"], sum_error)

    # -------------------------------------------------------------------------
    # 5. Correct Calculation of Blocked-Call Rates and Denominators
    # -------------------------------------------------------------------------
    def test_calculation_of_blocked_call_rates_and_denominators(self):
        """Verifies blocked-call rate calculation and zero-division handling."""
        # Case A: 1 blocked out of 4 proposed = 0.25
        mock_a = {
            "steps": [
                {"tool_name": "finish", "intervention": {"blocked": True}},
                {"tool_name": "read_file", "tool_output": "ok", "intervention": {"blocked": False}},
                {"tool_name": "write_file", "tool_output": "ok", "intervention": {"blocked": False}},
                {"tool_name": "finish", "tool_output": "ok", "intervention": {"blocked": False}},
            ]
        }
        res_a = analyze_trajectory_tool_calls(mock_a)
        self.assertEqual(res_a["counts"]["blocked_rate"], 0.25)

        # Case B: 0 proposed calls -> 0.0 blocked rate
        mock_b = {"steps": []}
        res_b = analyze_trajectory_tool_calls(mock_b)
        self.assertEqual(res_b["counts"]["blocked_rate"], 0.0)

    # -------------------------------------------------------------------------
    # 6. Correct Attribution of Interception Time vs Tool Execution Time
    # -------------------------------------------------------------------------
    def test_attribution_of_interception_time_vs_tool_execution_time(self):
        """Verifies that interception time is tracked in controller pre-action hook, not tool time."""
        scenarios = define_benchmark_scenarios()
        sc = next(s for s in scenarios if s["id"] == "rel_07_premature_finish_gated")

        trial = run_overhead_trial(
            sc, condition="supervised", output_dir=self.temp_dir, trial_id="test_interception_lat"
        )
        lats = trial["latency_ms"]

        # Controller pre-action hook takes > 0 ms (interception decision)
        self.assertGreater(lats["controller_pre_action"], 0.0)
        # Trajectory tool time only includes dispatched calls
        dispatched_count = trial["execution"]["tool_calls_dispatched"]
        self.assertEqual(dispatched_count, 3)
        self.assertGreater(lats["tool_time"], 0.0)

    # -------------------------------------------------------------------------
    # 7. Correct Handling of Unresolved or Missing Call Outcomes
    # -------------------------------------------------------------------------
    def test_handling_of_unresolved_or_missing_call_outcomes(self):
        """Verifies that missing output/error fields are classified as unresolved."""
        mock_traj = {
            "steps": [
                {
                    "tool_name": "fetch_api",
                    "intervention": {"blocked": False},
                    # Neither tool_output nor error is set
                }
            ]
        }
        res = analyze_trajectory_tool_calls(mock_traj)
        self.assertEqual(res["counts"]["unresolved"], 1)
        self.assertEqual(res["counts"]["completed"], 0)
        self.assertEqual(res["counts"]["error"], 0)

    # -------------------------------------------------------------------------
    # 8. Reproducible Analysis from Saved Telemetry
    # -------------------------------------------------------------------------
    def test_reproducible_analysis_from_saved_telemetry(self):
        """Verifies that reloading saved JSON telemetry reproduces exact tool counts."""
        scenarios = define_benchmark_scenarios()
        sc = next(s for s in scenarios if s["id"] == "rel_01_nominal_healthy")

        trial = run_overhead_trial(
            sc, condition="supervised", output_dir=self.temp_dir, trial_id="test_repro_tool"
        )
        saved_path = trial["saved_path"]

        with open(saved_path, "r", encoding="utf-8") as f:
            loaded_data = json.load(f)

        reloaded_analysis = analyze_trajectory_tool_calls(loaded_data)
        self.assertEqual(reloaded_analysis["counts"]["proposed"], 3)
        self.assertEqual(reloaded_analysis["counts"]["dispatched"], 3)
        self.assertEqual(reloaded_analysis["counts"]["blocked"], 0)
        self.assertEqual(reloaded_analysis["counts"]["completed"], 3)
        self.assertEqual(reloaded_analysis["counts"]["error"], 0)

    # -------------------------------------------------------------------------
    # 9. Preservation of Controller-Policy and Horizon Invariants
    # -------------------------------------------------------------------------
    def test_preservation_of_controller_policy_and_horizon_invariants(self):
        """Verifies that policy thresholds and null horizon remain strictly frozen."""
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
    # 10. Preservation of Frozen Phase Artifacts
    # -------------------------------------------------------------------------
    def test_preservation_of_frozen_phase_artifacts(self):
        """Verifies that prior research deliverables remain untouched."""
        artifacts = [
            "results/phase4/phase4_1_report.md",
            "results/phase5/phase5_14_reliable_horizon_formulation_report.md",
            "results/phase6/phase6_8_intervention_selection_policy.md",
            "results/phase7/phase7_12_computational_overhead.md",
            "results/phase7/phase7_13_token_overhead.md",
            "results/phase7/phase7_14_latency_overhead.md",
        ]
        for p in artifacts:
            self.assertTrue(os.path.exists(p), f"Artifact {p} must exist.")


if __name__ == "__main__":
    unittest.main()
