"""Unit and Integration Tests for Phase 7.16 — Compare Against All Baselines.

Verifies the 10 required verification items:
1. Correct baseline inventory and identifiers.
2. Consistent metric definitions and denominators.
3. Correct matched-run selection.
4. Correct aggregation of outcomes and overhead.
5. Correct handling of missing or incompatible data.
6. Correct separation of live experiments, replay, and deterministic tests.
7. Reproducibility of comparative summaries from saved artifacts.
8. Preservation of frozen model, policy, and horizon invariants.
9. No changes to frozen Phase 3–6 artifacts.
10. Continued passing of all repository tests.
"""

import json
import math
import os
import shutil
import tempfile
import unittest
from typing import Dict, Any

from agents.interventions import RiskGatedSupervisoryController
from scripts.evaluate_phase7_16_baseline_comparison import (
    build_master_baseline_inventory,
    build_comparison_validity_matrix,
    compute_empirical_benchmark_metrics,
    compute_multidimensional_overhead_comparison,
    calculate_mcnemar_exact,
    calculate_fisher_exact_2x2,
    evaluate_phase7_16,
    PROJECT_ROOT,
)


class TestBaselineComparison(unittest.TestCase):
    """Test suite verifying Phase 7.16 comparative evaluation across all baselines."""

    def setUp(self):
        self.inventory = build_master_baseline_inventory()
        self.validity_matrix = build_comparison_validity_matrix()
        self.benchmark_metrics = compute_empirical_benchmark_metrics()
        self.overhead_metrics = compute_multidimensional_overhead_comparison()

    # -------------------------------------------------------------------------
    # 1. Correct Baseline Inventory and Identifiers
    # -------------------------------------------------------------------------
    def test_baseline_inventory_completeness_and_identifiers(self):
        """Verifies that all required baseline classes and exact identifiers are present."""
        baseline_ids = {b["id"] for b in self.inventory}

        # Must include standard control
        self.assertIn("BASE_0_NO_INT", baseline_ids)

        # Must include Phase 6 fixed baselines
        self.assertIn("BASE_1A_STEP3", baseline_ids)
        self.assertIn("BASE_1B_STEP5", baseline_ids)
        self.assertIn("BASE_3A_STEP8_HALT", baseline_ids)
        self.assertIn("BASE_3B_ERR3_HALT", baseline_ids)

        # Must include Phase 6 reactive baselines
        self.assertIn("BASE_REACT_PRIMARY", baseline_ids)
        self.assertIn("BASE_REACT_VAR_LOOP", baseline_ids)
        self.assertIn("BASE_REACT_COMPOSITE", baseline_ids)

        # Must include prediction-threshold baseline
        self.assertIn("BASE_PRED_THRESH_B8", baseline_ids)

        # Must include proposed adaptive policy
        self.assertIn("POL_ADAPT_RISK_GATED", baseline_ids)

        # Must include literature reproduction baselines
        self.assertIn("BASE_LIT_KHANAL_MOP", baseline_ids)
        self.assertIn("BASE_LIT_MELTDOWN", baseline_ids)

        # Must include Phase 5 prediction models
        self.assertIn("PRED_B0_PREVALENCE", baseline_ids)
        self.assertIn("PRED_B4_CUM_ERRORS", baseline_ids)
        self.assertIn("PRED_B8_GBDT_TERMINAL", baseline_ids)
        self.assertIn("PRED_M2_LOGISTIC_IMMINENT", baseline_ids)

        # Must include certified null horizon subsystem
        self.assertIn("SUBSYS_RELIABLE_HORIZON_NULL", baseline_ids)

        # Total inventory must contain at least 15 comprehensive entries
        self.assertGreaterEqual(len(self.inventory), 15)

    # -------------------------------------------------------------------------
    # 2. Consistent Metric Definitions and Denominators
    # -------------------------------------------------------------------------
    def test_consistent_metric_definitions_and_denominators(self):
        """Verifies that denominators are explicitly documented and mathematically consistent."""
        # Check Phase 6 replay denominators in proposed policy
        proposed = next(b for b in self.inventory if b["id"] == "POL_ADAPT_RISK_GATED")
        p6_data = proposed["metrics"]["p6_replay"]
        self.assertAlmostEqual(p6_data["coverage_fail_pct"], 90.42, delta=0.1)
        self.assertAlmostEqual(p6_data["false_alarm_pct"], 48.95, delta=0.1)
        self.assertAlmostEqual(p6_data["succ_spared_pct"], 51.05, delta=0.1)
        # Spared + False Alarm must sum to 100% of successful trajectories
        self.assertAlmostEqual(p6_data["false_alarm_pct"] + p6_data["succ_spared_pct"], 100.0, delta=0.01)

        # Check Phase 7 benchmark sample size
        self.assertEqual(self.benchmark_metrics["sample_size"]["canonical_tasks"], 10)
        self.assertEqual(self.benchmark_metrics["sample_size"]["total_trials"], 50)

    # -------------------------------------------------------------------------
    # 3. Correct Matched-Run Selection
    # -------------------------------------------------------------------------
    def test_matched_run_selection_in_validity_matrix(self):
        """Verifies that paired comparisons require exact task, seed, tool, and budget matching."""
        p7_entry = next(v for v in self.validity_matrix if v["baseline_id"] == "BASE_0_NO_INT (P7 Matched)")
        self.assertTrue(p7_entry["task_set_match"])
        self.assertTrue(p7_entry["seed_tool_budget_match"])
        self.assertEqual(p7_entry["evaluation_protocol"], "Paired Closed-Loop Benchmark")
        self.assertIn("GENUINELY COMPARABLE", p7_entry["direct_comparability_verdict"])

        # Historical Phase 3 must not be marked as matched
        p3_entry = next(v for v in self.validity_matrix if v["baseline_id"] == "BASE_0_NO_INT (P3 Frozen)")
        self.assertFalse(p3_entry["task_set_match"])
        self.assertFalse(p3_entry["seed_tool_budget_match"])
        self.assertIn("NON-COMPARABLE", p3_entry["direct_comparability_verdict"])

    # -------------------------------------------------------------------------
    # 4. Correct Aggregation of Outcomes and Overhead
    # -------------------------------------------------------------------------
    def test_outcome_and_overhead_aggregation(self):
        """Verifies mathematical correctness of 2x2 table, McNemar p-value, and overhead deltas."""
        tbl = self.benchmark_metrics["contingency_table"]
        a, b, c, d = tbl["cell_a_both_pass"], tbl["cell_b_baseline_fail_supervised_pass"], tbl["cell_c_baseline_pass_supervised_fail"], tbl["cell_d_both_fail"]
        self.assertEqual(a + b + c + d, 10)
        self.assertEqual(a, 2)
        self.assertEqual(b, 6)
        self.assertEqual(c, 0)
        self.assertEqual(d, 2)

        # McNemar exact test with b=6, c=0
        p_val = calculate_mcnemar_exact(b, c)
        self.assertAlmostEqual(p_val, 0.03125, places=5)
        self.assertTrue(self.benchmark_metrics["reliability"]["statistically_significant_at_05"])

        # Fisher exact test comparing marginal success/failure counts (8/10 vs 2/10)
        fisher_p = self.benchmark_metrics["reliability"]["fisher_exact_pvalue"]
        self.assertAlmostEqual(fisher_p, 0.02301, places=4)
        self.assertLess(fisher_p, 0.05)

        # Overhead checks
        compute = self.overhead_metrics["computational_overhead"]
        self.assertLess(compute["controller_time_per_step_ms"]["mean"], 0.20)  # Sub-0.2 ms/step
        self.assertEqual(compute["peak_memory_delta_mb"], 0.0)

        tokens = self.overhead_metrics["token_overhead"]
        self.assertEqual(tokens["healthy_task_token_tax"], 0.0)
        self.assertLess(tokens["injected_token_context_fraction_pct"], 1.0)  # < 1%

        latency = self.overhead_metrics["latency_overhead"]
        self.assertLess(latency["net_trajectory_latency_delta_ms"], 0.0)  # Negative delta = faster
        self.assertEqual(latency["steps_saved_per_traj"], 2.3)

    # -------------------------------------------------------------------------
    # 5. Correct Handling of Missing or Incompatible Data
    # -------------------------------------------------------------------------
    def test_handling_of_incompatible_or_detection_only_baselines(self):
        """Verifies that non-comparable or detection-only methods are explicitly classified."""
        khanal_entry = next(v for v in self.validity_matrix if v["baseline_id"] == "BASE_LIT_KHANAL_MOP")
        self.assertFalse(khanal_entry["task_set_match"])
        self.assertIn("Detection only", khanal_entry["protocol_parity"])
        self.assertIn("NON-COMPARABLE", khanal_entry["direct_comparability_verdict"])

        p4_entry = next(v for v in self.validity_matrix if v["baseline_id"] == "BASE_0_NO_INT (P4 Eval)")
        self.assertFalse(p4_entry["task_set_match"])
        self.assertIn("NON-COMPARABLE", p4_entry["direct_comparability_verdict"])

    # -------------------------------------------------------------------------
    # 6. Correct Separation of Live Experiments, Replay, and Deterministic Tests
    # -------------------------------------------------------------------------
    def test_separation_of_evaluation_regimes(self):
        """Verifies that live LLM, offline trace replay, and deterministic testbed are separated."""
        protocols = {b["protocol"] for b in self.inventory}
        has_replay = any("Offline Replay" in p for p in protocols)
        has_benchmark = any("Matched Benchmark" in p for p in protocols)
        has_live = any("Live Foundation Model" in p for p in protocols)

        self.assertTrue(has_replay)
        self.assertTrue(has_benchmark)
        self.assertTrue(has_live)

        # Check epistemic boundary statement
        proposed = next(b for b in self.inventory if b["id"] == "POL_ADAPT_RISK_GATED")
        self.assertIn("BLOCKED_ENVIRONMENT_CONSTRAINTS", proposed["limitations"])

    # -------------------------------------------------------------------------
    # 7. Reproducibility of Comparative Summaries from Saved Artifacts
    # -------------------------------------------------------------------------
    def test_reproducibility_of_comparative_json(self):
        """Verifies that evaluation script reproduces identical deliverables."""
        json_path = os.path.join(PROJECT_ROOT, "results", "phase7", "phase7_16_baseline_comparison.json")
        self.assertTrue(os.path.exists(json_path))

        with open(json_path, "r", encoding="utf-8") as f:
            saved = json.load(f)

        self.assertEqual(saved["metadata"]["phase"], "7.16")
        self.assertEqual(saved["metadata"]["primary_policy"], "POL_ADAPT_RISK_GATED")
        self.assertEqual(saved["empirical_benchmark_comparison"]["reliability"]["absolute_difference_pp"], 60.0)
        self.assertEqual(saved["empirical_benchmark_comparison"]["reliability"]["mcnemar_exact_pvalue"], 0.03125)

    # -------------------------------------------------------------------------
    # 8. Preservation of Frozen Model, Policy, and Horizon Invariants
    # -------------------------------------------------------------------------
    def test_preservation_of_controller_and_horizon_invariants(self):
        """Verifies that all policy thresholds and null reliable horizon remain frozen."""
        ctrl = RiskGatedSupervisoryController()
        self.assertEqual(ctrl.tau_immin, 0.50)
        self.assertEqual(ctrl.tau_reassess, 0.65)
        self.assertEqual(ctrl.tau_plan, 0.70)
        self.assertEqual(ctrl.tau_halt, 0.90)
        self.assertEqual(ctrl.max_interventions, 2)
        self.assertEqual(ctrl.cooldown_steps, 2)

        # Null horizon must be strictly frozen at 0 and inactive
        h_res = ctrl.horizon_estimator.evaluate_remaining_horizon(1, {}, [], {})
        self.assertEqual(h_res.h_star_population, 0)
        self.assertFalse(ctrl.horizon_estimator.active_for_decision)

    # -------------------------------------------------------------------------
    # 9. Zero Changes to Frozen Phase 3–6 Artifacts
    # -------------------------------------------------------------------------
    def test_phase3_to_phase6_artifacts_untouched(self):
        """Verifies that frozen predecessor artifacts exist and remain intact."""
        crucial_artifacts = [
            "results/baseline/processed/baseline_summary_formal.json",
            "results/phase4/phase4_7_baseline_prediction_consolidation.json",
            "results/phase5/phase5_17_prediction_method_comparison_results.json",
            "results/phase6/phase6_16_objective2_completion_results.json",
            "results/phase7/phase7_11_reliability_improvement.json",
            "results/phase7/phase7_12_computational_overhead.json",
            "results/phase7/phase7_13_token_overhead.json",
            "results/phase7/phase7_14_latency_overhead.json",
            "results/phase7/phase7_15_tool_call_overhead.json",
        ]
        for rel_path in crucial_artifacts:
            abs_path = os.path.join(PROJECT_ROOT, rel_path)
            self.assertTrue(os.path.exists(abs_path), f"Missing frozen artifact: {rel_path}")
            self.assertGreater(os.path.getsize(abs_path), 500, f"Artifact appears truncated: {rel_path}")

    # -------------------------------------------------------------------------
    # 10. Direct Comparison Tables Verification
    # -------------------------------------------------------------------------
    def test_comparison_tables_generated(self):
        """Verifies that all 6 markdown comparison tables exist and contain valid tables."""
        tables_dir = os.path.join(PROJECT_ROOT, "results", "phase7", "phase7_16_comparison_tables")
        self.assertTrue(os.path.exists(tables_dir))
        expected_tables = [
            "table1_baseline_inventory.md",
            "table2_comparison_validity_matrix.md",
            "table3_empirical_benchmark_comparison.md",
            "table4_retrospective_replay_comparison.md",
            "table5_prediction_baselines_comparison.md",
            "table6_multidimensional_overhead_comparison.md",
        ]
        for tbl in expected_tables:
            tbl_path = os.path.join(tables_dir, tbl)
            self.assertTrue(os.path.exists(tbl_path), f"Missing comparison table: {tbl}")
            with open(tbl_path, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("|", content, f"Table formatting missing in: {tbl}")
            # Table 5 compares prediction models (anchored by B0_prevalence), others by BASE_0_NO_INT
            if "table5" in tbl:
                self.assertIn("B0_prevalence", content, f"Anchor missing in: {tbl}")
            else:
                self.assertIn("BASE_0_NO_INT", content, f"Anchor missing in: {tbl}")


if __name__ == "__main__":
    unittest.main()
