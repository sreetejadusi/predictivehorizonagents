"""Unit and Integration Tests for Phase 7.17 — Complete Objective 3.

Verifies:
1. Verdict integrity and formal completion status ('PARTIALLY ACHIEVED').
2. Completeness and validity of Phase 7.1 through 7.16 requirement audit.
3. Evidence classification matrix and clear separation of evidence tiers.
4. Numerical and statistical claims consistency across all Phase 7 artifacts.
5. Inactive certified null reliable horizon (H*=0) and frozen model invariants.
6. Preservation of predecessor artifacts from Phases 3, 4, 5, 6, and 7.1-7.16.
"""

import json
import os
import unittest
from typing import Dict, Any

from agents.interventions import RiskGatedSupervisoryController
from scripts.generate_phase7_17_completion import (
    build_phase7_requirements_audit,
    generate_completion_deliverables,
    PROJECT_ROOT,
)


class TestObjective3Completion(unittest.TestCase):
    """Test suite verifying Phase 7.17 Objective 3 completion assessment and invariants."""

    @classmethod
    def setUpClass(cls):
        cls.completion_data = generate_completion_deliverables()
        cls.audit_list = cls.completion_data["phase_audit"]
        cls.verified_stats = cls.completion_data["verified_statistics"]

    # -------------------------------------------------------------------------
    # 1. Verdict Integrity
    # -------------------------------------------------------------------------
    def test_verdict_integrity(self):
        """Verifies that the formal completion verdict is scientifically balanced."""
        meta = self.completion_data["metadata"]
        self.assertEqual(meta["formal_verdict"], "PARTIALLY ACHIEVED")
        self.assertIn("PARTIALLY ACHIEVED", meta["verdict_summary"])
        self.assertIn("H*=0", meta["verdict_summary"])
        self.assertIn("BLOCKED_ENVIRONMENT_CONSTRAINTS", meta["verdict_summary"])
        self.assertIn("+60.0 pp", meta["verdict_summary"])

    # -------------------------------------------------------------------------
    # 2. Requirement Audit Completeness (Phases 7.1 - 7.16)
    # -------------------------------------------------------------------------
    def test_requirements_audit_completeness(self):
        """Verifies that every milestone from Phase 7.1 through 7.16 is audited."""
        audited_phases = [a["phase"] for a in self.audit_list]
        expected_phases = [f"7.{i}" for i in range(1, 17)]
        self.assertEqual(audited_phases, expected_phases)

        for entry in self.audit_list:
            self.assertIn("requirement", entry)
            self.assertIn("implementation", entry)
            self.assertIn("artifact", entry)
            self.assertIn("evidence_category", entry)
            self.assertIn("what_it_supports", entry)
            self.assertIn("remaining_limitation", entry)
            self.assertIn("status", entry)

    # -------------------------------------------------------------------------
    # 3. Evidence Classification Separation
    # -------------------------------------------------------------------------
    def test_evidence_classification_separation(self):
        """Verifies that software correctness is separated from live model efficacy."""
        epistemic = self.completion_data["metadata"]["epistemic_status"]
        self.assertIn("Fully Implemented", epistemic["software_architecture"])
        self.assertIn("Software Testbed", epistemic["deterministic_benchmark_efficacy"])
        self.assertIn("Certified Null Result", epistemic["horizon_reshaping_subsystem"])
        self.assertIn("BLOCKED_ENVIRONMENT_CONSTRAINTS", epistemic["live_foundation_model_rollout"])

    # -------------------------------------------------------------------------
    # 4. Numerical and Statistical Claims Consistency
    # -------------------------------------------------------------------------
    def test_verified_statistics_consistency(self):
        """Verifies exact numerical values against saved predecessor artifacts."""
        stats = self.verified_stats

        # Phase 7.11 benchmark metrics
        self.assertEqual(stats["benchmark_sample_size_tasks"], 10)
        self.assertEqual(stats["benchmark_sample_size_trials"], 50)
        self.assertEqual(stats["baseline_pass_at_1_pct"], 20.0)
        self.assertEqual(stats["supervised_pass_at_1_pct"], 80.0)
        self.assertEqual(stats["absolute_lift_pp"], 60.0)
        self.assertAlmostEqual(stats["mcnemar_exact_pvalue"], 0.03125, places=5)
        self.assertAlmostEqual(stats["fisher_exact_pvalue"], 0.02301, places=4)
        self.assertEqual(stats["assisted_recovery_rate_pct"], 70.0)
        self.assertEqual(stats["safe_halt_rate_pct"], 10.0)

        # Overhead metrics from Phases 7.12 - 7.15
        self.assertAlmostEqual(stats["controller_compute_ms_per_step"], 0.095, places=3)
        self.assertAlmostEqual(stats["injected_tokens_bpe_mean"], 38.2, delta=0.5)
        self.assertAlmostEqual(stats["dispatched_tool_calls_reduction_pct"], 44.78, delta=0.1)
        self.assertAlmostEqual(stats["tool_errors_reduction_pct"], 70.27, delta=0.1)

    # -------------------------------------------------------------------------
    # 5. Preservation of Scientific Invariants & Null Horizon
    # -------------------------------------------------------------------------
    def test_preservation_of_controller_and_horizon_invariants(self):
        """Verifies controller thresholds and inactive null horizon H*=0."""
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
    # 6. Preservation of Frozen Predecessor Artifacts
    # -------------------------------------------------------------------------
    def test_preservation_of_all_prior_artifacts(self):
        """Verifies that all Phase 3, 4, 5, 6, and 7 artifacts exist and are non-empty."""
        required_artifacts = [
            "results/baseline/processed/baseline_summary_formal.json",
            "results/phase4/phase4_7_baseline_prediction_consolidation.json",
            "results/phase5/phase5_17_prediction_method_comparison_results.json",
            "results/phase5/phase5_18_objective1_completion_results.json",
            "results/phase6/phase6_16_objective2_completion_results.json",
            "results/phase7/phase7_11_reliability_improvement.json",
            "results/phase7/phase7_12_computational_overhead.json",
            "results/phase7/phase7_13_token_overhead.json",
            "results/phase7/phase7_14_latency_overhead.json",
            "results/phase7/phase7_15_tool_call_overhead.json",
            "results/phase7/phase7_16_baseline_comparison.json",
        ]
        for rel_path in required_artifacts:
            abs_path = os.path.join(PROJECT_ROOT, rel_path)
            self.assertTrue(os.path.exists(abs_path), f"Missing artifact: {rel_path}")
            self.assertGreater(os.path.getsize(abs_path), 500, f"Truncated artifact: {rel_path}")

    # -------------------------------------------------------------------------
    # 7. Audit Directory Deliverables Exist
    # -------------------------------------------------------------------------
    def test_audit_directory_deliverables_exist(self):
        """Verifies that the audit tables under phase7_17_completion_audit exist."""
        audit_dir = os.path.join(PROJECT_ROOT, "results", "phase7", "phase7_17_completion_audit")
        self.assertTrue(os.path.exists(audit_dir))
        expected_files = [
            "phase7_roadmap_requirement_audit.md",
            "evidence_classification_matrix.md",
            "numerical_and_statistical_claims_audit.md",
        ]
        for f in expected_files:
            p = os.path.join(audit_dir, f)
            self.assertTrue(os.path.exists(p), f"Missing audit table: {f}")
            with open(p, "r", encoding="utf-8") as fh:
                content = fh.read()
            self.assertIn("|", content, f"Table formatting missing in: {f}")


if __name__ == "__main__":
    unittest.main()
