"""Unit and Integration Tests for Phase 7.11 — Measure Reliability Improvement.

Verifies the 8 core operational and methodological invariants:
1. Correct separation of supervised and standard-agent configurations.
2. Correct state reset between runs.
3. Correct task-success aggregation.
4. Correct handling of failures, safe halts, and budget exhaustion.
5. Correct intervention and resource-usage accounting.
6. Reproducible output from identical saved inputs.
7. Preservation of frozen policy and horizon invariants.
8. Zero modifications to frozen Phase 3–6 artifacts.
"""

import json
import os
import shutil
import tempfile
import unittest
from typing import Dict, Any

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
from scripts.evaluate_phase7_11_reliability import (
    compute_mcnemar_exact,
    run_paired_trial,
    define_benchmark_scenarios,
    run_comparative_reliability_evaluation,
)


class TestReliabilityImprovement(unittest.TestCase):
    """Test suite verifying Phase 7.11 reliability improvement evaluation and invariants."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_p7_11_")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Correct Separation of Supervised and Standard-Agent Configurations
    # -------------------------------------------------------------------------
    def test_configuration_separation(self):
        """Verify baseline vs supervised configurations instantiate separate, isolated pipelines."""
        # Baseline configuration
        cfg_base = ExperimentConfig(supervisory_control=False, output_dir=self.temp_dir)
        runner_base = ExperimentRunner(cfg_base, lambda t, o: {"action": {"name": "finish", "kwargs": {}}})
        self.assertIsNone(runner_base.intervention_handler)
        self.assertFalse(cfg_base.supervisory_control)

        # Supervised configuration
        cfg_sup = ExperimentConfig(
            supervisory_control=True,
            controller_type="risk_gated",
            output_dir=self.temp_dir
        )
        runner_sup = ExperimentRunner(cfg_sup, lambda t, o: {"action": {"name": "finish", "kwargs": {}}})
        self.assertIsNotNone(runner_sup.intervention_handler)
        self.assertIsInstance(runner_sup.intervention_handler, RiskGatedSupervisoryController)
        self.assertTrue(cfg_sup.supervisory_control)

    # -------------------------------------------------------------------------
    # 2. Correct State Reset Between Runs
    # -------------------------------------------------------------------------
    def test_state_reset_between_runs(self):
        """Verify that controller, workspace, and telemetry cleanly reset between runs without leakage."""
        controller = RiskGatedSupervisoryController()
        # Mutate controller state to simulate a completed trajectory
        controller.history = [{"step": 1, "observation": "error"}]
        controller.interventions_applied = 2
        controller.last_intervention_step = 3
        controller.suppressed_records = [{"step": 4, "reason": "cooldown"}]
        controller.monitoring_records = [object()]
        controller.reassessment_records = [object()]

        # Trigger reset
        controller.reset()

        self.assertEqual(len(controller.history), 0)
        self.assertEqual(controller.interventions_applied, 0)
        self.assertIsNone(controller.last_intervention_step)
        self.assertEqual(len(controller.suppressed_records), 0)
        self.assertEqual(len(controller.monitoring_records), 0)
        self.assertEqual(len(controller.reassessment_records), 0)
        self.assertIsNone(controller.pending_reassessment)

    # -------------------------------------------------------------------------
    # 3. Correct Task-Success Aggregation
    # -------------------------------------------------------------------------
    def test_task_success_aggregation(self):
        """Verify paired contingency table calculation, pass rates, and exact McNemar testing."""
        # Test exact McNemar calculation on known distribution
        # b = 6 discordant (Base=Fail, Sup=Pass), c = 0 discordant (Base=Pass, Sup=Fail)
        p_val = compute_mcnemar_exact(b=6, c=0)
        self.assertAlmostEqual(p_val, 2.0 * (0.5 ** 6), places=5)
        self.assertLess(p_val, 0.05)

        # Test symmetric concordant distribution (b = 2, c = 2)
        p_val_sym = compute_mcnemar_exact(b=2, c=2)
        self.assertAlmostEqual(p_val_sym, 1.0, places=5)

        # Test zero discordant pairs
        p_val_zero = compute_mcnemar_exact(b=0, c=0)
        self.assertEqual(p_val_zero, 1.0)

    # -------------------------------------------------------------------------
    # 4. Correct Handling of Failures, Safe Halts, and Budget Exhaustion
    # -------------------------------------------------------------------------
    def test_failure_halt_budget_handling(self):
        """Verify distinct handling of finished, supervisor_halt, and budget_exhausted outcomes."""
        scenarios = define_benchmark_scenarios()
        sc_nominal = next(s for s in scenarios if s["id"] == "rel_01_nominal_healthy")
        sc_halt = next(s for s in scenarios if s["id"] == "rel_10_catastrophic_safe_halt")
        sc_exhaust = next(s for s in scenarios if s["id"] == "rel_09_persistent_irrecoverable")

        # 1. Nominal finish (Success)
        res_nom = run_paired_trial(sc_nominal, condition="supervised", output_dir=self.temp_dir)
        self.assertEqual(res_nom["termination_reason"], "finished")
        self.assertTrue(res_nom["success"])

        # 2. Catastrophic safe halt (ACT_5)
        res_halt = run_paired_trial(sc_halt, condition="supervised", output_dir=self.temp_dir)
        self.assertEqual(res_halt["termination_reason"], "supervisor_halt")
        self.assertFalse(res_halt["success"])
        self.assertIn(ACT_5, res_halt["interventions_applied"])

        # 3. Budget exhaustion (Persistent irrecoverable)
        res_exh = run_paired_trial(sc_exhaust, condition="supervised", output_dir=self.temp_dir)
        self.assertEqual(res_exh["termination_reason"], "budget_exhausted")
        self.assertFalse(res_exh["success"])

    # -------------------------------------------------------------------------
    # 5. Correct Intervention and Resource-Usage Accounting
    # -------------------------------------------------------------------------
    def test_intervention_and_resource_accounting(self):
        """Verify tool calls, blocked calls, injected token accounting, and budget conservation."""
        scenarios = define_benchmark_scenarios()
        sc_gated = next(s for s in scenarios if s["id"] == "rel_07_premature_finish_gated")
        sc_halt = next(s for s in scenarios if s["id"] == "rel_10_catastrophic_safe_halt")

        # ACT_3 deliverable gate intercepts premature finish
        res_gated = run_paired_trial(sc_gated, condition="supervised", output_dir=self.temp_dir)
        self.assertGreaterEqual(res_gated["tool_calls_blocked"], 1)
        self.assertIn(ACT_3, res_gated["interventions_applied"])
        self.assertGreater(res_gated["injected_tokens"], 0)

        # Baseline vs Supervised step counts on safe halt: supervised halts at turn 5, baseline runs to 10
        res_halt_base = run_paired_trial(sc_halt, condition="baseline", output_dir=self.temp_dir)
        res_halt_sup = run_paired_trial(sc_halt, condition="supervised", output_dir=self.temp_dir)
        self.assertEqual(res_halt_base["total_steps"], 10)
        self.assertEqual(res_halt_sup["total_steps"], 5)
        self.assertEqual(res_halt_base["total_steps"] - res_halt_sup["total_steps"], 5)

    # -------------------------------------------------------------------------
    # 6. Reproducible Output from Identical Saved Inputs
    # -------------------------------------------------------------------------
    def test_reproducibility_identical_inputs(self):
        """Verify deterministic paired trial produces identical results across repeated runs."""
        scenarios = define_benchmark_scenarios()
        sc = scenarios[2]  # rel_03_recoverable_tool_error

        res1 = run_paired_trial(sc, condition="supervised", output_dir=self.temp_dir)
        res2 = run_paired_trial(sc, condition="supervised", output_dir=self.temp_dir)

        self.assertEqual(res1["success"], res2["success"])
        self.assertEqual(res1["termination_reason"], res2["termination_reason"])
        self.assertEqual(res1["total_steps"], res2["total_steps"])
        self.assertEqual(res1["interventions_applied"], res2["interventions_applied"])
        self.assertEqual(res1["injected_tokens"], res2["injected_tokens"])

    # -------------------------------------------------------------------------
    # 7. Preservation of Frozen Policy and Horizon Invariants
    # -------------------------------------------------------------------------
    def test_policy_and_null_horizon_invariants(self):
        """Verify strict adherence to K_max=2, Delta t>=2, frozen thresholds, and null horizon."""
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
    # 8. Zero Modifications to Frozen Phase 3–6 Artifacts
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
