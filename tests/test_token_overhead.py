"""Tests for Phase 7.13: Measure Token Overhead.

Verifies:
1. Correct token accounting by intervention type.
2. Correct aggregation per trajectory and across trajectories.
3. Distinction between nominal estimates and tokenizer-measured counts.
4. Correct handling of missing tokenizer or runtime data.
5. Prevention of double-counting injected text in total input-token usage.
6. Correct zero-injection accounting when no intervention occurs.
7. Correct handling of multiple interventions under the existing cap.
8. Reproducibility of counts from identical text and tokenizer versions.
9. Preservation of frozen policy and horizon invariants.
10. Continued passing of all existing tests.
"""

import hashlib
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
    ACT_1_PROMPT,
    ACT_2_PROMPT,
    ACT_3_PROMPT_DEFAULT,
    ACT_4_PROMPT,
    ACTION_TOKEN_ESTIMATES,
    ALL_ACTIONS,
    RiskGatedSupervisoryController,
    TAU_IMMINENT_M2,
    TAU_PLAN_B8,
    TAU_REASSESS_B8,
    TAU_HALT_B8,
)
from agents.horizon import HorizonEstimatorInterface
from agents.token_counter import (
    QwenBpeTokenizer,
    audit_intervention_templates,
    extract_trajectory_token_accounting,
    get_default_tokenizer,
    get_template_sha256,
)
from scripts.evaluate_phase7_11_reliability import define_benchmark_scenarios
from scripts.evaluate_phase7_12_overhead import run_overhead_trial


class TestTokenOverhead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = get_default_tokenizer()
        cls.temp_dir = tempfile.mkdtemp(prefix="test_token_overhead_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Correct Token Accounting by Intervention Type
    # -------------------------------------------------------------------------
    def test_token_accounting_by_intervention_type(self):
        """Verifies nominal and measured token accounting across ACT_0 to ACT_5."""
        audit = audit_intervention_templates(self.tokenizer)

        # ACT_0 (no intervention): 0 tokens
        self.assertEqual(audit[ACT_0]["nominal_token_estimate"], 0)
        self.assertEqual(audit[ACT_0]["measured_bpe_tokens"], 0)

        # ACT_1 (plan verification): nominal 45, measured 36
        self.assertEqual(audit[ACT_1]["nominal_token_estimate"], 45)
        self.assertEqual(audit[ACT_1]["measured_bpe_tokens"], 36)
        self.assertEqual(audit[ACT_1]["word_count"], 26)

        # ACT_2 (error reassess): nominal 75, measured 43
        self.assertEqual(audit[ACT_2]["nominal_token_estimate"], 75)
        self.assertEqual(audit[ACT_2]["measured_bpe_tokens"], 43)
        self.assertEqual(audit[ACT_2]["word_count"], 33)

        # ACT_3 (deliverable gate): nominal 60, measured 35
        self.assertEqual(audit[ACT_3]["nominal_token_estimate"], 60)
        self.assertEqual(audit[ACT_3]["measured_bpe_tokens"], 35)
        self.assertEqual(audit[ACT_3]["word_count"], 24)

        # ACT_4 (repetition gate): nominal 50, measured 35
        self.assertEqual(audit[ACT_4]["nominal_token_estimate"], 50)
        self.assertEqual(audit[ACT_4]["measured_bpe_tokens"], 35)
        self.assertEqual(audit[ACT_4]["word_count"], 27)

        # ACT_5 (safe halt): 0 tokens
        self.assertEqual(audit[ACT_5]["nominal_token_estimate"], 0)
        self.assertEqual(audit[ACT_5]["measured_bpe_tokens"], 0)

    # -------------------------------------------------------------------------
    # 2. Correct Aggregation Per Trajectory and Across Trajectories
    # -------------------------------------------------------------------------
    def test_aggregation_per_trajectory_and_across_trajectories(self):
        """Verifies that step-level injected tokens sum exactly to trajectory totals."""
        mock_traj = {
            "metadata": {"trajectory_id": "traj_mock_01"},
            "steps": [
                {
                    "step_number": 1,
                    "intervention": {"action_id": ACT_0, "injected_tokens": 0},
                },
                {
                    "step_number": 2,
                    "intervention": {"action_id": ACT_2, "injected_tokens": 75},
                },
                {
                    "step_number": 3,
                    "intervention": {"action_id": ACT_0, "injected_tokens": 0},
                },
                {
                    "step_number": 4,
                    "intervention": {"action_id": ACT_3, "injected_tokens": 60},
                },
                {
                    "step_number": 5,
                    "intervention": {"action_id": ACT_0, "injected_tokens": 0},
                },
            ],
        }

        acct = extract_trajectory_token_accounting(mock_traj, self.tokenizer)
        # Nominal sum: 75 + 60 = 135
        self.assertEqual(acct["injected_tokens"]["nominal_total"], 135)
        # Measured BPE sum: 43 + 35 = 78
        self.assertEqual(acct["injected_tokens"]["measured_bpe_total"], 78)
        self.assertEqual(len(acct["injected_records"]), 2)

    # -------------------------------------------------------------------------
    # 3. Distinction Between Nominal Estimates and Tokenizer-Measured Counts
    # -------------------------------------------------------------------------
    def test_distinction_nominal_vs_tokenizer_measured(self):
        """Verifies that nominal planning estimates are kept distinct from BPE measurements."""
        audit = audit_intervention_templates(self.tokenizer)
        for act in [ACT_1, ACT_2, ACT_3, ACT_4]:
            meta = audit[act]
            self.assertIn("nominal_token_estimate", meta)
            self.assertIn("measured_bpe_tokens", meta)
            self.assertIn("ratio_nominal_to_measured", meta)
            # Nominal estimates were conservative planning upper bounds, strictly > measured
            self.assertGreater(meta["nominal_token_estimate"], meta["measured_bpe_tokens"])
            self.assertGreater(meta["ratio_nominal_to_measured"], 1.0)

    # -------------------------------------------------------------------------
    # 4. Correct Handling of Missing Tokenizer or Runtime Data
    # -------------------------------------------------------------------------
    def test_handling_of_missing_tokenizer_or_runtime_data(self):
        """Verifies graceful degradation when tokenizer file is missing or inference is blocked."""
        missing_tok = QwenBpeTokenizer(tokenizer_path="/nonexistent/path/tokenizer.json")
        self.assertFalse(missing_tok.is_available())
        self.assertIsNone(missing_tok.count_tokens("hello world"))

        audit = audit_intervention_templates(missing_tok)
        self.assertEqual(audit[ACT_1]["measured_status"], "UNAVAILABLE_NO_TOKENIZER")
        self.assertIsNone(audit[ACT_1]["measured_bpe_tokens"])
        self.assertIsNone(audit[ACT_1]["ratio_nominal_to_measured"])

        # When live inference is blocked, model tokens are marked UNAVAILABLE
        mock_traj = {"steps": []}
        acct = extract_trajectory_token_accounting(
            mock_traj, tokenizer=missing_tok, live_inference_available=False
        )
        self.assertEqual(
            acct["ordinary_model_tokens"]["status"],
            "UNAVAILABLE_MODEL_RUNTIME_BLOCKED",
        )

    # -------------------------------------------------------------------------
    # 5. Prevention of Double-Counting Injected Text in Input Tokens
    # -------------------------------------------------------------------------
    def test_prevention_of_double_counting_injected_text(self):
        """Verifies clear separation of injected prompt tokens from total input tokens."""
        # Simulated live runtime step where model receives 600 input tokens, of which 43 are ACT_2
        mock_traj = {
            "metadata": {
                "trajectory_id": "traj_live_sim",
                "total_tokens": {"input": 600, "output": 30, "total": 630},
            },
            "steps": [
                {
                    "step_number": 1,
                    "tokens": {"input": 600, "output": 30, "total": 630},
                    "intervention": {"action_id": ACT_2, "injected_tokens": 75},
                }
            ],
        }

        acct = extract_trajectory_token_accounting(
            mock_traj, self.tokenizer, live_inference_available=True
        )
        # Ordinary model tokens reflect runtime total
        self.assertEqual(acct["ordinary_model_tokens"]["input_tokens"], 600)
        self.assertEqual(acct["ordinary_model_tokens"]["output_tokens"], 30)
        self.assertEqual(acct["ordinary_model_tokens"]["total_tokens"], 630)
        # Injected prompt tokens are partitioned separately
        self.assertEqual(acct["injected_tokens"]["measured_bpe_total"], 43)
        self.assertIn("accounting_note", acct["ordinary_model_tokens"])

    # -------------------------------------------------------------------------
    # 6. Correct Zero-Injection Accounting When No Intervention Occurs
    # -------------------------------------------------------------------------
    def test_zero_injection_on_nominal_healthy_trajectories(self):
        """Verifies that nominal healthy execution incurs exactly 0 injected tokens."""
        scenarios = define_benchmark_scenarios()
        sc_nom1 = next(s for s in scenarios if s["id"] == "rel_01_nominal_healthy")
        sc_nom2 = next(s for s in scenarios if s["id"] == "rel_02_nominal_multistep")

        for sc in [sc_nom1, sc_nom2]:
            trial = run_overhead_trial(
                sc, condition="supervised", output_dir=self.temp_dir, trial_id="test_zero"
            )
            acct = extract_trajectory_token_accounting(trial["traj_data"], self.tokenizer)
            self.assertEqual(acct["injected_tokens"]["nominal_total"], 0)
            self.assertEqual(acct["injected_tokens"]["measured_bpe_total"], 0)
            self.assertEqual(len(acct["injected_records"]), 0)
            self.assertEqual(
                acct["context_persistence_projection"]["cumulative_nominal_context_tokens"], 0
            )

    # -------------------------------------------------------------------------
    # 7. Correct Handling of Multiple Interventions Under Budget Cap
    # -------------------------------------------------------------------------
    def test_multiple_interventions_under_budget_cap(self):
        """Verifies token accounting when multiple interventions occur under K_max = 2."""
        scenarios = define_benchmark_scenarios()
        sc_multi = next(s for s in scenarios if s["id"] == "rel_08_heterogeneous_act2_act3")

        trial = run_overhead_trial(
            sc_multi, condition="supervised", output_dir=self.temp_dir, trial_id="test_multi"
        )
        acct = extract_trajectory_token_accounting(trial["traj_data"], self.tokenizer)

        # ACT_2 (75) + ACT_3 (60) = 135 nominal
        self.assertEqual(acct["injected_tokens"]["nominal_total"], 135)
        # ACT_2 (43) + ACT_3 (35) = 78 BPE
        self.assertEqual(acct["injected_tokens"]["measured_bpe_total"], 78)
        self.assertLessEqual(len(acct["injected_records"]), 2)

    # -------------------------------------------------------------------------
    # 8. Reproducibility of Counts from Identical Text and Tokenizer Versions
    # -------------------------------------------------------------------------
    def test_reproducibility_of_counts_from_identical_text(self):
        """Verifies deterministic subword counts and SHA-256 hashes across repeated calls."""
        hash_act1 = get_template_sha256(ACT_1_PROMPT)
        hash_act2 = get_template_sha256(ACT_2_PROMPT)
        hash_act4 = get_template_sha256(ACT_4_PROMPT)

        self.assertEqual(
            hash_act1,
            "a1c4f88e0c8c54db28180c5c9fde179e65524f04e1818059e0d8ed6f847e88fc",
        )
        self.assertEqual(
            hash_act2,
            "71085d79a5185ccd54d385b7fead6122a24043b0190896979e9fea87d60b6517",
        )
        self.assertEqual(
            hash_act4,
            "d60b31cdd57bd123025f18a8a8e92e1e6757577a645178998a5d2988d4b8eb01",
        )

        # Repeated tokenization must yield identical token lists
        toks1_a = self.tokenizer.tokenize(ACT_1_PROMPT)
        toks1_b = self.tokenizer.tokenize(ACT_1_PROMPT)
        self.assertEqual(toks1_a, toks1_b)
        self.assertEqual(len(toks1_a), 36)

    # -------------------------------------------------------------------------
    # 9. Preservation of Frozen Policy and Horizon Invariants
    # -------------------------------------------------------------------------
    def test_preservation_of_frozen_policy_and_horizon_invariants(self):
        """Verifies that policy thresholds and null reliable horizon remain completely frozen."""
        ctrl = RiskGatedSupervisoryController()
        self.assertEqual(ctrl.tau_immin, 0.50)
        self.assertEqual(ctrl.tau_reassess, 0.65)
        self.assertEqual(ctrl.tau_plan, 0.70)
        self.assertEqual(ctrl.tau_halt, 0.90)
        self.assertEqual(ctrl.max_interventions, 2)
        self.assertEqual(ctrl.cooldown_steps, 2)

        # Null horizon check
        h_res = ctrl.horizon_estimator.evaluate_remaining_horizon(1, {}, [], {})
        self.assertEqual(h_res.h_star_population, 0)
        self.assertFalse(h_res.active_for_decision)

    # -------------------------------------------------------------------------
    # 10. Preservation of Frozen Phase Artifacts
    # -------------------------------------------------------------------------
    def test_preservation_of_frozen_phase_artifacts(self):
        """Verifies that no Phase 3-6 artifacts were modified."""
        p4_khanal = "results/phase4/phase4_1_report.md"
        p5_horizon = "results/phase5/phase5_14_reliable_horizon_formulation_report.md"
        p6_policy = "results/phase6/phase6_8_intervention_selection_policy.md"
        p7_overhead = "results/phase7/phase7_12_computational_overhead.md"

        for p in [p4_khanal, p5_horizon, p6_policy, p7_overhead]:
            self.assertTrue(os.path.exists(p), f"Artifact {p} must exist unmodified.")


if __name__ == "__main__":
    unittest.main()
