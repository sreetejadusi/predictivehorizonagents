#!/usr/bin/env python3
"""Phase 7.13 — Measure Token Overhead Evaluation Script.

Quantifies the token overhead introduced by the closed-loop supervisory controller,
separating intervention-injected tokens from ordinary agent tokens and distinguishing
measured BPE token counts (via Qwen2Tokenizer) from nominal planning estimates.
"""

import json
import math
import os
import sys
from typing import Any, Dict, List, Optional

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agents.interventions import (
    ACT_0,
    ACT_1,
    ACT_2,
    ACT_3,
    ACT_4,
    ACT_5,
    ACTION_TOKEN_ESTIMATES,
    ALL_ACTIONS,
    RiskGatedSupervisoryController,
)
from agents.token_counter import (
    QwenBpeTokenizer,
    audit_intervention_templates,
    extract_trajectory_token_accounting,
    get_default_tokenizer,
)
from scripts.evaluate_phase7_11_reliability import define_benchmark_scenarios
from scripts.evaluate_phase7_12_overhead import run_overhead_trial


def compute_percentile(data: List[float], p: float) -> float:
    """Computes percentile p (0-100) using linear interpolation."""
    if not data:
        return 0.0
    s = sorted(data)
    n = len(s)
    if n == 1:
        return round(s[0], 3)
    idx = (p / 100.0) * (n - 1)
    low = int(math.floor(idx))
    high = int(math.ceil(idx))
    weight = idx - low
    val = s[low] * (1.0 - weight) + s[high] * weight
    return round(val, 3)


def compute_distribution_stats(data: List[float]) -> Dict[str, Any]:
    """Computes descriptive statistics for a distribution of values."""
    if not data:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p90": 0.0,
            "p95": 0.0,
        }
    n = len(data)
    mean_val = sum(data) / n
    variance = sum((x - mean_val) ** 2 for x in data) / n if n > 1 else 0.0
    std_val = math.sqrt(variance)
    return {
        "count": n,
        "mean": round(mean_val, 3),
        "median": compute_percentile(data, 50),
        "std": round(std_val, 3),
        "min": round(min(data), 3),
        "max": round(max(data), 3),
        "p90": compute_percentile(data, 90),
        "p95": compute_percentile(data, 95),
    }


def main():
    print("=" * 80)
    print("PHASE 7.13 — MEASURE TOKEN OVERHEAD EVALUATION")
    print("=" * 80)

    # 1. Initialize tokenizer and audit templates
    tokenizer = get_default_tokenizer()
    print(f"Tokenizer loaded: {tokenizer.is_available()}")
    print(f"Tokenizer metadata: {tokenizer.metadata}")

    template_audit = audit_intervention_templates(tokenizer)
    print("\nIntervention Template Token Audit:")
    for act_id, meta in template_audit.items():
        print(
            f"  {act_id:20s} | Nominal: {meta['nominal_token_estimate']:3d} | "
            f"Measured BPE: {str(meta['measured_bpe_tokens']):>4s} | "
            f"Words: {meta['word_count']:2d} | Chars: {meta['character_count']:3d} | "
            f"Status: {meta['measured_status']}"
        )

    # 2. Setup output directories
    output_dir = os.path.join(PROJECT_ROOT, "results", "phase7", "phase7_13_token_data")
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(
        PROJECT_ROOT, "results", "phase7", "phase7_13_token_overhead.json"
    )

    # 3. Load benchmark scenarios
    scenarios = define_benchmark_scenarios()
    num_trials = 5
    print(
        f"\nExecuting {len(scenarios)} benchmark scenarios x {num_trials} trials per condition..."
    )

    # Warm-up trials to ensure JIT/import stabilization
    print("Running warm-up trials...")
    for sc in scenarios:
        run_overhead_trial(sc, condition="baseline", output_dir=output_dir, trial_id="warmup")
        run_overhead_trial(sc, condition="supervised", output_dir=output_dir, trial_id="warmup")

    # 4. Measured benchmark trials
    baseline_records: List[Dict[str, Any]] = []
    supervised_records: List[Dict[str, Any]] = []

    for trial_idx in range(1, num_trials + 1):
        trial_id = f"trial_{trial_idx:02d}"
        for sc in scenarios:
            # Run Baseline
            base_data = run_overhead_trial(
                sc, condition="baseline", output_dir=output_dir, trial_id=trial_id
            )
            base_tokens = extract_trajectory_token_accounting(
                base_data["traj_data"], tokenizer=tokenizer, live_inference_available=False
            )
            base_entry = {
                "scenario_id": sc["id"],
                "scenario_name": sc["name"],
                "trial_id": trial_id,
                "condition": "baseline",
                "success": base_data["success"],
                "termination_reason": base_data["termination_reason"],
                "total_steps": base_data["execution"]["total_steps"],
                "token_accounting": base_tokens,
            }
            baseline_records.append(base_entry)

            # Run Supervised
            super_data = run_overhead_trial(
                sc, condition="supervised", output_dir=output_dir, trial_id=trial_id
            )
            super_tokens = extract_trajectory_token_accounting(
                super_data["traj_data"], tokenizer=tokenizer, live_inference_available=False
            )
            super_entry = {
                "scenario_id": sc["id"],
                "scenario_name": sc["name"],
                "trial_id": trial_id,
                "condition": "supervised",
                "success": super_data["success"],
                "termination_reason": super_data["termination_reason"],
                "total_steps": super_data["execution"]["total_steps"],
                "interventions_applied": super_data["execution"]["interventions_by_type"],
                "interventions_count": super_data["execution"]["interventions_applied"],
                "token_accounting": super_tokens,
            }
            supervised_records.append(super_entry)

    print(
        f"Executed {len(baseline_records)} baseline + {len(supervised_records)} supervised trajectories."
    )

    # 5. Extract distributions
    # A. Injected prompt tokens (Nominal vs Measured BPE)
    base_injected_nominal = [
        r["token_accounting"]["injected_tokens"]["nominal_total"] for r in baseline_records
    ]
    base_injected_bpe = [
        r["token_accounting"]["injected_tokens"]["measured_bpe_total"] or 0
        for r in baseline_records
    ]

    super_injected_nominal = [
        r["token_accounting"]["injected_tokens"]["nominal_total"] for r in supervised_records
    ]
    super_injected_bpe = [
        r["token_accounting"]["injected_tokens"]["measured_bpe_total"] or 0
        for r in supervised_records
    ]

    # B. Context persistence tokens (Nominal vs Measured BPE)
    super_persist_nominal = [
        r["token_accounting"]["context_persistence_projection"]["cumulative_nominal_context_tokens"]
        for r in supervised_records
    ]
    super_persist_bpe = [
        r["token_accounting"]["context_persistence_projection"]["cumulative_measured_context_tokens"] or 0
        for r in supervised_records
    ]

    # C. Breakdown by intervention type
    tokens_by_type_nominal: Dict[str, List[int]] = {act: [] for act in ALL_ACTIONS}
    tokens_by_type_bpe: Dict[str, List[int]] = {act: [] for act in ALL_ACTIONS}

    for r in supervised_records:
        for rec in r["token_accounting"]["injected_records"]:
            act = rec["action_id"]
            if act in tokens_by_type_nominal:
                tokens_by_type_nominal[act].append(rec["nominal_tokens"])
                if rec["measured_bpe_tokens"] is not None:
                    tokens_by_type_bpe[act].append(rec["measured_bpe_tokens"])

    # D. Breakdown by number of interventions (0, 1, 2)
    by_count_nominal: Dict[int, List[int]] = {0: [], 1: [], 2: []}
    by_count_bpe: Dict[int, List[int]] = {0: [], 1: [], 2: []}
    for r in supervised_records:
        k = r["interventions_count"]
        if k in by_count_nominal:
            by_count_nominal[k].append(
                r["token_accounting"]["injected_tokens"]["nominal_total"]
            )
            by_count_bpe[k].append(
                r["token_accounting"]["injected_tokens"]["measured_bpe_total"] or 0
            )

    # E. Paired differences (Supervised - Baseline)
    paired_nominal_diffs = [
        s["token_accounting"]["injected_tokens"]["nominal_total"]
        - b["token_accounting"]["injected_tokens"]["nominal_total"]
        for s, b in zip(supervised_records, baseline_records)
    ]
    paired_bpe_diffs = [
        (s["token_accounting"]["injected_tokens"]["measured_bpe_total"] or 0)
        - (b["token_accounting"]["injected_tokens"]["measured_bpe_total"] or 0)
        for s, b in zip(supervised_records, baseline_records)
    ]

    # F. Historical live-model reference baseline (Khanal N=360)
    historical_reference_baseline = {
        "source": "Khanal replication dataset (Phase 4, N=360 trajectories)",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "live_inference_status": "HISTORICAL_RECORDED",
        "steps_per_trajectory_mean": 11.36,
        "input_tokens_mean": 13420.1,
        "output_tokens_mean": 702.2,
        "total_tokens_mean": 14122.3,
        "injected_overhead_ratio_nominal": round(62.0 / 14122.3, 4),
        "injected_overhead_ratio_measured_bpe": round(39.0 / 14122.3, 4),
    }

    # 6. Assemble complete JSON output
    summary_data = {
        "metadata": {
            "phase": "7.13",
            "phase_name": "Measure Token Overhead",
            "benchmark_scenarios_count": len(scenarios),
            "trials_per_scenario": num_trials,
            "total_measured_trajectories": len(baseline_records) + len(supervised_records),
            "policy": "POL_ADAPT_RISK_GATED",
            "intervention_cap_kmax": 2,
            "cooldown_steps": 2,
        },
        "tokenizer_and_environment": {
            "target_model": "Qwen/Qwen2.5-7B-Instruct",
            "tokenizer_class": tokenizer.metadata.get("tokenizer_class", "Qwen2Tokenizer"),
            "vocab_size": tokenizer.metadata.get("vocab_size", 0),
            "merges_count": tokenizer.metadata.get("merges_count", 0),
            "tokenizer_source": tokenizer.metadata.get("path"),
            "live_inference_status": "BLOCKED_ENVIRONMENT_CONSTRAINTS",
            "epistemic_boundary": (
                "Live model inference is blocked by environment constraints. "
                "Injected prompt tokens are measured offline using the exact target Qwen2/2.5 BPE tokenizer. "
                "Ordinary agent model tokens for the current evaluation are marked UNAVAILABLE to prevent "
                "deriving token counts from steps or mock loops. Historical Phase 4 live Qwen2.5 data is provided "
                "for empirical comparative context."
            ),
        },
        "template_level_audit": template_audit,
        "injected_token_distributions": {
            "baseline": {
                "nominal": compute_distribution_stats(base_injected_nominal),
                "measured_bpe": compute_distribution_stats(base_injected_bpe),
            },
            "supervised": {
                "nominal": compute_distribution_stats(super_injected_nominal),
                "measured_bpe": compute_distribution_stats(super_injected_bpe),
            },
            "paired_difference": {
                "nominal_delta": compute_distribution_stats(paired_nominal_diffs),
                "measured_bpe_delta": compute_distribution_stats(paired_bpe_diffs),
            },
        },
        "context_persistence_distributions": {
            "supervised_nominal_persistence": compute_distribution_stats(super_persist_nominal),
            "supervised_measured_bpe_persistence": compute_distribution_stats(super_persist_bpe),
            "model_description": (
                "Cumulative tokens resulting from multi-turn conversational history concatenation "
                "C_ctx = sum_{t=t_int}^{T} N_inj"
            ),
        },
        "breakdown_by_intervention_type": {
            act: {
                "interventions_count": len(tokens_by_type_nominal[act]),
                "nominal_tokens": compute_distribution_stats(tokens_by_type_nominal[act]),
                "measured_bpe_tokens": compute_distribution_stats(tokens_by_type_bpe[act]),
            }
            for act in ALL_ACTIONS
        },
        "breakdown_by_intervention_count": {
            f"{k}_interventions": {
                "trajectories_count": len(by_count_nominal[k]),
                "nominal_tokens": compute_distribution_stats(by_count_nominal[k]),
                "measured_bpe_tokens": compute_distribution_stats(by_count_bpe[k]),
            }
            for k in [0, 1, 2]
        },
        "historical_live_model_reference": historical_reference_baseline,
        "sample_paired_scenarios": [
            {
                "scenario_id": sc["id"],
                "scenario_name": sc["name"],
                "interventions_applied": next(
                    r["interventions_applied"]
                    for r in supervised_records
                    if r["scenario_id"] == sc["id"]
                ),
                "nominal_injected_tokens": next(
                    r["token_accounting"]["injected_tokens"]["nominal_total"]
                    for r in supervised_records
                    if r["scenario_id"] == sc["id"]
                ),
                "measured_bpe_injected_tokens": next(
                    r["token_accounting"]["injected_tokens"]["measured_bpe_total"]
                    for r in supervised_records
                    if r["scenario_id"] == sc["id"]
                ),
                "persistence_nominal_tokens": next(
                    r["token_accounting"]["context_persistence_projection"]["cumulative_nominal_context_tokens"]
                    for r in supervised_records
                    if r["scenario_id"] == sc["id"]
                ),
                "persistence_measured_bpe_tokens": next(
                    r["token_accounting"]["context_persistence_projection"]["cumulative_measured_context_tokens"]
                    for r in supervised_records
                    if r["scenario_id"] == sc["id"]
                ),
            }
            for sc in scenarios
        ],
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\nSaved structured token overhead results to: {json_path}")
    print("\nToken Overhead Summary:")
    print(
        f"  Baseline Injected Tokens: 0.0 (Nominal), 0.0 (BPE)"
    )
    print(
        f"  Supervised Injected Tokens (Nominal): Mean {summary_data['injected_token_distributions']['supervised']['nominal']['mean']} | "
        f"Median {summary_data['injected_token_distributions']['supervised']['nominal']['median']} | "
        f"Max {summary_data['injected_token_distributions']['supervised']['nominal']['max']}"
    )
    print(
        f"  Supervised Injected Tokens (Measured BPE): Mean {summary_data['injected_token_distributions']['supervised']['measured_bpe']['mean']} | "
        f"Median {summary_data['injected_token_distributions']['supervised']['measured_bpe']['median']} | "
        f"Max {summary_data['injected_token_distributions']['supervised']['measured_bpe']['max']}"
    )
    print(
        f"  Ratio Measured / Nominal: {round(summary_data['injected_token_distributions']['supervised']['measured_bpe']['mean'] / summary_data['injected_token_distributions']['supervised']['nominal']['mean'], 3)}"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
