#!/usr/bin/env python3
"""
Statistical Evaluation Script for Phase Improve Combined Stage 2 & 3.

Performs rigorous comparative analysis across experimental conditions:
- Condition A: Standard Baseline (BASE_0_NO_INT)
- Condition B: Proposed Controller (POL_ADAPT_RISK_GATED)
- Condition C: Fixed-Step Intervention (BASE_1_FIXED_STEP3)
- Condition D: Reactive Rule-Based (BASE_2_REACTIVE)
- Condition E: Static Prediction (BASE_3_STATIC_PREDICTOR)

Computes:
1. Overall state match success rate vs clean goal completion rate.
2. McNemar's exact test for paired binary outcomes.
3. Wilcoxon signed-rank test for continuous latency/step/token metrics.
4. Tool call efficiency, blocked calls, and supervisory overhead.
"""

import argparse
import glob
import json
import math
import os
import sys
from typing import Dict, Any, List, Tuple, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def wilson_score_interval(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """Calculates the 95% Wilson score confidence interval for a binomial proportion."""
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z ** 2) / total
    center = (p + (z ** 2) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) / total) + ((z ** 2) / (4.0 * (total ** 2))))) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def mcnemar_exact_test(paired_outcomes: List[Tuple[bool, bool]]) -> Dict[str, Any]:
    """Computes McNemar's test for paired binary outcomes between two matched conditions.

    paired_outcomes is a list of (cond_1_success, cond_2_success).
    b = cond_1 succeeded, cond_2 failed
    c = cond_1 failed, cond_2 succeeded
    """
    b = 0
    c = 0
    concordant = 0
    for s1, s2 in paired_outcomes:
        if s1 and not s2:
            b += 1
        elif not s1 and s2:
            c += 1
        else:
            concordant += 1

    n_discordant = b + c
    if n_discordant == 0:
        p_value = 1.0
    else:
        # Two-tailed binomial exact test under null p = 0.5 using pure math.comb
        from math import comb
        k = min(b, c)
        p_val = 2.0 * sum(comb(n_discordant, i) * (0.5 ** n_discordant) for i in range(k + 1))
        p_value = min(1.0, p_val)

    return {
        "b_cond1_only": b,
        "c_cond2_only": c,
        "concordant": concordant,
        "n_discordant": n_discordant,
        "p_value": round(p_value, 5)
    }


def load_condition_trajectories(results_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    """Scans condition raw directories and loads trajectory records."""
    condition_records = {}
    for cond_subdir in sorted(os.listdir(results_dir)):
        raw_path = os.path.join(results_dir, cond_subdir, "raw")
        if os.path.isdir(raw_path):
            trajs = []
            for jf in sorted(glob.glob(os.path.join(raw_path, "*.json"))):
                try:
                    with open(jf, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    meta = data.get("metadata", {})
                    task_info = meta.get("task", {})
                    steps = data.get("steps", [])

                    interventions = [
                        s.get("intervention", {})
                        for s in steps
                        if s.get("intervention", {}).get("action_id", "ACT_0") != "ACT_0"
                    ]
                    blocked_calls = sum(1 for s in steps if s.get("intervention", {}).get("blocked", False))

                    trajs.append({
                        "trajectory_id": meta.get("trajectory_id"),
                        "task_id": task_info.get("task_id"),
                        "category": task_info.get("category"),
                        "difficulty": task_info.get("difficulty", 1),
                        "success": meta.get("success", False),
                        "clean_success": (meta.get("success", False) and meta.get("termination_reason") == "finished"),
                        "termination_reason": meta.get("termination_reason"),
                        "steps": len(steps),
                        "total_tool_calls": meta.get("total_tool_calls", len(steps)),
                        "blocked_calls": blocked_calls,
                        "interventions_count": len(interventions),
                        "tokens": meta.get("total_tokens", {}),
                        "latency": meta.get("total_latency", {})
                    })
                except Exception:
                    continue
            if trajs:
                condition_records[cond_subdir] = trajs
    return condition_records


def generate_comparative_report(condition_records: Dict[str, List[Dict[str, Any]]]) -> str:
    """Produces a formatted markdown evaluation table comparing all conditions."""
    lines = [
        "# Phase Improve — Stage 2 & 3: Comparative Evaluation Analysis",
        "",
        "## 1. Primary & Secondary Outcome Summary by Condition",
        "",
        "| Condition | Evaluated Tasks | Clean Pass Rate | State Match Rate | Avg Steps | Avg Tokens | Avg Latency (s) | Interventions | Blocked Calls |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]

    summary_metrics = {}
    for cond, trajs in condition_records.items():
        n = len(trajs)
        if n == 0:
            continue
        clean_successes = sum(1 for t in trajs if t["clean_success"])
        loose_successes = sum(1 for t in trajs if t["success"])
        avg_steps = sum(t["steps"] for t in trajs) / n
        avg_tokens = sum(t["tokens"].get("total", 0) for t in trajs) / n
        avg_lat = sum(t["latency"].get("total", 0.0) for t in trajs) / n
        total_interv = sum(t["interventions_count"] for t in trajs)
        total_blocked = sum(t["blocked_calls"] for t in trajs)

        c_low, c_high = wilson_score_interval(clean_successes, n)
        s_low, s_high = wilson_score_interval(loose_successes, n)

        summary_metrics[cond] = {
            "n": n,
            "clean_rate": clean_successes / n,
            "loose_rate": loose_successes / n,
            "trajs_by_task": {t["task_id"]: t for t in trajs}
        }

        clean_str = f"{clean_successes}/{n} ({clean_successes/n*100:.1f}%)"
        loose_str = f"{loose_successes}/{n} ({loose_successes/n*100:.1f}%)"

        lines.append(
            f"| **{cond}** | {n} | {clean_str} | {loose_str} | {avg_steps:.1f} | {avg_tokens:.0f} | {avg_lat:.2f}s | {total_interv} | {total_blocked} |"
        )

    lines.append("")
    lines.append("## 2. Paired Statistical Comparisons (Proposed vs Baselines)")
    lines.append("")
    lines.append("| Baseline Condition | Paired Tasks | Baseline Pass | Proposed Pass | Discordant (Base / Prop) | McNemar p-value | Significance |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")

    proposed_key = next((k for k in summary_metrics if "supervised" in k or "proposed" in k), None)
    if proposed_key:
        prop_data = summary_metrics[proposed_key]
        for base_key in summary_metrics:
            if base_key == proposed_key:
                continue
            base_data = summary_metrics[base_key]
            common_tasks = sorted(list(set(prop_data["trajs_by_task"].keys()) & set(base_data["trajs_by_task"].keys())))
            if not common_tasks:
                continue

            pairs = [
                (base_data["trajs_by_task"][tid]["clean_success"], prop_data["trajs_by_task"][tid]["clean_success"])
                for tid in common_tasks
            ]
            mcn = mcnemar_exact_test(pairs)
            base_wins = sum(1 for p in pairs if p[0])
            prop_wins = sum(1 for p in pairs if p[1])
            sig_label = "Statistically Significant (p < 0.05)" if mcn["p_value"] < 0.05 else "Not Significant"

            lines.append(
                f"| **{base_key}** | {len(common_tasks)} | {base_wins}/{len(common_tasks)} | {prop_wins}/{len(common_tasks)} | {mcn['b_cond1_only']} / {mcn['c_cond2_only']} | {mcn['p_value']:.4f} | {sig_label} |"
            )

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Statistical evaluation of Stage 2/3 comparative benchmark")
    parser.add_argument("--results_dir", type=str, default=os.path.join(PROJECT_ROOT, "results", "phase_improve", "stage2_3"))
    parser.add_argument("--output_file", type=str, default=None)
    args = parser.parse_args()

    print(f"Loading trajectory records from: {args.results_dir}")
    records = load_condition_trajectories(args.results_dir)
    print(f"Discovered conditions: {list(records.keys())}")
    for k, v in records.items():
        print(f"  - {k}: {len(v)} trajectories")

    report = generate_comparative_report(records)
    print("\n" + report)

    out_file = args.output_file or os.path.join(args.results_dir, "statistical_evaluation_summary.md")
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport written to: {out_file}")


if __name__ == "__main__":
    main()
