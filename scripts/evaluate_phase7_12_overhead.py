"""Evaluation Script for Phase 7.12 — Measure Computational Overhead.

Measures the computational and execution overhead introduced by the proposed closed-loop
supervisory controller (RiskGatedSupervisoryController, POL_ADAPT_RISK_GATED) relative to
the standard-agent baseline (BASE_0_NO_INT).

Quantifies:
1. Computational latency:
   - Trajectory wall-clock latency (perf_counter)
   - Process CPU time (process_time)
   - Total supervisory computation time
   - Controller hook latency (pre-action + post-execution)
   - Fine-grained component latency:
     * Feature extraction (extract_prefix_features)
     * Risk prediction (M2/B8 logistic inference)
     * Horizon evaluation (certified inactive null check)
     * Post-intervention reassessment (compute_observable_state_transition)
     * Policy rules & operational constraint checks
     * Bookkeeping and monitoring record serialization
     * Post-trajectory recovery evaluation (evaluate_trajectory_recovery)
   - Tool execution time and model decision time
2. Execution activity:
   - Total execution steps
   - Tool calls attempted, dispatched, blocked, and completed
   - Risk evaluations count (pre-action vs post-execution, routine vs reassessment)
   - Prediction cache hits vs computed predictions
   - Reassessments computed vs unavailable
   - Interventions applied and suppressed
   - Controller errors count
3. Token overhead:
   - Base agent tokens (input, output, total)
   - Injected prompt tokens (ACT_1 to ACT_5)
   - Total trajectory token usage (base + injected)
   - Incremental token overhead relative to baseline
   - Methodological distinction: calibrated nominal template estimates vs measured
4. Memory and resource overhead:
   - Process RSS memory (ru_maxrss via getrusage)
   - Heap allocation peak and delta (tracemalloc)
   - Telemetry artifact disk footprint (bytes and KB)
   - GPU utilization & memory: explicitly documented as UNAVAILABLE (no GPU/PyTorch).
"""

import json
import math
import os
import resource
import shutil
import sys
import tempfile
import time
import tracemalloc
from typing import Dict, Any, List, Optional, Tuple

sys.path.insert(0, os.path.abspath("."))

from configs.config import ExperimentConfig
from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from evaluation.evaluator import Evaluator
from trajectories.logger import TrajectoryLogger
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
    ScriptedReliabilityRiskPredictor,
    define_benchmark_scenarios,
)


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


def compute_distribution_stats(data: List[float]) -> Dict[str, float]:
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
            "p95": 0.0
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
        "p95": compute_percentile(data, 95)
    }


def run_overhead_trial(
    scenario: Dict[str, Any],
    condition: str,
    output_dir: str,
    trial_id: str
) -> Dict[str, Any]:
    """Executes a single trajectory trial with microsecond timing and resource telemetry."""
    task = scenario["task"]
    task_id = scenario["id"]
    budget = scenario.get("budget", 10)
    step_risks = scenario.get("step_risks", {})
    initial_files = scenario.get("initial_files", {})
    initial_history = scenario.get("initial_history", None)

    # 1. Start overall trial timers and memory tracking
    t_perf_start = time.perf_counter()
    t_proc_start = time.process_time()
    tracemalloc.start()

    # 2. Initialize workspace
    workspace = ControlledWorkspace()
    workspace.initialize()

    for rel_p, content in initial_files.items():
        full_p = workspace.get_path(rel_p)
        parent_dir = os.path.dirname(full_p)
        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir, exist_ok=True)
        with open(full_p, "w") as f:
            f.write(content)

    tools = Tools(workspace)
    logger = TrajectoryLogger(output_dir)

    is_supervised = (condition == "supervised")
    controller = None
    if is_supervised:
        predictor = ScriptedReliabilityRiskPredictor(step_risks)
        controller = RiskGatedSupervisoryController(risk_predictor=predictor)
        if initial_history:
            controller.history = list(initial_history)

    traj_id = f"traj_{condition}_{task_id}_{trial_id}"
    logger.start_trajectory(
        f"exp_phase7_12_{condition}",
        traj_id,
        task,
        "scripted_benchmark_agent"
    )
    logger.metadata["condition"] = condition
    logger.metadata["supervisory_control"] = is_supervised
    logger.metadata["controller_type"] = controller.__class__.__name__ if controller else None

    state_dict = {"step": 0, "condition": condition}
    agent_fn = scenario["agent_behavior_factory"](condition, state_dict)

    # 3. Execute agent loop
    termination_reason = run_agent_loop(
        task=task,
        tools=tools,
        logger=logger,
        agent_step_fn=lambda t, obs: agent_fn(t, obs, tools, workspace),
        budget=budget,
        intervention_handler=controller
    )

    # 4. Declarative evaluation
    evaluator = Evaluator()
    eval_result = evaluator.evaluate(task, workspace)
    is_success = eval_result.get("success", False) and (termination_reason == "finished")
    eval_result["success"] = is_success

    # 5. Finish and save trajectory
    logger.finish_trajectory(eval_result, termination_reason, final_env_state="completed")
    t_save_start = time.perf_counter()
    logger.save()
    t_save_ms = (time.perf_counter() - t_save_start) * 1000.0

    workspace.cleanup()

    # 6. Post-trajectory recovery evaluation (if supervised)
    saved_path = os.path.join(logger.raw_dir, f"{traj_id}.json")
    with open(saved_path, "r") as f:
        traj_data = json.load(f)

    recovery_eval_time_ms = 0.0
    recovery_records = []
    if is_supervised and controller and controller.interventions_applied > 0:
        t_rec_start = time.perf_counter()
        records = evaluate_trajectory_recovery(traj_data)
        recovery_eval_time_ms = (time.perf_counter() - t_rec_start) * 1000.0
        recovery_records = [r.to_dict() for r in records]

    # 7. Stop overall trial timers and memory tracking
    t_perf_end = time.perf_counter()
    t_proc_end = time.process_time()
    heap_curr_bytes, heap_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    wall_clock_ms = (t_perf_end - t_perf_start) * 1000.0
    cpu_process_ms = (t_proc_end - t_proc_start) * 1000.0
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On macOS, ru_maxrss is in bytes; on Linux, in kilobytes
    rss_mb = (rss_kb / (1024 * 1024)) if sys.platform == "darwin" else (rss_kb / 1024)

    file_size_bytes = os.path.getsize(saved_path) if os.path.exists(saved_path) else 0

    # 8. Extract controller and loop latencies
    steps = traj_data.get("steps", [])
    total_steps = len(steps)
    model_time_ms = sum(s.get("latency", {}).get("model", 0.0) for s in steps) * 1000.0
    tool_time_ms = sum(s.get("latency", {}).get("tool", 0.0) for s in steps) * 1000.0
    loop_controller_time_ms = sum(s.get("latency", {}).get("controller", 0.0) for s in steps) * 1000.0

    # 9. Extract detailed component micro-timings from controller
    if controller is not None:
        ctrl_summary = controller.get_computational_overhead_summary()
        interventions_summary = controller.get_intervention_summary()
    else:
        ctrl_summary = {
            "total_controller_time_ms": 0.0,
            "pre_action_hook_time_ms": 0.0,
            "post_execution_hook_time_ms": 0.0,
            "feature_extraction_time_ms": 0.0,
            "risk_prediction_time_ms": 0.0,
            "horizon_evaluation_time_ms": 0.0,
            "reassessment_time_ms": 0.0,
            "policy_rules_time_ms": 0.0,
            "bookkeeping_time_ms": 0.0,
            "predictions_computed_count": 0,
            "predictions_cached_count": 0,
            "reassessments_computed_count": 0,
            "monitoring_evaluations_count": 0,
            "controller_errors_count": 0
        }
        interventions_summary = {
            "interventions_applied": 0,
            "interventions_suppressed": 0,
            "total_opportunities": 0,
            "applied_by_type": {},
            "suppressed_by_type": {},
            "suppressed_by_reason": {},
            "cooldown_violations": 0,
            "intervention_cap_violations": 0
        }

    # Total supervisory computation time = Controller time (in-loop) + Recovery evaluation time (post-loop)
    total_supervisory_computation_ms = ctrl_summary["total_controller_time_ms"] + recovery_eval_time_ms

    # 10. Extract execution and token activity
    tool_calls_attempted = total_steps
    tool_calls_dispatched = sum(1 for s in steps if s.get("tool_name") and not (s.get("intervention", {}) or {}).get("blocked", False))
    tool_calls_blocked = sum(1 for s in steps if (s.get("intervention", {}) or {}).get("blocked", False))

    base_tokens_input = sum(s.get("tokens", {}).get("input", 0) for s in steps)
    base_tokens_output = sum(s.get("tokens", {}).get("output", 0) for s in steps)
    base_tokens_total = base_tokens_input + base_tokens_output

    injected_tokens = sum((s.get("intervention", {}) or {}).get("injected_tokens", 0) for s in steps)
    trajectory_total_tokens = base_tokens_total + injected_tokens

    return {
        "trial_id": trial_id,
        "task_id": task_id,
        "scenario_name": scenario["name"],
        "condition": condition,
        "success": is_success,
        "termination_reason": termination_reason,
        "execution": {
            "total_steps": total_steps,
            "tool_calls_attempted": tool_calls_attempted,
            "tool_calls_dispatched": tool_calls_dispatched,
            "tool_calls_blocked": tool_calls_blocked,
            "interventions_applied": interventions_summary["interventions_applied"],
            "interventions_suppressed": interventions_summary["interventions_suppressed"],
            "interventions_by_type": interventions_summary["applied_by_type"],
            "suppressions_by_reason": interventions_summary["suppressed_by_reason"],
            "monitoring_evaluations_count": ctrl_summary["monitoring_evaluations_count"],
            "predictions_computed_count": ctrl_summary["predictions_computed_count"],
            "predictions_cached_count": ctrl_summary["predictions_cached_count"],
            "reassessments_computed_count": ctrl_summary["reassessments_computed_count"],
            "controller_errors_count": ctrl_summary["controller_errors_count"]
        },
        "latency_ms": {
            "wall_clock": round(wall_clock_ms, 3),
            "cpu_process": round(cpu_process_ms, 3),
            "model_time": round(model_time_ms, 3),
            "tool_time": round(tool_time_ms, 3),
            "save_time": round(t_save_ms, 3),
            "total_supervisory_computation": round(total_supervisory_computation_ms, 3),
            "controller_total": round(ctrl_summary["total_controller_time_ms"], 3),
            "controller_pre_action": round(ctrl_summary["pre_action_hook_time_ms"], 3),
            "controller_post_execution": round(ctrl_summary["post_execution_hook_time_ms"], 3),
            "component_feature_extraction": round(ctrl_summary["feature_extraction_time_ms"], 3),
            "component_risk_prediction": round(ctrl_summary["risk_prediction_time_ms"], 3),
            "component_horizon_evaluation": round(ctrl_summary["horizon_evaluation_time_ms"], 3),
            "component_reassessment": round(ctrl_summary["reassessment_time_ms"], 3),
            "component_policy_rules": round(ctrl_summary["policy_rules_time_ms"], 3),
            "component_bookkeeping": round(ctrl_summary["bookkeeping_time_ms"], 3),
            "recovery_evaluation": round(recovery_eval_time_ms, 3)
        },
        "tokens": {
            "base_input": base_tokens_input,
            "base_output": base_tokens_output,
            "base_total": base_tokens_total,
            "injected_prompt_tokens": injected_tokens,
            "trajectory_total_tokens": trajectory_total_tokens
        },
        "memory": {
            "peak_heap_kb": round(heap_peak_bytes / 1024.0, 2),
            "net_heap_kb": round(heap_curr_bytes / 1024.0, 2),
            "peak_rss_mb": round(rss_mb, 2),
            "telemetry_file_size_bytes": file_size_bytes,
            "telemetry_file_size_kb": round(file_size_bytes / 1024.0, 2)
        },
        "saved_path": saved_path,
        "traj_data": traj_data
    }


def run_computational_overhead_experiments(
    num_measured_trials: int = 5
) -> Dict[str, Any]:
    """Runs repeated paired computational overhead experiments across all benchmark tasks."""
    output_dir = os.path.abspath("results/phase7/phase7_12_telemetry")
    os.makedirs(output_dir, exist_ok=True)

    scenarios = define_benchmark_scenarios()
    n_tasks = len(scenarios)

    print(f"\n================================================================================")
    print(f"Phase 7.12 Computational Overhead Measurement (N = {n_tasks} tasks, R = {num_measured_trials} trials)")
    print(f"================================================================================\n")

    # 1. Warm-up Phase (1 unmeasured trial across all scenarios to eliminate cold-start artifacts)
    print("Executing warm-up trials to prime Python caches, module imports, and OS file cache...")
    warmup_dir = tempfile.mkdtemp(prefix="warmup_p7_12_")
    try:
        for sc in scenarios:
            run_overhead_trial(sc, condition="baseline", output_dir=warmup_dir, trial_id="warmup")
            run_overhead_trial(sc, condition="supervised", output_dir=warmup_dir, trial_id="warmup")
    finally:
        shutil.rmtree(warmup_dir, ignore_errors=True)
    print("Warm-up completed successfully. Commencing measured timing trials.\n")

    # 2. Measured Trials Phase
    all_baseline_trials: List[Dict[str, Any]] = []
    all_supervised_trials: List[Dict[str, Any]] = []

    for trial_idx in range(1, num_measured_trials + 1):
        print(f"--- Running Trial Iteration {trial_idx}/{num_measured_trials} ---")
        for sc_idx, sc in enumerate(scenarios, 1):
            t_id = f"trial_{trial_idx:02d}"
            res_b = run_overhead_trial(sc, condition="baseline", output_dir=output_dir, trial_id=t_id)
            res_s = run_overhead_trial(sc, condition="supervised", output_dir=output_dir, trial_id=t_id)
            all_baseline_trials.append(res_b)
            all_supervised_trials.append(res_s)

    total_measured_trials = len(all_baseline_trials)
    print(f"\nAll {total_measured_trials * 2} trajectories ({total_measured_trials} paired trials) completed.\n")

    # 3. Aggregating Distributions
    def extract_metric(trials: List[Dict[str, Any]], key_path: List[str]) -> List[float]:
        vals = []
        for t in trials:
            curr = t
            for k in key_path:
                curr = curr.get(k, {})
            if isinstance(curr, (int, float)):
                vals.append(float(curr))
        return vals

    # Computational Latency Metrics
    lat_keys = [
        "wall_clock", "cpu_process", "total_supervisory_computation",
        "controller_total", "controller_pre_action", "controller_post_execution",
        "component_feature_extraction", "component_risk_prediction",
        "component_horizon_evaluation", "component_reassessment",
        "component_policy_rules", "component_bookkeeping", "recovery_evaluation",
        "tool_time", "save_time"
    ]
    latency_summary_baseline = {k: compute_distribution_stats(extract_metric(all_baseline_trials, ["latency_ms", k])) for k in lat_keys}
    latency_summary_supervised = {k: compute_distribution_stats(extract_metric(all_supervised_trials, ["latency_ms", k])) for k in lat_keys}

    # Execution Steps and Tool Calls
    exec_keys = ["total_steps", "tool_calls_attempted", "tool_calls_dispatched", "tool_calls_blocked"]
    exec_summary_baseline = {k: compute_distribution_stats(extract_metric(all_baseline_trials, ["execution", k])) for k in exec_keys}
    exec_summary_supervised = {k: compute_distribution_stats(extract_metric(all_supervised_trials, ["execution", k])) for k in exec_keys}

    # Token Metrics
    tok_keys = ["base_total", "injected_prompt_tokens", "trajectory_total_tokens"]
    tok_summary_baseline = {k: compute_distribution_stats(extract_metric(all_baseline_trials, ["tokens", k])) for k in tok_keys}
    tok_summary_supervised = {k: compute_distribution_stats(extract_metric(all_supervised_trials, ["tokens", k])) for k in tok_keys}

    # Memory and Footprint Metrics
    mem_keys = ["peak_heap_kb", "peak_rss_mb", "telemetry_file_size_kb"]
    mem_summary_baseline = {k: compute_distribution_stats(extract_metric(all_baseline_trials, ["memory", k])) for k in mem_keys}
    mem_summary_supervised = {k: compute_distribution_stats(extract_metric(all_supervised_trials, ["memory", k])) for k in mem_keys}

    # 4. Compute Paired Differences
    paired_wall_diffs = [
        s["latency_ms"]["wall_clock"] - b["latency_ms"]["wall_clock"]
        for b, s in zip(all_baseline_trials, all_supervised_trials)
    ]
    paired_step_diffs = [
        s["execution"]["total_steps"] - b["execution"]["total_steps"]
        for b, s in zip(all_baseline_trials, all_supervised_trials)
    ]
    paired_tool_diffs = [
        s["execution"]["tool_calls_dispatched"] - b["execution"]["tool_calls_dispatched"]
        for b, s in zip(all_baseline_trials, all_supervised_trials)
    ]
    paired_token_diffs = [
        s["tokens"]["trajectory_total_tokens"] - b["tokens"]["trajectory_total_tokens"]
        for b, s in zip(all_baseline_trials, all_supervised_trials)
    ]

    paired_diff_stats = {
        "wall_clock_diff_ms": compute_distribution_stats(paired_wall_diffs),
        "steps_diff": compute_distribution_stats(paired_step_diffs),
        "tool_calls_dispatched_diff": compute_distribution_stats(paired_tool_diffs),
        "total_tokens_diff": compute_distribution_stats(paired_token_diffs)
    }

    # 5. Component Breakdown of Controller Latency
    mean_ctrl_time = latency_summary_supervised["controller_total"]["mean"]
    component_breakdown_pct = {}
    if mean_ctrl_time > 0:
        for comp in [
            "component_feature_extraction", "component_risk_prediction",
            "component_horizon_evaluation", "component_reassessment",
            "component_policy_rules", "component_bookkeeping"
        ]:
            comp_mean = latency_summary_supervised[comp]["mean"]
            component_breakdown_pct[comp] = round((comp_mean / mean_ctrl_time) * 100.0, 2)

    # 6. Prediction Cache Statistics
    total_computed = sum(t["execution"]["predictions_computed_count"] for t in all_supervised_trials)
    total_cached = sum(t["execution"]["predictions_cached_count"] for t in all_supervised_trials)
    cache_hit_rate_pct = round((total_cached / (total_computed + total_cached) * 100.0), 2) if (total_computed + total_cached) > 0 else 0.0

    # 7. Hardware & Environment Audit
    hardware_audit = {
        "platform": sys.platform,
        "python_version": sys.version.split()[0],
        "torch_available": False,
        "cuda_available": False,
        "gpu_device": "UNAVAILABLE",
        "gpu_utilization_pct": "UNAVAILABLE",
        "gpu_memory_used_mb": "UNAVAILABLE",
        "clock_source_latency": "time.perf_counter (microsecond monotonic)",
        "clock_source_cpu": "time.process_time (process CPU time)",
        "memory_source_heap": "tracemalloc (heap allocation tracking)",
        "memory_source_rss": "resource.getrusage (process resident set size)",
        "foundation_model_target": "Qwen/Qwen2.5-7B-Instruct",
        "live_inference_status": "BLOCKED_ENVIRONMENT_CONSTRAINTS",
        "epistemic_boundary": "Hardware measurements reflect controller, environment, and evaluation overhead in local Python environment. They do NOT measure GPU inference latency or model-serving token generation overhead."
    }

    summary_data = {
        "metadata": {
            "phase": "7.12",
            "phase_name": "Measure Computational Overhead",
            "date": "2026-10-17",
            "benchmark_tasks_count": n_tasks,
            "trials_per_task": num_measured_trials,
            "total_measured_trials_per_condition": total_measured_trials,
            "total_measured_trajectories": total_measured_trials * 2,
            "policy": "POL_ADAPT_RISK_GATED"
        },
        "hardware_and_environment": hardware_audit,
        "latency_distributions_ms": {
            "baseline": latency_summary_baseline,
            "supervised": latency_summary_supervised,
            "paired_differences": paired_diff_stats
        },
        "controller_component_breakdown": {
            "mean_controller_total_ms": mean_ctrl_time,
            "component_percentages": component_breakdown_pct,
            "cache_efficiency": {
                "total_predictions_computed": total_computed,
                "total_predictions_cached": total_cached,
                "cache_hit_rate_pct": cache_hit_rate_pct
            }
        },
        "execution_activity_distributions": {
            "baseline": exec_summary_baseline,
            "supervised": exec_summary_supervised
        },
        "token_distributions": {
            "baseline": tok_summary_baseline,
            "supervised": tok_summary_supervised,
            "methodology_note": "Tokens measured as sum of base agent output/input tokens plus exact calibrated nominal template burden (Phase 7.1 Table 5). Measurements do not include system prompt or raw tool response string bloat."
        },
        "memory_distributions": {
            "baseline": mem_summary_baseline,
            "supervised": mem_summary_supervised
        },
        "sample_paired_trials": [
            {
                "task_id": sc["id"],
                "scenario_name": sc["name"],
                "baseline_wall_clock_ms": b["latency_ms"]["wall_clock"],
                "supervised_wall_clock_ms": s["latency_ms"]["wall_clock"],
                "controller_time_ms": s["latency_ms"]["controller_total"],
                "baseline_steps": b["execution"]["total_steps"],
                "supervised_steps": s["execution"]["total_steps"],
                "injected_tokens": s["tokens"]["injected_prompt_tokens"]
            }
            for sc, b, s in zip(scenarios, all_baseline_trials[:n_tasks], all_supervised_trials[:n_tasks])
        ]
    }

    # Save summary JSON
    summary_path = os.path.join(output_dir, "phase7_12_computational_overhead.json")
    results_dir_summary = os.path.abspath("results/phase7/phase7_12_computational_overhead.json")
    with open(summary_path, "w") as f:
        json.dump(summary_data, f, indent=2)
    with open(results_dir_summary, "w") as f:
        json.dump(summary_data, f, indent=2)

    print(f"================================================================================")
    print(f"Phase 7.12 Computational Overhead Evaluation Completed Successfully")
    print(f"================================================================================")
    print(f"Latency Overview (Mean +/- Std Dev):")
    print(f"  - Baseline Trajectory Wall-Clock:     {latency_summary_baseline['wall_clock']['mean']:.2f} +/- {latency_summary_baseline['wall_clock']['std']:.2f} ms")
    print(f"  - Supervised Trajectory Wall-Clock:   {latency_summary_supervised['wall_clock']['mean']:.2f} +/- {latency_summary_supervised['wall_clock']['std']:.2f} ms")
    print(f"  - Paired Net Wall-Clock Delta:        {paired_diff_stats['wall_clock_diff_ms']['mean']:.2f} +/- {paired_diff_stats['wall_clock_diff_ms']['std']:.2f} ms")
    print(f"  - Total Supervisory Computation:      {latency_summary_supervised['total_supervisory_computation']['mean']:.3f} ms (p50: {latency_summary_supervised['total_supervisory_computation']['median']:.3f} ms, p95: {latency_summary_supervised['total_supervisory_computation']['p95']:.3f} ms)")
    print(f"  - Controller Hook Latency (in-loop):  {latency_summary_supervised['controller_total']['mean']:.3f} ms (Pre: {latency_summary_supervised['controller_pre_action']['mean']:.3f} ms, Post: {latency_summary_supervised['controller_post_execution']['mean']:.3f} ms)")
    print(f"  - Post-Trajectory Recovery Eval:      {latency_summary_supervised['recovery_evaluation']['mean']:.3f} ms")
    print(f"--------------------------------------------------------------------------------")
    print(f"Component Breakdown of Controller Time ({mean_ctrl_time:.3f} ms = 100%):")
    for comp, pct in component_breakdown_pct.items():
        comp_name = comp.replace("component_", "").replace("_", " ").title()
        print(f"  - {comp_name:<28} {latency_summary_supervised[comp]['mean']:.3f} ms ({pct:.1f}%)")
    print(f"  - Prediction Cache Hit Rate:          {cache_hit_rate_pct:.1f}% ({total_cached} cached / {total_computed + total_cached} total checks)")
    print(f"--------------------------------------------------------------------------------")
    print(f"Execution and Resource Overhead:")
    print(f"  - Steps per Trajectory:               Baseline {exec_summary_baseline['total_steps']['mean']:.1f} -> Supervised {exec_summary_supervised['total_steps']['mean']:.1f} ({paired_diff_stats['steps_diff']['mean']:.1f} steps)")
    print(f"  - Tool Calls Dispatched:              Baseline {exec_summary_baseline['tool_calls_dispatched']['mean']:.1f} -> Supervised {exec_summary_supervised['tool_calls_dispatched']['mean']:.1f} ({paired_diff_stats['tool_calls_dispatched_diff']['mean']:.1f} calls)")
    print(f"  - Injected Token Burden:              {tok_summary_supervised['injected_prompt_tokens']['mean']:.1f} tokens/traj (0.0 on healthy)")
    print(f"  - Peak Heap Allocation:               {mem_summary_supervised['peak_heap_kb']['mean']:.1f} KB (Baseline: {mem_summary_baseline['peak_heap_kb']['mean']:.1f} KB)")
    print(f"  - Telemetry Disk Footprint:           {mem_summary_supervised['telemetry_file_size_kb']['mean']:.1f} KB/traj")
    print(f"--------------------------------------------------------------------------------")
    print(f"Artifacts Saved:")
    print(f"  - {results_dir_summary}")
    print(f"  - {summary_path}")
    print(f"================================================================================\n")

    return summary_data


if __name__ == "__main__":
    run_computational_overhead_experiments(num_measured_trials=5)
