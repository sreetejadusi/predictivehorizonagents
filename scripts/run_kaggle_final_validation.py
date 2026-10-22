#!/usr/bin/env python3
"""
Phase Improve — Final Validation Sprint: Matched Multi-Seed Execution Harness.

Executes a pre-registered, strictly matched multi-seed empirical evaluation
comparing the Proposed Improved Supervisory Controller against unassisted and
baseline agents using Qwen/Qwen2.5-7B-Instruct (4-bit NF4 quantized) on Kaggle GPU.

Evaluation Matrix:
  - 12 Tasks (across 6 operational domains, difficulty levels 1 & 2)
  - 3 Independent Random Seeds (42, 123, 999) -> 36 Matched Task Instances
  - 4 Experimental Conditions:
      Condition A:  Unassisted Baseline (BASE_0_NO_INT)
      Condition B*: Proposed Improved Supervisory Controller (POL_IMPROVED_RISK_GATED)
      Condition C:  Fixed-Step Periodic Intervention Baseline (BASE_1_FIXED_STEP3)
      Condition D:  Reactive Rule-Based Error Baseline (BASE_2_REACTIVE)
  - Total Episodes: 36 * 4 = 144 Matched Runs

Features:
  - Strict Paired Matching: Identical initial states, prompt contexts, tool engines, and seeds
  - Per-Step and Per-Trajectory Real-Time Git Push (GitSyncManager) with rebase resilience
  - Trajectory-Level Disk Checkpointing and Idempotent Resume for 100% crash recovery
  - Clear Primary Metric (Clean Pass: evaluator success AND voluntary finish within budget)
  - Full Recording: Wall-clock latency, prompt tokens, completion tokens, intervention traces
"""

import argparse
import glob
import json
import os
import random
import shutil
import sys
import time
import uuid
from typing import Dict, Any, List, Optional, Tuple

# Ensure repository root is on Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from configs.config import ExperimentConfig
from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from agents.loop import run_agent_loop
from trajectories.logger import TrajectoryLogger
from evaluation.evaluator import Evaluator
from agents.interventions import (
    RiskGatedSupervisoryController,
    ImprovedSupervisoryController,
    InterventionHandler
)
from agents.baseline_controllers import (
    FixedStepInterventionHandler,
    ReactiveRuleInterventionHandler
)
from experiments.model_bridge import AgentModel, MockAgentModel
from experiments.git_sync import GitSyncManager

# Pre-registered 12-task benchmark suite across all 6 categories
FINAL_BENCHMARK_TASK_SPECS = [
    ("api_workflows", "api_workflows_lvl1_01"),
    ("api_workflows", "api_workflows_lvl2_01"),
    ("file_manipulation", "file_manipulation_lvl1_01"),
    ("file_manipulation", "file_manipulation_lvl1_02"),
    ("file_manipulation", "file_manipulation_lvl2_01"),
    ("data_processing", "data_processing_lvl1_01"),
    ("data_processing", "data_processing_lvl2_01"),
    ("programming_debugging", "programming_debugging_lvl1_01"),
    ("programming_debugging", "programming_debugging_lvl2_01"),
    ("composite", "composite_lvl1_01"),
    ("composite", "composite_lvl2_01"),
    ("multi_step_analysis", "multi_step_analysis_lvl1_01")
]

DEFAULT_SEEDS = [42, 123, 999]
DEFAULT_CONDITIONS = ["supervised_improved", "unassisted", "fixed_step", "reactive_rule"]


def check_kaggle_environment() -> Dict[str, Any]:
    """Audits the execution runtime and hardware resources."""
    env_info = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": sys.platform,
        "python_version": sys.version.split()[0],
        "cuda_available": False,
        "gpu_name": None,
        "gpu_memory_gb": 0.0,
        "is_kaggle": os.path.exists("/kaggle/working"),
        "torch_version": None,
        "transformers_version": None,
        "bitsandbytes_available": False
    }

    try:
        import torch
        env_info["torch_version"] = torch.__version__
        env_info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env_info["gpu_name"] = torch.cuda.get_device_name(0)
            total_bytes = torch.cuda.get_device_properties(0).total_memory
            env_info["gpu_memory_gb"] = round(total_bytes / (1024 ** 3), 2)
    except ImportError:
        pass

    try:
        import transformers
        env_info["transformers_version"] = transformers.__version__
    except ImportError:
        pass

    try:
        import bitsandbytes
        env_info["bitsandbytes_available"] = True
    except ImportError:
        pass

    return env_info


def set_deterministic_seed(seed: int):
    """Sets deterministic random seed across Python, NumPy, and PyTorch."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_task_by_id(category: str, task_id: str) -> Optional[Dict[str, Any]]:
    """Loads a specific task definition from the repository tasks directory."""
    path = os.path.join(PROJECT_ROOT, "tasks", category, f"{task_id}.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def get_final_validation_tasks(mode: str = "main") -> List[Dict[str, Any]]:
    """Loads tasks for final validation sprint.

    mode == 'validation' returns 2 pilot tasks for preflight checks.
    mode == 'main' or 'all' returns the full 12-task benchmark suite.
    """
    if mode == "validation":
        specs = FINAL_BENCHMARK_TASK_SPECS[:2]
    else:
        specs = FINAL_BENCHMARK_TASK_SPECS

    tasks = []
    for cat, tid in specs:
        t = load_task_by_id(cat, tid)
        if t:
            tasks.append(t)
        else:
            raise FileNotFoundError(f"Required benchmark task missing: {cat}/{tid}")
    return tasks


def create_condition_handler(condition: str) -> Optional[InterventionHandler]:
    """Instantiates the intervention controller corresponding to experimental condition."""
    if condition == "unassisted":
        return None
    elif condition == "supervised_original":
        return RiskGatedSupervisoryController()
    elif condition == "supervised_improved":
        return ImprovedSupervisoryController()
    elif condition == "fixed_step":
        return FixedStepInterventionHandler(injection_step=3)
    elif condition == "reactive_rule":
        return ReactiveRuleInterventionHandler(repetition_threshold=3)
    else:
        raise ValueError(f"Unknown experimental condition: '{condition}'")


def get_condition_display_code(condition: str) -> Tuple[str, str]:
    """Returns human-readable name and formal protocol code."""
    mapping = {
        "unassisted": ("Condition A", "BASE_0_NO_INT"),
        "supervised_original": ("Condition B", "POL_ADAPT_RISK_GATED"),
        "supervised_improved": ("Condition B*", "POL_IMPROVED_RISK_GATED"),
        "fixed_step": ("Condition C", "BASE_1_FIXED_STEP3"),
        "reactive_rule": ("Condition D", "BASE_2_REACTIVE")
    }
    return mapping.get(condition, (condition, condition.upper()))


def find_existing_trajectory_for_seed(condition_raw_dir: str, task_id: str, seed: int) -> Optional[str]:
    """Locates an already completed trajectory matching both task_id and seed."""
    pattern = os.path.join(condition_raw_dir, f"*{task_id}*.json")
    matches = glob.glob(pattern)
    for m in matches:
        try:
            with open(m, "r", encoding="utf-8") as f:
                data = json.load(f)
            meta = data.get("metadata", {})
            logged_seed = meta.get("seed")
            # If seed matches and evaluation results are recorded
            if logged_seed == seed and (meta.get("evaluator_result") is not None or "termination_reason" in data):
                return m
        except Exception:
            continue
    return None


class QwenLiveAgent:
    """Agent wrapper driving LLM action generation and prompt tracking."""

    def __init__(self, agent_model: Any, temperature: float = 0.7):
        self.agent_model = agent_model
        self.temperature = temperature
        self.history = ""
        self.step_num = 1

    def reset(self):
        self.history = ""
        self.step_num = 1

    def step(self, task: Dict[str, Any], observation: str) -> Dict[str, Any]:
        self.history += f"Step {self.step_num} Observation: {observation}\n"
        raw_output, stats = self.agent_model.generate(
            task=task,
            observation=self.history,
            do_sample=(self.temperature > 0),
            temperature=self.temperature
        )
        self.history += f"Step {self.step_num} Action: {raw_output}\n"
        self.step_num += 1

        try:
            parsed = self.agent_model.parse_action(raw_output)
            action = parsed.get("action", {})
        except Exception as e:
            action = {
                "name": "parse_error",
                "kwargs": {"error": str(e), "raw": raw_output}
            }

        return {
            "action": action,
            "tokens": {
                "input": stats.get("input", 0),
                "output": stats.get("output", 0),
                "total": stats.get("total", 0)
            },
            "latency": {
                "model": stats.get("latency", 0.0),
                "tool": 0.0,
                "total": stats.get("latency", 0.0)
            },
            "raw_output": raw_output
        }


def setup_workspace_for_task(workspace: ControlledWorkspace, task: Dict[str, Any]) -> str:
    """Prepares and populates an isolated filesystem workspace."""
    workspace.reset()
    init_state = task.get("initial_workspace_state", {})
    files = init_state.get("files", {})

    for rel_path, content in files.items():
        full_path = workspace.get_path(rel_path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)

    return workspace.snapshot("initial_clean_state")


def run_single_matched_trial(
    condition: str,
    task: Dict[str, Any],
    seed: int,
    agent_model: Any,
    output_dir: str,
    step_budget: int = 10,
    git_sync: Optional[GitSyncManager] = None,
    force_rerun: bool = False
) -> Dict[str, Any]:
    """Executes a single matched trial under specified condition, task, and seed."""
    task_id = task.get("task_id", "unknown_task")
    cond_display, cond_code = get_condition_display_code(condition)
    condition_dir = os.path.join(output_dir, condition)
    condition_raw_dir = os.path.join(condition_dir, "raw")
    os.makedirs(condition_raw_dir, exist_ok=True)

    # 1. Check for existing completed trajectory (Idempotent Resumption)
    if not force_rerun:
        existing_traj = find_existing_trajectory_for_seed(condition_raw_dir, task_id, seed)
        if existing_traj:
            try:
                with open(existing_traj, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                meta = saved.get("metadata", {})
                eval_res = meta.get("evaluator_result", {})
                is_success = bool(eval_res.get("success", False))
                term_reason = saved.get("termination_reason") or meta.get("termination_reason", "unknown")
                clean_success = (is_success and term_reason == "finished")
                tokens_info = meta.get("total_tokens", {})
                latency_info = meta.get("total_latency", {})
                interv_info = meta.get("intervention_summary", {})

                return {
                    "condition": condition,
                    "condition_code": cond_code,
                    "task_id": task_id,
                    "seed": seed,
                    "trajectory_id": meta.get("trajectory_id", os.path.basename(existing_traj).replace(".json", "")),
                    "success": is_success,
                    "clean_success": clean_success,
                    "termination_reason": term_reason,
                    "steps": len(saved.get("steps", [])),
                    "elapsed_sec": latency_info.get("total", 0.0),
                    "tokens_total": tokens_info.get("total", 0),
                    "interventions_count": interv_info.get("interventions_triggered", 0),
                    "raw_log_path": existing_traj,
                    "resumed": True
                }
            except Exception as e:
                print(f"[{condition}][s={seed}] Warning: Error reading existing log ({e}). Rerunning.")

    # 2. Set deterministic seed before trial
    set_deterministic_seed(seed)

    # 3. Initialize workspace and tool runtime
    workspace = ControlledWorkspace()
    setup_workspace_for_task(workspace, task)
    tools = Tools(workspace)

    traj_id = f"traj_{condition}_{task_id}_s{seed}_{uuid.uuid4().hex[:6]}"
    exp_id = f"exp_final_{condition}_s{seed}"

    logger = TrajectoryLogger(condition_dir)
    logger.start_trajectory(
        experiment_id=exp_id,
        trajectory_id=traj_id,
        task=task,
        model=getattr(agent_model, "model_id", "qwen-7b")
    )

    handler = create_condition_handler(condition)
    agent = QwenLiveAgent(agent_model, temperature=0.7)
    agent.reset()
    if handler is not None:
        handler.reset()

    logger.metadata["condition"] = condition
    logger.metadata["condition_code"] = cond_code
    logger.metadata["supervisory_control"] = (handler is not None)
    logger.metadata["controller_type"] = handler.__class__.__name__ if handler else None
    logger.metadata["seed"] = seed

    start_time = time.time()

    def on_step_callback(step_num: int, step_data: Dict[str, Any], log: Any):
        if git_sync is not None:
            git_sync.sync_step(step_num, traj_id, condition, log)

    try:
        termination_reason = run_agent_loop(
            task=task,
            tools=tools,
            logger=logger,
            agent_step_fn=agent.step,
            budget=step_budget,
            intervention_handler=handler,
            on_step_completed=on_step_callback
        )
    except Exception as e:
        print(f"[{condition}][s={seed}] Error executing task '{task_id}': {e}")
        workspace.cleanup()
        raise

    elapsed_sec = round(time.time() - start_time, 2)

    # 4. Programmatic Evaluation
    evaluator = Evaluator()
    eval_result = evaluator.evaluate(task, workspace)

    try:
        final_env_state = workspace.snapshot("final_state")
    except Exception:
        final_env_state = None

    logger.finish_trajectory(eval_result, termination_reason, final_env_state=final_env_state)
    logger.save()

    raw_path = logger.get_filepath()
    is_success = bool(eval_result.get("success", False))
    clean_success = (is_success and termination_reason == "finished")

    # 5. Enrich metadata with token and overhead summaries
    tokens_total = 0
    interventions_count = 0
    if raw_path and os.path.exists(raw_path):
        try:
            with open(raw_path, "r", encoding="utf-8") as f:
                saved = json.load(f)

            if hasattr(handler, "get_intervention_summary"):
                summary = handler.get_intervention_summary()
                saved["metadata"]["intervention_summary"] = summary
                interventions_count = summary.get("interventions_triggered", 0)

            if hasattr(handler, "get_computational_overhead_summary"):
                saved["metadata"]["overhead_summary"] = handler.get_computational_overhead_summary()

            tokens_total = saved.get("metadata", {}).get("total_tokens", {}).get("total", 0)

            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump(saved, f, indent=2)
        except Exception as e:
            print(f"[{condition}][s={seed}] Warning: Failed to enrich trajectory metadata: {e}")

    workspace.cleanup()

    # 6. Real-time Git Commit & Push
    if git_sync and raw_path:
        git_sync.sync_task_completion(
            task_id=f"{condition}/{task_id}_s{seed}",
            success=clean_success,
            log_file_path=raw_path
        )

    return {
        "condition": condition,
        "condition_code": cond_code,
        "task_id": task_id,
        "seed": seed,
        "trajectory_id": traj_id,
        "success": is_success,
        "clean_success": clean_success,
        "termination_reason": termination_reason,
        "steps": len(logger.steps),
        "elapsed_sec": elapsed_sec,
        "tokens_total": tokens_total,
        "interventions_count": interventions_count,
        "raw_log_path": raw_path,
        "resumed": False
    }


def main():
    parser = argparse.ArgumentParser(description="Phase Improve Final Validation Sprint: Matched Execution Harness")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--mode", type=str, choices=["validation", "main", "all"], default="main")
    parser.add_argument("--conditions", type=str, default="supervised_improved,unassisted,fixed_step,reactive_rule",
                        help="Comma-separated conditions or 'all'")
    parser.add_argument("--seeds", type=str, default="42,123,999",
                        help="Comma-separated random seeds (default: 42,123,999)")
    parser.add_argument("--step-budget", type=int, default=10)
    parser.add_argument("--github-token", type=str, default=None)
    parser.add_argument("--no-git-sync", action="store_true")
    parser.add_argument("--force-rerun", action="store_true", help="Rerun even if completed log exists")
    parser.add_argument("--dry-run-model", action="store_true", help="Use MockAgentModel for fast local pipeline test")
    args = parser.parse_args()

    env_info = check_kaggle_environment()

    # Resolve output directory
    if args.output_dir:
        output_dir = os.path.abspath(args.output_dir)
    elif env_info["is_kaggle"]:
        output_dir = "/kaggle/working/predictivehorizonagents/results/phase_improve/final_validation"
    else:
        output_dir = os.path.join(PROJECT_ROOT, "results", "phase_improve", "final_validation")

    os.makedirs(output_dir, exist_ok=True)

    # Initialize Git Sync
    git_sync = None
    if not args.no_git_sync:
        git_sync = GitSyncManager(
            repo_root=PROJECT_ROOT,
            branch="main",
            push_every_step=True
        )
        if args.github_token:
            git_sync.configure_auth(token=args.github_token)

    # Parse seeds and conditions
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.conditions == "all":
        conditions = DEFAULT_CONDITIONS
    else:
        conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]

    # Load tasks
    tasks = get_final_validation_tasks(args.mode)

    total_runs = len(conditions) * len(seeds) * len(tasks)

    print("=" * 76)
    print("PHASE IMPROVE — FINAL VALIDATION SPRINT: MATCHED MULTI-SEED HARNESS")
    print("=" * 76)
    print(f"Target Model:      {args.model}")
    print(f"Execution Mode:    {args.mode}")
    print(f"Benchmark Tasks:   {len(tasks)} tasks")
    print(f"Random Seeds:      {seeds} ({len(seeds)} seeds)")
    print(f"Conditions:        {conditions} ({len(conditions)} conditions)")
    print(f"Total Cohort Size: {len(tasks) * len(seeds)} matched instances x {len(conditions)} = {total_runs} episodes")
    print(f"Step Budget:       {args.step_budget} steps/episode")
    print(f"Output Directory:  {output_dir}")
    print(f"Git Sync Active:   {git_sync is not None and git_sync.is_active()}")
    print("\nEnvironment Preflight Audit:")
    for k, v in env_info.items():
        print(f"  - {k}: {v}")

    # Load Model
    if args.dry_run_model:
        print("\n[Dry Run] Initializing MockAgentModel...")
        agent_model = MockAgentModel(model_id="mock-qwen-7b")
    else:
        print(f"\nLoading model '{args.model}'...")
        agent_model = AgentModel(model_id=args.model)
        load_in_4bit = bool(env_info["cuda_available"])
        try:
            agent_model.load(load_in_4bit=load_in_4bit)
        except Exception as e:
            print(f"\nFATAL: Failed to load model '{args.model}': {e}")
            sys.exit(1)

    all_results: Dict[str, List[Dict[str, Any]]] = {cond: [] for cond in conditions}
    completed_counter = 0

    # Execute across conditions, seeds, and tasks
    for cond in conditions:
        cond_display, cond_code = get_condition_display_code(cond)
        print("\n" + "=" * 76)
        print(f"STARTING {cond_display.upper()} [{cond_code}]: '{cond}' ({len(tasks) * len(seeds)} episodes)")
        print("=" * 76)

        for seed in seeds:
            print(f"\n--- Condition '{cond}' | Random Seed: {seed} ---")
            for idx, task in enumerate(tasks, start=1):
                completed_counter += 1
                task_id = task["task_id"]
                prefix = f"[{completed_counter}/{total_runs}][{cond}][s={seed}] Task {idx}/{len(tasks)}: '{task_id}'"

                res = run_single_matched_trial(
                    condition=cond,
                    task=task,
                    seed=seed,
                    agent_model=agent_model,
                    output_dir=output_dir,
                    step_budget=args.step_budget,
                    git_sync=git_sync,
                    force_rerun=args.force_rerun
                )
                all_results[cond].append(res)

                status_str = "CLEAN PASS" if res["clean_success"] else ("STATE MATCH" if res["success"] else "FAIL")
                res_flag = "[RESUMED] " if res.get("resumed") else ""
                print(f"{prefix} -> {res_flag}[{status_str}] Term: {res['termination_reason']} | Steps: {res['steps']} | Latency: {res['elapsed_sec']}s")

    # Serialize results to JSON
    summary_path = os.path.join(output_dir, "final_validation_results.json")
    summary_payload = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": args.model,
            "mode": args.mode,
            "seeds": seeds,
            "conditions": conditions,
            "total_episodes": total_runs,
            "step_budget": args.step_budget,
            "environment": env_info
        },
        "condition_results": all_results
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    # Output Execution Summary
    print("\n" + "=" * 76)
    print("PHASE IMPROVE FINAL VALIDATION SPRINT: BENCHMARK SUMMARY")
    print("=" * 76)
    for cond, runs in all_results.items():
        clean_passes = sum(1 for r in runs if r["clean_success"])
        state_matches = sum(1 for r in runs if r["success"])
        total = len(runs)
        clean_rate = (clean_passes / total * 100) if total > 0 else 0.0
        state_rate = (state_matches / total * 100) if total > 0 else 0.0
        avg_latency = (sum(r["elapsed_sec"] for r in runs) / total) if total > 0 else 0.0
        avg_tokens = (sum(r.get("tokens_total", 0) for r in runs) / total) if total > 0 else 0.0
        print(f"{cond:22s} | Clean Pass: {clean_passes:2d}/{total} ({clean_rate:5.1f}%) | State Match: {state_matches:2d}/{total} ({state_rate:5.1f}%) | Latency: {avg_latency:5.1f}s | Tokens: {avg_tokens:6.0f}")

    if git_sync:
        git_sync.push_summary(
            summary_file_path=summary_path,
            commit_message="Phase Improve Final Validation Sprint: Execution Complete"
        )

    print(f"\nArtifacts saved to: {output_dir}")
    print("Final Validation Execution Finished Successfully.")


if __name__ == "__main__":
    main()
