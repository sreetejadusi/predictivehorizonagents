#!/usr/bin/env python3
"""
Phase Improve — Combined Stages 4, 5, and 6: Benchmark Execution Harness.

Executes controlled, reproducible live-model comparisons using Qwen/Qwen2.5-7B-Instruct
on Kaggle GPU (or local preflight dry run) to evaluate the Improved Supervisory Controller
against the original controller and baselines:
  Condition A: Standard Agent Baseline (BASE_0_NO_INT)
  Condition B: Proposed Original Controller (POL_ADAPT_RISK_GATED)
  Condition B*: Proposed Improved Controller (POL_IMPROVED_RISK_GATED)
  Condition C: Fixed-Step Intervention Baseline (BASE_1_FIXED_STEP3)
  Condition D: Reactive Rule-Based Baseline (BASE_2_REACTIVE)

Features:
- Incremental per-step Git commit and push (GitSyncManager)
- Crash recovery and idempotent resumption
- Option to reuse verified Stage 2/3 baselines to minimize Kaggle GPU consumption
- Strict separation between clean goal finish and state match on budget exhaustion
- Complete trajectory metadata, token counts, operational horizon, and latency recording
"""

import argparse
import glob
import json
import os
import shutil
import sys
import tarfile
import time
import uuid
from typing import Dict, Any, List, Optional, Tuple

# Ensure repository root is on path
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
    ReactiveRuleInterventionHandler,
    StaticPredictionInterventionHandler
)
from experiments.model_bridge import AgentModel
from experiments.git_sync import GitSyncManager


BENCHMARK_TASK_SPECS = [
    ("file_manipulation", "file_manipulation_lvl1_01"),
    ("file_manipulation", "file_manipulation_lvl1_02"),
    ("file_manipulation", "file_manipulation_lvl2_01"),
    ("data_processing", "data_processing_lvl1_01"),
    ("data_processing", "data_processing_lvl2_01"),
    ("programming_debugging", "programming_debugging_lvl1_01"),
    ("programming_debugging", "programming_debugging_lvl2_01"),
    ("composite", "composite_lvl1_01"),
    ("composite", "composite_lvl2_01"),
    ("api_workflows", "api_workflows_lvl1_01")
]


def check_kaggle_environment() -> Dict[str, Any]:
    """Inspects the execution environment and reports hardware/framework readiness."""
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


def load_task_by_id(category: str, task_id: str) -> Optional[Dict[str, Any]]:
    """Loads a specific task definition from the tasks directory."""
    path = os.path.join(PROJECT_ROOT, "tasks", category, f"{task_id}.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def get_stage4_6_tasks(mode: str = "main") -> List[Dict[str, Any]]:
    """Loads tasks for Stage 4-6 execution.

    mode == 'validation' returns 2 pilot tasks.
    mode == 'main' or 'all' returns the full 10-task benchmark suite.
    """
    if mode == "validation":
        specs = BENCHMARK_TASK_SPECS[:2]
    else:
        specs = BENCHMARK_TASK_SPECS

    tasks = []
    for cat, tid in specs:
        t = load_task_by_id(cat, tid)
        if t:
            tasks.append(t)
        else:
            raise FileNotFoundError(f"Required task not found: {cat}/{tid}")
    return tasks


def create_condition_handler(condition: str) -> Optional[InterventionHandler]:
    """Factory creating the designated supervisory or baseline handler."""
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
        raise ValueError(f"Unknown condition: '{condition}'")


def get_condition_display_code(condition: str) -> Tuple[str, str]:
    """Returns condition display name and protocol identifier code."""
    mapping = {
        "unassisted": ("Condition A", "BASE_0_NO_INT"),
        "supervised_original": ("Condition B", "POL_ADAPT_RISK_GATED"),
        "supervised_improved": ("Condition B*", "POL_IMPROVED_RISK_GATED"),
        "fixed_step": ("Condition C", "BASE_1_FIXED_STEP3"),
        "reactive_rule": ("Condition D", "BASE_2_REACTIVE")
    }
    return mapping.get(condition, (condition, condition.upper()))


def find_existing_trajectory(condition_raw_dir: str, task_id: str) -> Optional[str]:
    """Checks if a valid completed trajectory exists for this task under this condition."""
    pattern = os.path.join(condition_raw_dir, f"*{task_id}*.json")
    matches = glob.glob(pattern)
    for m in matches:
        try:
            with open(m, "r", encoding="utf-8") as f:
                data = json.load(f)
            meta = data.get("metadata", {})
            if meta.get("evaluator_result") is not None or "termination_reason" in data:
                return m
        except Exception:
            continue
    return None


class QwenLiveAgent:
    """Wraps AgentModel to maintain conversation history and produce structured actions."""

    def __init__(self, agent_model: AgentModel, temperature: float = 0.7):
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
    """Prepares and populates an isolated workspace for task execution."""
    workspace.reset()
    init_state = task.get("initial_workspace_state", {})
    files = init_state.get("files", {})

    for rel_path, content in files.items():
        full_path = workspace.get_path(rel_path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)

    return workspace.snapshot("initial_clean_state")


def run_condition_trial(
    condition: str,
    task: Dict[str, Any],
    agent_model: AgentModel,
    output_dir: str,
    step_budget: int = 10,
    seed: int = 42,
    git_sync: Optional[GitSyncManager] = None,
    reuse_stage23: bool = True
) -> Dict[str, Any]:
    """Executes a single task under the specified experimental condition."""
    task_id = task.get("task_id", "unknown_task")
    cond_display, cond_code = get_condition_display_code(condition)
    condition_raw_dir = os.path.join(output_dir, condition, "raw")
    os.makedirs(condition_raw_dir, exist_ok=True)

    # 1. Check if already completed under current output directory
    existing_traj = find_existing_trajectory(condition_raw_dir, task_id)
    if existing_traj:
        print(f"[{condition}] Task '{task_id}' already completed at '{existing_traj}'. Resuming from disk.")
        try:
            with open(existing_traj, "r", encoding="utf-8") as f:
                saved = json.load(f)
            meta = saved.get("metadata", {})
            eval_res = meta.get("evaluator_result", {})
            is_success = bool(eval_res.get("success", False))
            term_reason = saved.get("termination_reason") or meta.get("termination_reason", "unknown")
            clean_success = (is_success and term_reason == "finished")
            return {
                "condition": condition,
                "condition_code": cond_code,
                "task_id": task_id,
                "trajectory_id": meta.get("trajectory_id", os.path.basename(existing_traj).replace(".json", "")),
                "success": is_success,
                "clean_success": clean_success,
                "termination_reason": term_reason,
                "steps": len(saved.get("steps", [])),
                "elapsed_sec": meta.get("total_latency", {}).get("total", 0.0),
                "raw_log_path": existing_traj,
                "resumed": True
            }
        except Exception as e:
            print(f"[{condition}] Warning: failed to parse existing log ({e}). Rerunning.")

    # 2. Check if can be reused from Stage 2/3 (for baseline conditions)
    stage23_cond_map = {
        "unassisted": "unassisted",
        "supervised_original": "supervised",
        "fixed_step": "fixed_step",
        "reactive_rule": "reactive_rule"
    }
    if reuse_stage23 and condition in stage23_cond_map:
        s23_cond = stage23_cond_map[condition]
        s23_dir = os.path.join(PROJECT_ROOT, "results", "phase_improve", "stage2_3", s23_cond, "raw")
        s23_match = find_existing_trajectory(s23_dir, task_id)
        if s23_match:
            print(f"[{condition}] Reusing verified Stage 2/3 trajectory for '{task_id}' from '{s23_match}'.")
            dest_file = os.path.join(condition_raw_dir, os.path.basename(s23_match))
            shutil.copy2(s23_match, dest_file)
            with open(dest_file, "r", encoding="utf-8") as f:
                saved = json.load(f)
            meta = saved.get("metadata", {})
            eval_res = meta.get("evaluator_result", {})
            is_success = bool(eval_res.get("success", False))
            term_reason = saved.get("termination_reason") or meta.get("termination_reason", "unknown")
            clean_success = (is_success and term_reason == "finished")
            return {
                "condition": condition,
                "condition_code": cond_code,
                "task_id": task_id,
                "trajectory_id": meta.get("trajectory_id", os.path.basename(dest_file).replace(".json", "")),
                "success": is_success,
                "clean_success": clean_success,
                "termination_reason": term_reason,
                "steps": len(saved.get("steps", [])),
                "elapsed_sec": meta.get("total_latency", {}).get("total", 0.0),
                "raw_log_path": dest_file,
                "resumed": True
            }

    # 3. Fresh execution of task
    workspace = ControlledWorkspace()
    setup_workspace_for_task(workspace, task)
    tools = Tools(workspace)

    traj_id = f"traj_{condition}_{task_id}_{uuid.uuid4().hex[:6]}"
    exp_id = f"exp_stage4_6_{condition}"

    logger = TrajectoryLogger(condition_raw_dir)
    logger.start_trajectory(
        experiment_id=exp_id,
        trajectory_id=traj_id,
        task=task,
        model=agent_model.model_id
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
        print(f"[{condition}] Error executing task '{task_id}': {e}")
        workspace.cleanup()
        raise

    elapsed_sec = round(time.time() - start_time, 2)

    # 4. Rigorous evaluation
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

    # Update metadata in trajectory file with controller overhead if available
    if raw_path and os.path.exists(raw_path):
        try:
            with open(raw_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if hasattr(handler, "get_intervention_summary"):
                saved["metadata"]["intervention_summary"] = handler.get_intervention_summary()
            if hasattr(handler, "get_computational_overhead_summary"):
                saved["metadata"]["overhead_summary"] = handler.get_computational_overhead_summary()

            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump(saved, f, indent=2)
        except Exception as e:
            print(f"[{condition}] Warning: failed to append evaluation metadata: {e}")

    workspace.cleanup()

    # Final git commit of this task
    if git_sync and raw_path:
        git_sync.sync_task_completion(
            task_id=f"{condition}/{task_id}",
            success=is_success,
            log_file_path=raw_path
        )

    return {
        "condition": condition,
        "condition_code": cond_code,
        "task_id": task_id,
        "trajectory_id": traj_id,
        "success": is_success,
        "clean_success": clean_success,
        "termination_reason": termination_reason,
        "steps": len(logger.steps),
        "elapsed_sec": elapsed_sec,
        "raw_log_path": raw_path,
        "resumed": False
    }


def main():
    parser = argparse.ArgumentParser(description="Phase Improve Stage 4-6 Execution Harness")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--mode", type=str, choices=["validation", "main", "all"], default="main")
    parser.add_argument("--conditions", type=str, default="supervised_improved,supervised_original,unassisted",
                        help="Comma-separated conditions or 'all'")
    parser.add_argument("--step-budget", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--github-token", type=str, default=None)
    parser.add_argument("--no-git-sync", action="store_true")
    parser.add_argument("--dry-run-model", action="store_true", help="Use mock model for local workflow verification")
    parser.add_argument("--no-reuse-stage23", action="store_true", help="Do not reuse Stage 2/3 trajectories for baselines")
    args = parser.parse_args()

    env_info = check_kaggle_environment()

    # Output directory
    if args.output_dir:
        output_dir = os.path.abspath(args.output_dir)
    elif env_info["is_kaggle"]:
        output_dir = "/kaggle/working/predictivehorizonagents/results/phase_improve/stage4_6"
    else:
        output_dir = os.path.join(PROJECT_ROOT, "results", "phase_improve", "stage4_6")

    os.makedirs(output_dir, exist_ok=True)

    # Git Sync Setup
    git_sync = None
    if not args.no_git_sync:
        git_sync = GitSyncManager(
            repo_root=PROJECT_ROOT,
            branch="main",
            push_every_step=True
        )
        if args.github_token:
            git_sync.configure_auth(token=args.github_token)

    print("=" * 72)
    print("PHASE IMPROVE — STAGES 4, 5, 6: BENCHMARK HARNESS WITH GIT SYNC")
    print("=" * 72)
    print(f"Target Model: {args.model}")
    print(f"Execution Mode: {args.mode}")
    print(f"Step Budget: {args.step_budget}")
    print(f"Output Directory: {output_dir}")
    print(f"Git Sync Enabled: {git_sync is not None and git_sync.is_active()}")
    print("\nEnvironment Preflight Audit:")
    for k, v in env_info.items():
        print(f"  - {k}: {v}")

    # Load tasks
    tasks = get_stage4_6_tasks(args.mode)
    print(f"\nLoaded {len(tasks)} benchmark tasks.")

    # Determine conditions to evaluate
    if args.conditions == "all":
        conditions = ["supervised_improved", "supervised_original", "unassisted", "fixed_step", "reactive_rule"]
    else:
        conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]

    print(f"Conditions to execute: {conditions}")

    # Model initialization
    if args.dry_run_model:
        from experiments.model_bridge import MockAgentModel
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

    reuse_stage23 = not args.no_reuse_stage23
    all_results: Dict[str, List[Dict[str, Any]]] = {}

    for cond in conditions:
        cond_display, cond_code = get_condition_display_code(cond)
        print("\n" + "=" * 72)
        print(f"STARTING {cond_display.upper()}: '{cond}' ({len(tasks)} tasks)")
        print("=" * 72)

        cond_results = []
        for idx, task in enumerate(tasks, start=1):
            task_id = task["task_id"]
            print(f"[{cond}] Task {idx}/{len(tasks)}: '{task_id}'...")
            res = run_condition_trial(
                condition=cond,
                task=task,
                agent_model=agent_model,
                output_dir=output_dir,
                step_budget=args.step_budget,
                seed=args.seed,
                git_sync=git_sync,
                reuse_stage23=reuse_stage23
            )
            cond_results.append(res)
            status_str = "CLEAN PASS" if res["clean_success"] else ("STATE MATCH" if res["success"] else "FAIL")
            print(f"  -> [{status_str}] Termination: {res['termination_reason']} | Steps: {res['steps']} | Time: {res['elapsed_sec']}s")

        all_results[cond] = cond_results

    # Save summary results JSON
    summary_path = os.path.join(output_dir, "stage4_6_evaluation_results.json")
    summary_payload = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": args.model,
            "mode": args.mode,
            "step_budget": args.step_budget,
            "seed": args.seed,
            "environment": env_info
        },
        "condition_results": all_results
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    # Print Final Summary Table
    print("\n" + "=" * 72)
    print("PHASE IMPROVE STAGE 4-6 BENCHMARK EXECUTION SUMMARY")
    print("=" * 72)
    for cond, runs in all_results.items():
        clean_passes = sum(1 for r in runs if r["clean_success"])
        state_matches = sum(1 for r in runs if r["success"])
        total = len(runs)
        print(f"{cond:22s} | Clean Pass: {clean_passes}/{total} ({clean_passes/total*100:.1f}%) | State Match: {state_matches}/{total} ({state_matches/total*100:.1f}%)")

    if git_sync:
        git_sync.push_summary(
            summary_file_path=summary_path,
            commit_message="Phase Improve Stage 4-6 Benchmark Complete"
        )

    print("\nBenchmark Execution Complete.")


if __name__ == "__main__":
    main()
