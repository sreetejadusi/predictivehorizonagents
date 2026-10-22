#!/usr/bin/env python3
"""
Phase Improve — Combined Stage 2 & 3: Comparative Benchmarking Harness.

Executes controlled, reproducible live-model comparisons using Qwen/Qwen2.5-7B-Instruct
on Kaggle GPU (or local preflight dry run) across up to 5 experimental conditions:
  Condition A: Standard Agent Baseline (BASE_0_NO_INT)
  Condition B: Proposed Supervisory Controller (POL_ADAPT_RISK_GATED)
  Condition C: Fixed-Step Intervention Baseline (BASE_1_FIXED_STEP3)
  Condition D: Reactive Rule-Based Baseline (BASE_2_REACTIVE)
  Condition E: Static Prediction Baseline (BASE_3_STATIC_PREDICTOR)

Features:
- Incremental per-step Git commit and push (GitSyncManager)
- Crash recovery and idempotent resumption
- Strict separation between clean goal finish and state match on budget exhaustion
- Complete trajectory metadata, token counts, and latency recording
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
from agents.interventions import RiskGatedSupervisoryController, InterventionHandler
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


def get_stage2_3_tasks(mode: str = "main") -> List[Dict[str, Any]]:
    """Loads tasks for Stage 2/3 execution.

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

    return tasks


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


def setup_workspace_for_task(workspace: ControlledWorkspace, task: Dict[str, Any]):
    """Resets workspace and populates initial files defined in task."""
    workspace.reset()
    for rel_path, content in task.get("initial_workspace_state", {}).get("files", {}).items():
        abs_p = workspace.get_path(rel_path)
        os.makedirs(os.path.dirname(abs_p), exist_ok=True)
        with open(abs_p, "w", encoding="utf-8") as f:
            f.write(content)


def create_condition_handler(condition_code: str) -> Tuple[str, Optional[InterventionHandler]]:
    """Factory creating the appropriate intervention handler for each condition code."""
    c = condition_code.upper()
    if c in ["A", "BASE_0", "UNASSISTED"]:
        return "unassisted", None
    elif c in ["B", "POL_ADAPT", "SUPERVISED"]:
        ctrl = RiskGatedSupervisoryController(
            tau_immin=0.50,
            tau_reassess=0.65,
            tau_plan=0.70,
            tau_halt=0.90,
            max_interventions=2,
            cooldown_steps=2
        )
        return "supervised", ctrl
    elif c in ["C", "FIXED", "BASE_1"]:
        return "fixed_step", FixedStepInterventionHandler(injection_step=3)
    elif c in ["D", "REACTIVE", "BASE_2"]:
        return "reactive_rule", ReactiveRuleInterventionHandler(repetition_threshold=3, max_interventions=2, cooldown_steps=2)
    elif c in ["E", "STATIC", "BASE_3"]:
        return "static_predictor", StaticPredictionInterventionHandler(risk_threshold=0.50, max_interventions=2, cooldown_steps=2)
    else:
        raise ValueError(f"Unknown condition code: {condition_code}")


def run_condition_trial(
    condition_code: str,
    agent_model: AgentModel,
    tasks: List[Dict[str, Any]],
    output_dir: str,
    execution_budget: int = 10,
    seed: int = 42,
    git_sync: Optional[GitSyncManager] = None
) -> List[Dict[str, Any]]:
    """Executes all tasks for a specific experimental condition."""
    cond_name, handler = create_condition_handler(condition_code)
    cond_dir = os.path.join(output_dir, cond_name)
    os.makedirs(os.path.join(cond_dir, "raw"), exist_ok=True)

    logger = TrajectoryLogger(cond_dir)
    evaluator = Evaluator()
    workspace = ControlledWorkspace()
    agent = QwenLiveAgent(agent_model, temperature=0.7)

    # Resume support: scan existing evaluated tasks
    completed_tasks = GitSyncManager.get_completed_tasks(cond_dir)

    results = []
    print(f"\n{'='*72}\nSTARTING CONDITION {condition_code}: '{cond_name}' ({len(tasks)} tasks)\n{'='*72}")

    for i, task in enumerate(tasks):
        task_id = task.get("task_id", f"task_{i+1}")

        # Idempotent Resume: Skip task if already completed
        if task_id in completed_tasks:
            comp = completed_tasks[task_id]
            print(f"[{cond_name}] [RESUMED] Task {i+1}/{len(tasks)}: '{task_id}' already finished. Skipping.")
            results.append({
                "condition": cond_name,
                "condition_code": condition_code,
                "task_id": task_id,
                "trajectory_id": comp["trajectory_id"],
                "success": comp["success"],
                "clean_success": (comp["success"] and comp["termination_reason"] == "finished"),
                "termination_reason": comp["termination_reason"],
                "steps": comp["total_steps"],
                "elapsed_sec": 0.0,
                "raw_log_path": comp["filepath"],
                "resumed": True
            })
            continue

        traj_id = f"traj_{cond_name}_{task_id}_{uuid.uuid4().hex[:6]}"
        print(f"[{cond_name}] Task {i+1}/{len(tasks)}: '{task_id}' (Trajectory: {traj_id})...")

        setup_workspace_for_task(workspace, task)
        tools = Tools(workspace)
        agent.reset()
        if handler is not None:
            handler.reset()

        logger.start_trajectory(
            experiment_id=f"exp_stage2_3_{cond_name}",
            trajectory_id=traj_id,
            task=task,
            model=agent_model.model_id
        )
        logger.metadata["condition"] = cond_name
        logger.metadata["condition_code"] = condition_code
        logger.metadata["supervisory_control"] = (handler is not None)
        logger.metadata["controller_type"] = handler.__class__.__name__ if handler else None
        logger.metadata["seed"] = seed

        def on_step_callback(step_num: int, step_data: Dict[str, Any], log: Any):
            if git_sync is not None:
                git_sync.sync_step(step_num, traj_id, cond_name, log)

        start_time = time.time()
        termination_reason = run_agent_loop(
            task=task,
            tools=tools,
            logger=logger,
            agent_step_fn=agent.step,
            budget=execution_budget,
            intervention_handler=handler,
            on_step_completed=on_step_callback
        )
        elapsed_sec = time.time() - start_time

        eval_result = evaluator.evaluate(task, workspace)
        try:
            final_env_state = workspace.snapshot("final_state")
        except Exception:
            final_env_state = None

        logger.finish_trajectory(eval_result, termination_reason, final_env_state=final_env_state)
        logger.save()

        # Count interventions and blocked calls
        interventions_applied = [
            s.get("intervention", {})
            for s in logger.steps
            if s.get("intervention", {}).get("action_id", "ACT_0") != "ACT_0"
        ]
        blocked_calls = sum(1 for s in logger.steps if s.get("intervention", {}).get("blocked", False))

        # Push completed trajectory to GitHub
        raw_fp = os.path.join(cond_dir, "raw", f"{traj_id}.json")
        if git_sync is not None:
            git_sync.sync_trajectory_finish(
                traj_id, task_id, cond_name,
                eval_result.get("success", False), logger
            )

        clean_success = (eval_result.get("success", False) and termination_reason == "finished")
        loose_success = eval_result.get("success", False)

        entry = {
            "condition": cond_name,
            "condition_code": condition_code,
            "task_id": task_id,
            "trajectory_id": traj_id,
            "success": loose_success,
            "clean_success": clean_success,
            "termination_reason": termination_reason,
            "steps": len(logger.steps),
            "interventions_count": len(interventions_applied),
            "blocked_calls": blocked_calls,
            "elapsed_sec": round(elapsed_sec, 3),
            "raw_log_path": raw_fp,
            "resumed": False
        }
        results.append(entry)
        status_tag = "CLEAN PASS" if clean_success else ("STATE PASS" if loose_success else "FAIL")
        print(f"  -> [{status_tag}] Termination: {termination_reason} | Steps: {len(logger.steps)} | Interv: {len(interventions_applied)} | Time: {elapsed_sec:.2f}s")
        workspace.cleanup()

    return results


def package_stage2_3_results(base_output_dir: str) -> str:
    """Packages all raw trajectories and metadata into a tarball."""
    tarball_name = "kaggle_stage2_3_results.tar.gz"
    if os.path.exists("/kaggle/working"):
        dest_path = os.path.join("/kaggle/working", tarball_name)
    else:
        dest_path = os.path.join(base_output_dir, tarball_name)

    with tarfile.open(dest_path, "w:gz") as tar:
        tar.add(base_output_dir, arcname=os.path.basename(base_output_dir))

    print(f"\nArtifact packaging complete: '{dest_path}' ({os.path.getsize(dest_path) / 1024:.1f} KB)")
    return dest_path


def main():
    parser = argparse.ArgumentParser(description="Phase Improve Stage 2/3 Benchmark Harness")
    parser.add_argument("--mode", choices=["all", "main", "validation", "dry_run"], default="main")
    parser.add_argument("--conditions", nargs="+", default=["A", "B", "C", "D"], help="Conditions to run (e.g. A B C D)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=os.path.join(PROJECT_ROOT, "results", "phase_improve", "stage2_3"))
    parser.add_argument("--precision", choices=["4bit", "16bit"], default="4bit")
    parser.add_argument("--git_sync", action="store_true", default=True, help="Enable automatic git commit and push")
    parser.add_argument("--no_git_sync", dest="git_sync", action="store_false")
    parser.add_argument("--github_token", type=str, default=None)
    args = parser.parse_args()

    print("=" * 72)
    print("PHASE IMPROVE — STAGE 2 & 3: CONTROLLED LIVE-MODEL BENCHMARK")
    print("=" * 72)
    print(f"Target Model: {args.model}")
    print(f"Execution Mode: {args.mode}")
    print(f"Conditions: {args.conditions}")
    print(f"Step Budget: {args.budget}")
    print(f"Seed: {args.seed}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Git Sync Enabled: {args.git_sync}")

    # 1. Initialize Git Sync
    git_sync = None
    if args.git_sync:
        git_sync = GitSyncManager(repo_root=PROJECT_ROOT, push_every_step=True)
        git_sync.configure_auth(token=args.github_token)

    # 2. Environment Preflight
    env_info = check_kaggle_environment()
    print("\nEnvironment Preflight Audit:")
    for k, v in env_info.items():
        print(f"  - {k}: {v}")

    tasks = get_stage2_3_tasks(mode=args.mode)
    print(f"\nLoaded {len(tasks)} benchmark tasks for mode '{args.mode}':")
    for t in tasks:
        print(f"  - [{t.get('category')}] {t.get('task_id')}: {t.get('task_instruction', '')[:55]}...")

    if args.mode == "dry_run":
        print("\n[DRY RUN] Verifying condition handlers, tasks, workspace, and git sync...")
        for c in args.conditions:
            name, h = create_condition_handler(c)
            print(f"  Condition {c} -> {name}: {h.__class__.__name__ if h else 'None'}")
        ws = ControlledWorkspace()
        ws.initialize()
        ws.cleanup()
        print("Dry run verification passed. Ready for GPU execution.")
        return

    # 3. Model Loading
    agent_model = AgentModel(args.model)
    load_in_4bit = (args.precision == "4bit")
    try:
        agent_model.load(load_in_4bit=load_in_4bit)
    except Exception as e:
        print(f"\nFATAL: Failed to load model '{args.model}': {e}")
        print("On non-GPU machines, run with --mode dry_run or execute in Kaggle GPU notebook.")
        sys.exit(1)

    all_condition_results = {}

    # 4. Execute Benchmark Across Conditions
    for cond in args.conditions:
        c_res = run_condition_trial(
            condition_code=cond,
            agent_model=agent_model,
            tasks=tasks,
            output_dir=args.output_dir,
            execution_budget=args.budget,
            seed=args.seed,
            git_sync=git_sync
        )
        all_condition_results[cond] = c_res

    # 5. Compile and Save Summary JSON
    summary = {
        "metadata": {
            "phase": "Phase Improve — Stage 2 & 3",
            "model": args.model,
            "precision": args.precision,
            "budget": args.budget,
            "seed": args.seed,
            "environment": env_info,
            "tasks_count": len(tasks),
            "conditions_evaluated": args.conditions
        },
        "condition_results": all_condition_results
    }
    summary_path = os.path.join(args.output_dir, "main_evaluation_results.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nConsolidated Stage 2/3 results saved to: {summary_path}")

    # 6. Packaging & Final Push
    package_stage2_3_results(args.output_dir)
    if git_sync is not None:
        git_sync.commit_and_push([summary_path], "Update Stage 2/3 main evaluation results JSON")

    print("\nStage 2 & 3 execution complete. All trajectories recorded and pushed to GitHub.")


if __name__ == "__main__":
    main()
