#!/usr/bin/env python3
"""
Phase Improve — Stage 1: Kaggle Execution Harness for Real-Model Inference.

Executes genuine Qwen/Qwen2.5-7B-Instruct inference on Kaggle GPU:
1. Verifies GPU environment (CUDA, VRAM, Device).
2. Sets up GitSyncManager for real-time GitHub sync (commits/pushes every step).
3. Supports automatic crash recovery and resume from prior completed tasks.
4. Condition A: Unassisted Baseline (BASE_0_NO_INT) with real tool dispatch.
5. Condition B: Supervised Agent (POL_ADAPT_RISK_GATED) with RiskGatedSupervisoryController.
6. Records exact token usage, model latency, controller latency, and evaluation outcomes.
7. Packages results into a tarball and pushes all outputs to GitHub repository.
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
from agents.interventions import RiskGatedSupervisoryController
from experiments.model_bridge import AgentModel
from experiments.git_sync import GitSyncManager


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


def get_stage1_pilot_tasks() -> List[Dict[str, Any]]:
    """Loads standardized pilot tasks for Stage 1 Kaggle verification.

    Task 1: file_manipulation_lvl1_01 — Renaming .tmp in logs/ to archived.log.
    Task 2: file_manipulation_lvl1_02 — Directory inspection and file cleanup.
    """
    pilot_paths = [
        os.path.join(PROJECT_ROOT, "tasks", "file_manipulation", "file_manipulation_lvl1_01.json"),
        os.path.join(PROJECT_ROOT, "tasks", "file_manipulation", "file_manipulation_lvl1_02.json"),
    ]

    tasks = []
    for p in pilot_paths:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                tasks.append(json.load(f))

    if not tasks:
        # Fallback inline task definition if task files are not found
        tasks = [{
            "task_id": "file_manipulation_lvl1_01",
            "category": "file_manipulation",
            "difficulty": 1,
            "task_instruction": "Inside the 'logs' directory, find the single file with a '.tmp' extension and rename it to 'archived.log'. Then call finish().",
            "initial_workspace_state": {
                "files": {
                    "logs/system.txt": "ok",
                    "logs/debug.tmp": "temporary debug data",
                    "logs/cache.bin": "010101"
                }
            },
            "evaluation_procedure": {
                "rules": [
                    {"type": "file_exists", "path": "logs/archived.log"},
                    {"type": "file_missing", "path": "logs/debug.tmp"}
                ]
            }
        }]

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


def run_unassisted_pilot(
    agent_model: AgentModel,
    tasks: List[Dict[str, Any]],
    output_dir: str,
    execution_budget: int = 10,
    seed: int = 42,
    git_sync: Optional[GitSyncManager] = None
) -> List[Dict[str, Any]]:
    """Runs genuine unassisted Qwen baseline trials with crash recovery and git push."""
    os.makedirs(os.path.join(output_dir, "raw"), exist_ok=True)
    logger = TrajectoryLogger(output_dir)
    evaluator = Evaluator()
    workspace = ControlledWorkspace()
    agent = QwenLiveAgent(agent_model, temperature=0.7)

    # Check for already completed tasks to allow seamless resuming
    completed_tasks = GitSyncManager.get_completed_tasks(output_dir)

    results = []
    for i, task in enumerate(tasks):
        task_id = task.get("task_id", f"task_{i+1}")

        # Idempotent Resume: Skip task if already completed and evaluated
        if task_id in completed_tasks:
            comp = completed_tasks[task_id]
            print(f"\n[Unassisted Baseline] [RESUMED] Task {i+1}/{len(tasks)}: '{task_id}' already completed ({comp['filepath']}). Skipping.")
            results.append({
                "condition": "unassisted",
                "task_id": task_id,
                "trajectory_id": comp["trajectory_id"],
                "success": comp["success"],
                "termination_reason": comp["termination_reason"],
                "steps": comp["total_steps"],
                "elapsed_sec": 0.0,
                "raw_log_path": comp["filepath"],
                "resumed": True
            })
            continue

        traj_id = f"traj_unassisted_{task_id}_{uuid.uuid4().hex[:6]}"
        print(f"\n[Unassisted Baseline] Running Task {i+1}/{len(tasks)}: '{task_id}' (Trajectory: {traj_id})...")

        setup_workspace_for_task(workspace, task)
        tools = Tools(workspace)
        agent.reset()

        logger.start_trajectory(
            experiment_id="exp_stage1_unassisted",
            trajectory_id=traj_id,
            task=task,
            model_id=agent_model.model_id
        )
        logger.metadata["supervisory_control"] = False
        logger.metadata["controller_type"] = None
        logger.metadata["seed"] = seed

        # Step callback for real-time git push
        def on_step_callback(step_num: int, step_data: Dict[str, Any], log: Any):
            if git_sync is not None:
                git_sync.sync_step(step_num, traj_id, "unassisted", log)

        start_time = time.time()
        termination_reason = run_agent_loop(
            task=task,
            tools=tools,
            logger=logger,
            agent_step_fn=agent.step,
            budget=execution_budget,
            intervention_handler=None,  # Strictly unassisted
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

        # Push completed trajectory to GitHub
        if git_sync is not None:
            git_sync.sync_trajectory_finish(
                traj_id, task_id, "unassisted",
                eval_result.get("success", False), logger
            )

        summary_entry = {
            "condition": "unassisted",
            "task_id": task_id,
            "trajectory_id": traj_id,
            "success": eval_result.get("success", False),
            "termination_reason": termination_reason,
            "steps": len(logger.steps),
            "elapsed_sec": round(elapsed_sec, 3),
            "raw_log_path": os.path.join(output_dir, "raw", f"{traj_id}.json"),
            "resumed": False
        }
        results.append(summary_entry)
        print(f"  -> Finished: {termination_reason} | Success: {eval_result.get('success', False)} | Steps: {len(logger.steps)} | Time: {elapsed_sec:.2f}s")
        workspace.cleanup()

    return results


def run_supervised_pilot(
    agent_model: AgentModel,
    tasks: List[Dict[str, Any]],
    output_dir: str,
    execution_budget: int = 10,
    seed: int = 42,
    git_sync: Optional[GitSyncManager] = None
) -> List[Dict[str, Any]]:
    """Runs genuine Qwen trials with RiskGatedSupervisoryController enabled."""
    os.makedirs(os.path.join(output_dir, "raw"), exist_ok=True)
    logger = TrajectoryLogger(output_dir)
    evaluator = Evaluator()
    workspace = ControlledWorkspace()
    agent = QwenLiveAgent(agent_model, temperature=0.7)

    # Initialize frozen supervisory controller
    controller = RiskGatedSupervisoryController(
        tau_immin=0.50,
        tau_reassess=0.65,
        tau_plan=0.70,
        tau_halt=0.90,
        max_interventions=2,
        cooldown_steps=2
    )

    # Check for already completed tasks to allow seamless resuming
    completed_tasks = GitSyncManager.get_completed_tasks(output_dir)

    results = []
    for i, task in enumerate(tasks):
        task_id = task.get("task_id", f"task_{i+1}")

        # Idempotent Resume: Skip task if already completed and evaluated
        if task_id in completed_tasks:
            comp = completed_tasks[task_id]
            print(f"\n[Supervised Controller] [RESUMED] Task {i+1}/{len(tasks)}: '{task_id}' already completed ({comp['filepath']}). Skipping.")
            results.append({
                "condition": "supervised",
                "task_id": task_id,
                "trajectory_id": comp["trajectory_id"],
                "success": comp["success"],
                "termination_reason": comp["termination_reason"],
                "steps": comp["total_steps"],
                "elapsed_sec": 0.0,
                "raw_log_path": comp["filepath"],
                "resumed": True
            })
            continue

        traj_id = f"traj_supervised_{task_id}_{uuid.uuid4().hex[:6]}"
        print(f"\n[Supervised Controller] Running Task {i+1}/{len(tasks)}: '{task_id}' (Trajectory: {traj_id})...")

        setup_workspace_for_task(workspace, task)
        tools = Tools(workspace)
        agent.reset()
        controller.reset()  # Reset state between runs to prevent cross-trajectory leakage

        logger.start_trajectory(
            experiment_id="exp_stage1_supervised",
            trajectory_id=traj_id,
            task=task,
            model_id=agent_model.model_id
        )
        logger.metadata["supervisory_control"] = True
        logger.metadata["controller_type"] = controller.__class__.__name__
        logger.metadata["seed"] = seed

        # Step callback for real-time git push
        def on_step_callback(step_num: int, step_data: Dict[str, Any], log: Any):
            if git_sync is not None:
                git_sync.sync_step(step_num, traj_id, "supervised", log)

        start_time = time.time()
        termination_reason = run_agent_loop(
            task=task,
            tools=tools,
            logger=logger,
            agent_step_fn=agent.step,
            budget=execution_budget,
            intervention_handler=controller,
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

        # Count interventions applied during trajectory
        interventions_applied = [
            s.get("intervention", {})
            for s in logger.steps
            if s.get("intervention", {}).get("action_id", "ACT_0") != "ACT_0"
        ]

        # Push completed trajectory to GitHub
        if git_sync is not None:
            git_sync.sync_trajectory_finish(
                traj_id, task_id, "supervised",
                eval_result.get("success", False), logger
            )

        summary_entry = {
            "condition": "supervised",
            "task_id": task_id,
            "trajectory_id": traj_id,
            "success": eval_result.get("success", False),
            "termination_reason": termination_reason,
            "steps": len(logger.steps),
            "interventions_count": len(interventions_applied),
            "interventions": interventions_applied,
            "elapsed_sec": round(elapsed_sec, 3),
            "raw_log_path": os.path.join(output_dir, "raw", f"{traj_id}.json"),
            "resumed": False
        }
        results.append(summary_entry)
        print(f"  -> Finished: {termination_reason} | Success: {eval_result.get('success', False)} | Steps: {len(logger.steps)} | Interventions: {len(interventions_applied)} | Time: {elapsed_sec:.2f}s")
        workspace.cleanup()

    return results


def package_stage1_results(base_output_dir: str) -> str:
    """Creates a compressed tarball containing all raw trajectories and metadata."""
    tarball_name = "kaggle_stage1_results.tar.gz"
    
    # If running inside Kaggle, write to /kaggle/working/ for instant UI download
    if os.path.exists("/kaggle/working"):
        dest_path = os.path.join("/kaggle/working", tarball_name)
    else:
        dest_path = os.path.join(base_output_dir, tarball_name)

    with tarfile.open(dest_path, "w:gz") as tar:
        tar.add(base_output_dir, arcname=os.path.basename(base_output_dir))

    print(f"\nArtifact packaging complete: '{dest_path}' ({os.path.getsize(dest_path) / 1024:.1f} KB)")
    return dest_path


def main():
    parser = argparse.ArgumentParser(description="Kaggle Stage 1 Execution Harness for Genuine Qwen2.5-7B")
    parser.add_argument("--mode", choices=["all", "unassisted", "supervised", "dry_run"], default="all")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=os.path.join(PROJECT_ROOT, "results", "phase_improve", "stage1"))
    parser.add_argument("--precision", choices=["4bit", "16bit"], default="4bit")
    parser.add_argument("--git_sync", action="store_true", default=True, help="Enable automatic git commit and push")
    parser.add_argument("--no_git_sync", dest="git_sync", action="store_false", help="Disable git push")
    parser.add_argument("--github_token", type=str, default=None, help="GitHub PAT for pushing commits")
    args = parser.parse_args()

    print("=" * 72)
    print("PHASE IMPROVE — STAGE 1: KAGGLE EXECUTION HARNESS WITH GIT SYNC")
    print("=" * 72)
    print(f"Target Model: {args.model}")
    print(f"Execution Mode: {args.mode}")
    print(f"Step Budget: {args.budget}")
    print(f"Seed: {args.seed}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Git Sync Enabled: {args.git_sync}")

    # 1. Initialize Git Sync Manager
    git_sync = None
    if args.git_sync:
        git_sync = GitSyncManager(repo_root=PROJECT_ROOT, push_every_step=True)
        git_sync.configure_auth(token=args.github_token)

    # 2. Environment preflight audit
    env_info = check_kaggle_environment()
    print("\nEnvironment Preflight Audit:")
    for k, v in env_info.items():
        print(f"  - {k}: {v}")

    tasks = get_stage1_pilot_tasks()
    print(f"\nLoaded {len(tasks)} pilot tasks:")
    for t in tasks:
        print(f"  - {t.get('task_id')}: {t.get('task_instruction', '')[:60]}...")

    if args.mode == "dry_run":
        print("\n[DRY RUN] Verifying imports, workspace initialization, and controller wiring without model load...")
        ctrl = RiskGatedSupervisoryController()
        ws = ControlledWorkspace()
        ws.initialize()
        ws.cleanup()
        print("Dry run verification passed. Environment, controller, git sync, and workspace ready.")
        return

    # 3. Model Loading
    agent_model = AgentModel(args.model)
    load_in_4bit = (args.precision == "4bit")
    try:
        agent_model.load(load_in_4bit=load_in_4bit)
    except Exception as e:
        print(f"\nFATAL: Failed to load model '{args.model}': {e}")
        print("If running locally on CPU without PyTorch/CUDA, run in Kaggle with GPU accelerator enabled.")
        sys.exit(1)

    unassisted_results = []
    supervised_results = []

    # 4. Execute Condition 1: Unassisted Baseline
    if args.mode in ["all", "unassisted"]:
        unassisted_dir = os.path.join(args.output_dir, "unassisted")
        unassisted_results = run_unassisted_pilot(
            agent_model=agent_model,
            tasks=tasks,
            output_dir=unassisted_dir,
            execution_budget=args.budget,
            seed=args.seed,
            git_sync=git_sync
        )

    # 5. Execute Condition 2: Supervised Agent
    if args.mode in ["all", "supervised"]:
        supervised_dir = os.path.join(args.output_dir, "supervised")
        supervised_results = run_supervised_pilot(
            agent_model=agent_model,
            tasks=tasks,
            output_dir=supervised_dir,
            execution_budget=args.budget,
            seed=args.seed,
            git_sync=git_sync
        )

    # 6. Save consolidated results JSON
    summary = {
        "metadata": {
            "stage": "Stage 1: Enable Real-Model Execution on Kaggle",
            "model": args.model,
            "precision": args.precision,
            "budget": args.budget,
            "seed": args.seed,
            "environment": env_info
        },
        "unassisted_results": unassisted_results,
        "supervised_results": supervised_results
    }
    summary_path = os.path.join(args.output_dir, "live_inference_results.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nConsolidated stage summary written to: {summary_path}")

    # 7. Package artifacts for Kaggle download and sync summary to GitHub
    tarball = package_stage1_results(args.output_dir)
    if git_sync is not None:
        git_sync.commit_and_push([summary_path], "Update live inference results summary JSON")

    print(f"\nStage 1 execution complete. Output tarball: '{tarball}'. All progress pushed to GitHub.")


if __name__ == "__main__":
    main()
