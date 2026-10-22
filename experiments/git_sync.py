"""Git Synchronization and Crash Recovery Module for Kaggle / Cloud Execution.

Provides automatic git commit and push functionality after every step or trajectory,
plus idempotent task-level crash recovery so interrupted runs seamlessly resume.

Features:
- Configures git remote credentials using GITHUB_TOKEN (via Kaggle Secrets, env var, or explicit arg).
- Commits and pushes trajectory JSON files at step-level and trajectory-level.
- Automatically detects completed tasks on disk to avoid duplicate work upon restart.
- Handles remote conflicts gracefully with automatic 'git pull --rebase' before retrying.
- Fail-safe: git network or push failures log warnings without crashing agent execution.
"""

import glob
import json
import os
import subprocess
import sys
import time
from typing import Dict, Any, List, Optional, Set


class GitSyncManager:
    """Manages real-time git commits and pushes for model execution progress."""

    def __init__(
        self,
        repo_root: Optional[str] = None,
        branch: str = "main",
        enabled: bool = True,
        push_every_step: bool = True,
        repo_slug: str = "sreetejadusi/predictivehorizonagents",
        user_name: str = "Sree Teja Dusi",
        user_email: str = "sreetejadusi@gmail.com",
        **kwargs
    ):
        actual_root = repo_root or kwargs.get("repo_dir")
        self.repo_root = actual_root or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.branch = branch
        self.enabled = enabled
        self.push_every_step = push_every_step
        self.repo_slug = repo_slug
        self.user_name = user_name
        self.user_email = user_email
        self._is_git_repo = os.path.exists(os.path.join(self.repo_root, ".git"))

        token = kwargs.get("github_token") or kwargs.get("token")
        if token:
            self.configure_auth(token)

        if not self._is_git_repo:
            print(f"[GitSyncManager] Note: '{self.repo_root}' is not a git repository. Git sync disabled.")
            self.enabled = False

    def is_active(self) -> bool:
        """Returns True if git sync is enabled and operating on a valid git repository."""
        return self.enabled and self._is_git_repo

    def configure_remote_with_token(self, token: Optional[str] = None) -> bool:
        """Alias for configure_auth."""
        return self.configure_auth(token)

    def _run_git(self, args: List[str], check: bool = True, timeout: int = 45) -> subprocess.CompletedProcess:
        """Runs a git command in the repository root directory."""
        return subprocess.run(
            ["git"] + args,
            cwd=self.repo_root,
            capture_output=True,
            text=True,
            check=check,
            timeout=timeout
        )

    def configure_auth(self, token: Optional[str] = None) -> bool:
        """Configures git remote URL with personal access token for push authentication.

        Discovers token from:
        1. Explicit parameter `token`
        2. Environment variable GITHUB_TOKEN
        3. Kaggle Secrets UserSecretsClient().get_secret("GITHUB_TOKEN")
        """
        if not self.enabled:
            return False

        # 1. Discover token
        discovered_token = token or os.environ.get("GITHUB_TOKEN")
        if not discovered_token:
            try:
                from kaggle_secrets import UserSecretsClient
                discovered_token = UserSecretsClient().get_secret("GITHUB_TOKEN")
                if discovered_token:
                    print("[GitSyncManager] Successfully loaded GITHUB_TOKEN from Kaggle Secrets.")
            except Exception:
                pass

        # 2. Configure git identity
        try:
            self._run_git(["config", "user.name", self.user_name])
            self._run_git(["config", "user.email", self.user_email])
        except Exception as e:
            print(f"[GitSyncManager] Warning: Failed to set git user config: {e}")

        # 3. Configure authenticated remote URL if token found
        if discovered_token:
            authenticated_url = f"https://{discovered_token}@github.com/{self.repo_slug}.git"
            try:
                self._run_git(["remote", "set-url", "origin", authenticated_url])
                print(f"[GitSyncManager] Remote 'origin' configured for push via GitHub Token.")
                return True
            except Exception as e:
                print(f"[GitSyncManager] Warning: Failed to set remote URL: {e}")
                return False
        else:
            print("[GitSyncManager] Note: No GitHub token found (check Kaggle Secrets or set GITHUB_TOKEN). Push will attempt existing remote credentials.")
            return True

    def commit_and_push(
        self,
        filepaths: List[str],
        commit_message: str,
        max_retries: int = 3
    ) -> bool:
        """Stages specified files, commits them, and pushes to the remote branch.

        Features automatic rebase-pull if the remote has concurrent updates,
        and backoff retries. Never raises exceptions to the caller.
        """
        if not self.enabled:
            return False

        # Verify at least one file exists
        valid_paths = [p for p in filepaths if os.path.exists(p)]
        if not valid_paths:
            return False

        try:
            # 1. Stage files (force-add in case gitignore matches)
            rel_paths = [os.path.relpath(p, self.repo_root) for p in valid_paths]
            self._run_git(["add", "-f"] + rel_paths)

            # 2. Check if there are staged changes
            diff_res = self._run_git(["diff", "--cached", "--quiet"], check=False)
            if diff_res.returncode == 0:
                # No changes staged
                return True

            # 3. Commit
            self._run_git(["commit", "-m", commit_message])
            print(f"[GitSyncManager] Committed: '{commit_message}' ({len(rel_paths)} files)")

            # 4. Push with retry and rebase
            for attempt in range(1, max_retries + 1):
                push_res = self._run_git(["push", "origin", self.branch], check=False)
                if push_res.returncode == 0:
                    print(f"[GitSyncManager] Successfully pushed to origin/{self.branch}.")
                    return True

                print(f"[GitSyncManager] Push attempt {attempt}/{max_retries} failed ({push_res.stderr.strip()[:100]}). Rebase-pulling...")
                try:
                    self._run_git(["pull", "--rebase", "origin", self.branch], check=False)
                except Exception:
                    pass
                time.sleep(2 * attempt)

            print(f"[GitSyncManager] Warning: Push failed after {max_retries} attempts. Changes committed locally.")
            return False

        except subprocess.CalledProcessError as e:
            err_msg = e.stderr.strip() if e.stderr else str(e)
            print(f"[GitSyncManager] Git command failed ({' '.join(e.cmd)}): {err_msg}")
            return False
        except Exception as e:
            print(f"[GitSyncManager] Error during commit_and_push: {e}")
            return False

    def sync_step(
        self,
        step_number: int,
        trajectory_id: str,
        condition: str,
        logger: Any
    ):
        """Callback invoked after every agent step to persist and push progress."""
        # Ensure trajectory is flushed to disk
        logger.save()

        if not self.enabled:
            return

        if self.push_every_step and hasattr(logger, "get_filepath"):
            filepath = logger.get_filepath()
            if filepath and os.path.exists(filepath):
                msg = f"Log step {step_number} for {trajectory_id} [{condition}]"
                self.commit_and_push([filepath], msg)

    def sync_trajectory_finish(
        self,
        trajectory_id: str,
        task_id: str,
        condition: str,
        success: bool,
        logger: Any,
        additional_files: Optional[List[str]] = None
    ) -> bool:
        """Flushes final trajectory, updates summary, and pushes completed status to GitHub."""
        logger.save()

        files_to_sync = []
        if hasattr(logger, "get_filepath"):
            fp = logger.get_filepath()
            if fp and os.path.exists(fp):
                files_to_sync.append(fp)

        if additional_files:
            files_to_sync.extend([f for f in additional_files if os.path.exists(f)])

        status_str = "PASS" if success else "FAIL"
        msg = f"Complete task {task_id} [{condition}] -> {status_str} ({trajectory_id})"
        return self.commit_and_push(files_to_sync, msg)

    def sync_task_completion(
        self,
        task_id: str,
        success: bool,
        log_file_path: Optional[str] = None
    ) -> bool:
        """Alias for task-level completion sync."""
        files = [log_file_path] if (log_file_path and os.path.exists(log_file_path)) else []
        status_str = "PASS" if success else "FAIL"
        msg = f"Complete task {task_id} -> {status_str}"
        return self.commit_and_push(files, msg)

    def push_summary(
        self,
        summary_file_path: str,
        commit_message: str = "Benchmark Execution Complete"
    ) -> bool:
        """Commits and pushes benchmark summary results file."""
        if summary_file_path and os.path.exists(summary_file_path):
            return self.commit_and_push([summary_file_path], commit_message)
        return False

    # -------------------------------------------------------------------------
    # Idempotent Resume and Checkpoint Detection
    # -------------------------------------------------------------------------
    @staticmethod
    def get_completed_tasks(output_dir: str) -> Dict[str, Dict[str, Any]]:
        """Scans trajectory JSON files in output_dir/raw to find all completed tasks.

        A task is considered completed if a trajectory JSON exists, parses cleanly,
        and contains non-null 'evaluator_result'.
        """
        raw_dir = os.path.join(output_dir, "raw")
        if not os.path.exists(raw_dir):
            return {}

        completed = {}
        for json_path in glob.glob(os.path.join(raw_dir, "*.json")):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                meta = data.get("metadata", {})
                task_info = meta.get("task", {})
                task_id = task_info.get("task_id")
                eval_res = meta.get("evaluator_result")

                if task_id and eval_res is not None:
                    completed[task_id] = {
                        "trajectory_id": meta.get("trajectory_id"),
                        "task_id": task_id,
                        "success": meta.get("success", False),
                        "termination_reason": meta.get("termination_reason"),
                        "total_steps": meta.get("total_steps", 0),
                        "filepath": json_path
                    }
            except Exception:
                continue

        return completed

    @classmethod
    def is_task_completed(cls, output_dir: str, task_id: str) -> bool:
        """Returns True if task_id has already been successfully evaluated in output_dir."""
        completed = cls.get_completed_tasks(output_dir)
        return task_id in completed
