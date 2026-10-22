import os
import shutil
import tempfile
from typing import List, Optional

class ControlledWorkspace:
    def __init__(self, template_dir=None):
        self.template_dir = template_dir
        self.workspace_dir = None
        self._snapshots = {}

    def initialize(self):
        self.workspace_dir = tempfile.mkdtemp(prefix="agent_workspace_")
        if self.template_dir and os.path.exists(self.template_dir):
            shutil.copytree(self.template_dir, self.workspace_dir, dirs_exist_ok=True)
        return self.workspace_dir

    def reset(self):
        self.cleanup()
        return self.initialize()

    def get_path(self, rel_path):
        if not self.workspace_dir:
            raise ValueError("Workspace not initialized.")
        path = os.path.abspath(os.path.join(self.workspace_dir, rel_path))
        if not path.startswith(os.path.abspath(self.workspace_dir)):
            raise ValueError(f"Path {rel_path} escapes workspace.")
        return path

    def snapshot(self, checkpoint_id: str) -> str:
        """Creates an isolated file-level snapshot of the current workspace directory."""
        if not self.workspace_dir or not os.path.exists(self.workspace_dir):
            raise ValueError("Workspace not initialized.")
        if checkpoint_id in self._snapshots and os.path.exists(self._snapshots[checkpoint_id]):
            shutil.rmtree(self._snapshots[checkpoint_id])

        snapshot_dir = tempfile.mkdtemp(prefix=f"snapshot_{checkpoint_id}_")
        shutil.copytree(self.workspace_dir, snapshot_dir, dirs_exist_ok=True)
        self._snapshots[checkpoint_id] = snapshot_dir
        return snapshot_dir

    def restore(self, checkpoint_id: str) -> str:
        """Restores the workspace state to the state captured in the specified snapshot."""
        if checkpoint_id not in self._snapshots:
            raise KeyError(f"Snapshot '{checkpoint_id}' not found.")
        if not self.workspace_dir or not os.path.exists(self.workspace_dir):
            raise ValueError("Workspace not initialized.")

        snapshot_dir = self._snapshots[checkpoint_id]
        if not os.path.exists(snapshot_dir):
            raise FileNotFoundError(f"Snapshot directory {snapshot_dir} does not exist.")

        # Wipe current workspace directory contents
        for item in os.listdir(self.workspace_dir):
            item_path = os.path.join(self.workspace_dir, item)
            if os.path.isdir(item_path):
                shutil.rmtree(item_path)
            else:
                os.remove(item_path)

        # Copy back all files and directories from snapshot
        shutil.copytree(snapshot_dir, self.workspace_dir, dirs_exist_ok=True)
        return self.workspace_dir

    def has_snapshot(self, checkpoint_id: str) -> bool:
        """Checks if a snapshot with the given checkpoint_id exists."""
        return checkpoint_id in self._snapshots and os.path.exists(self._snapshots[checkpoint_id])

    def list_snapshots(self) -> List[str]:
        """Returns a list of all existing snapshot checkpoint IDs."""
        return [cid for cid, sdir in self._snapshots.items() if os.path.exists(sdir)]

    def cleanup(self):
        """Cleans up the workspace directory and all associated snapshots."""
        if self.workspace_dir and os.path.exists(self.workspace_dir):
            shutil.rmtree(self.workspace_dir)
            self.workspace_dir = None
        for snap_dir in list(self._snapshots.values()):
            if os.path.exists(snap_dir):
                shutil.rmtree(snap_dir)
        self._snapshots.clear()
