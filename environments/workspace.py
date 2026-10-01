import os
import shutil
import tempfile

class ControlledWorkspace:
    def __init__(self, template_dir=None):
        self.template_dir = template_dir
        self.workspace_dir = None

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

    def cleanup(self):
        if self.workspace_dir and os.path.exists(self.workspace_dir):
            shutil.rmtree(self.workspace_dir)
            self.workspace_dir = None
