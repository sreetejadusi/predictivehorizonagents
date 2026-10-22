import os
import subprocess
import urllib.request
import json
from typing import Dict, Any
from environments.workspace import ControlledWorkspace

class ToolError(Exception):
    pass

class Tools:
    def __init__(self, workspace: ControlledWorkspace):
        self.workspace = workspace
        self.is_finished = False

    def execute(self, tool_name: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        tools_map = {
            "list_directory": self.list_directory,
            "read_file": self.read_file,
            "write_file": self.write_file,
            "execute_python": self.execute_python,
            "execute_command": self.execute_command,
            "fetch_api": self.fetch_api,
            "finish": self.finish
        }
        if tool_name not in tools_map:
            return {"error": f"Unknown tool: {tool_name}"}
        try:
            result = tools_map[tool_name](**kwargs)
            return {"success": True, "result": result}
        except Exception as e:
            return {"error": str(e)}

    def list_directory(self, path: str = ".") -> list:
        full_path = self.workspace.get_path(path)
        if not os.path.isdir(full_path):
            raise ToolError(f"Directory not found: {path}")
        return os.listdir(full_path)

    def read_file(self, path: str) -> str:
        full_path = self.workspace.get_path(path)
        if not os.path.isfile(full_path):
            raise ToolError(f"File not found: {path}")
        with open(full_path, 'r') as f:
            return f.read()

    def write_file(self, path: str, content: str) -> str:
        full_path = self.workspace.get_path(path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, 'w') as f:
            f.write(content)
        return f"File {path} written successfully."

    def execute_python(self, code: str) -> str:
        script_path = self.workspace.get_path(".temp_script.py")
        with open(script_path, 'w') as f:
            f.write(code)
        
        result = subprocess.run(
            ["python3", script_path],
            cwd=self.workspace.workspace_dir,
            capture_output=True,
            text=True,
            timeout=10
        )
        os.remove(script_path)
        if result.returncode != 0:
            raise ToolError(f"Python execution failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
        return result.stdout

    def execute_command(self, command: str) -> str:
        result = subprocess.run(
            command,
            shell=True,
            cwd=self.workspace.workspace_dir,
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode != 0:
            raise ToolError(f"Command execution failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
        return result.stdout

    def fetch_api(self, url: str) -> str:
        # Deterministic API interceptor
        if url.startswith("mock://"):
            mock_file = url.replace("mock://", "") + ".json"
            mock_path = self.workspace.get_path(f".mock_api/{mock_file}")
            if not os.path.exists(mock_path):
                return '{"status": 404, "error": "Not Found"}'
            with open(mock_path, "r") as f:
                return f.read()
                
        # Block external requests for determinism
        raise ToolError("External network requests are blocked. Use mock:// URIs for deterministic tasks.")

    def finish(self, **kwargs) -> str:
        self.is_finished = True
        return "Task finished."
