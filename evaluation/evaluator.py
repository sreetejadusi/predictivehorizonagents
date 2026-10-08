import os
import json
import subprocess
import re
from typing import Dict, Any

class Evaluator:
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}

    def evaluate(self, task: Dict[str, Any], workspace) -> Dict[str, Any]:
        eval_proc = task.get("evaluation_procedure", {})
        rules = eval_proc.get("rules", [])
        
        success = True
        failures = []
        
        for rule in rules:
            rule_type = rule.get("type")
            try:
                if rule_type == "file_exists":
                    path = workspace.get_path(rule["path"])
                    if not os.path.exists(path):
                        success = False
                        failures.append(f"File missing: {rule['path']}")
                elif rule_type == "file_missing":
                    path = workspace.get_path(rule["path"])
                    if os.path.exists(path):
                        success = False
                        failures.append(f"File should be missing but exists: {rule['path']}")
                elif rule_type == "file_content_regex":
                    path = workspace.get_path(rule["path"])
                    if not os.path.exists(path):
                        success = False
                        failures.append(f"File missing for regex: {rule['path']}")
                        continue
                    with open(path, "r") as f:
                        content = f.read()
                        if not re.search(rule["pattern"], content):
                            success = False
                            failures.append(f"Regex pattern missing in {rule['path']}")
                elif rule_type == "json_equals":
                    path = workspace.get_path(rule["path"])
                    if not os.path.exists(path):
                        success = False
                        failures.append(f"JSON missing: {rule['path']}")
                        continue
                    with open(path, "r") as f:
                        data = json.load(f)
                    if data != rule["expected"]:
                        success = False
                        failures.append(f"JSON content mismatch in {rule['path']}")
                elif rule_type == "python_execution_passes":
                    path = workspace.get_path(rule["path"])
                    result = subprocess.run(["python3", path], capture_output=True, cwd=workspace.workspace_dir, timeout=10)
                    if result.returncode != 0:
                        success = False
                        failures.append(f"Script {rule['path']} failed with rc {result.returncode}")
                elif rule_type == "python_execution_output_matches":
                    path = workspace.get_path(rule["path"])
                    result = subprocess.run(["python3", path], capture_output=True, cwd=workspace.workspace_dir, text=True, timeout=10)
                    if result.returncode != 0 or result.stdout.strip() != rule["expected_output"]:
                        success = False
                        failures.append(f"Script output mismatch or failure.")
                else:
                    success = False
                    failures.append(f"Unknown evaluator rule type: {rule_type}")
            except Exception as e:
                success = False
                failures.append(f"Evaluation error on rule {rule_type}: {str(e)}")
                
        return {
            "success": success and len(rules) > 0,
            "partial_completion": not success and len(failures) < len(rules) and len(rules) > 1,
            "failure_information": failures
        }
