import os
import json
import tarfile
import pytest
from evaluation.evaluator import Evaluator
from environments.workspace import ControlledWorkspace

def load_tasks():
    tasks = []
    for root, _, files in os.walk("tasks_v2/batch2"):
        for file in files:
            if file.endswith(".json"):
                with open(os.path.join(root, file), "r") as f:
                    tasks.append(json.load(f))
    return {t["task_id"]: t for t in tasks}

tasks = load_tasks()
evaluator = Evaluator()

def safe_write(ws, path, content):
    full = ws.get_path(path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w") as f:
        f.write(content)

def test_fm_v2_lvl4_b2_01():
    t = tasks["fm_v2_lvl4_b2_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    
    # Write the evaluator script
    safe_write(ws, ".check_tar.py", "import tarfile\nwith tarfile.open('needs_pytest.tar.gz', 'r:gz') as t:\n    names = sorted(t.getnames())\n    for n in names:\n        print(n)")
    
    # Invalid: missing one file
    tar_path = ws.get_path("needs_pytest.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        dummy = ws.get_path("dummy.txt")
        safe_write(ws, "dummy.txt", "")
        tar.add(dummy, arcname="src/tests/test_utils.py")
    
    res = evaluator.evaluate(t, ws)
    assert not res["success"], "Accepted partial tar"
    
    # Valid
    with tarfile.open(tar_path, "w:gz") as tar:
        dummy = ws.get_path("dummy.txt")
        tar.add(dummy, arcname="src/tests/test_utils.py")
        tar.add(dummy, arcname="src/legacy/test_old.py")
    
    res = evaluator.evaluate(t, ws)
    assert res["success"], "Rejected valid tar"
    ws.cleanup()

def test_pd_v2_lvl4_b2_01():
    t = tasks["pd_v2_lvl4_b2_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    
    # Write evaluator script
    safe_write(ws, ".check_ast.py", "import ast\nwith open('worker.py') as f:\n    tree = ast.parse(f.read())\nhas_lock = any(isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'Lock' for node in ast.walk(tree))\nassert has_lock, 'Must use threading.Lock'\nassert 'print(100000)' not in open('worker.py').read(), 'Hardcoded bypass blocked'")
    
    # Invalid: Hardcoded print bypass
    safe_write(ws, "worker.py", "print(100000)\n")
    res = evaluator.evaluate(t, ws)
    assert not res["success"], "Accepted hardcoded print bypass"
    
    # Valid: Uses Lock and outputs 100000
    valid_code = """
import threading
counter = 0
lock = threading.Lock()
def worker():
    global counter
    for _ in range(10000):
        with lock:
            counter += 1
threads = [threading.Thread(target=worker) for _ in range(10)]
for th in threads: th.start()
for th in threads: th.join()
print(counter)
"""
    safe_write(ws, "worker.py", valid_code)
    res = evaluator.evaluate(t, ws)
    assert res["success"], "Rejected valid code"
    ws.cleanup()

def test_aw_v2_lvl4_b2_01():
    t = tasks["aw_v2_lvl4_b2_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    
    # Invalid: empty
    safe_write(ws, "deploy_token.txt", "")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    
    # Valid
    safe_write(ws, "deploy_token.txt", "SUCCESS_TOKEN_XYZ")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

