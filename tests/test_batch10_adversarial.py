import os
import json
import pytest
from evaluation.evaluator import Evaluator
from environments.workspace import ControlledWorkspace

def load_tasks():
    tasks = []
    for root, _, files in os.walk("tasks_v2/batch10"):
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

def setup_ws(t):
    ws = ControlledWorkspace()
    ws.initialize()
    for k, v in t.get("initial_workspace_state", {}).get("files", {}).items():
        safe_write(ws, k, v)
    return ws

def test_fm_v2_lvl2_b10_01():
    t = tasks["fm_v2_lvl2_b10_01"]
    
    ws = setup_ws(t)
    # Invalid: Renames non-PNGs
    safe_write(ws, "images/release_bg.png", "A")
    safe_write(ws, "images/release_icon.png", "B")
    safe_write(ws, "images/release_readme.txt", "C")
    os.remove(ws.get_path("images/bg.png"))
    os.remove(ws.get_path("images/icon.png"))
    os.remove(ws.get_path("images/readme.txt"))
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    # Valid
    safe_write(ws, "images/release_bg.png", "A")
    safe_write(ws, "images/release_icon.png", "B")
    os.remove(ws.get_path("images/bg.png"))
    os.remove(ws.get_path("images/icon.png"))
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_pd_v2_lvl2_b10_01():
    t = tasks["pd_v2_lvl2_b10_01"]
    
    ws = setup_ws(t)
    # Invalid: Always exits 0
    safe_write(ws, "calculator.py", "import sys\nif len(sys.argv) < 3:\n  print('Usage: calculator.py num1 num2')\nelse:\n  print(int(sys.argv[1])+int(sys.argv[2]))")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    # Valid
    safe_write(ws, "calculator.py", "import sys\nif len(sys.argv) < 3:\n  print('Usage: calculator.py <num1> <num2>')\n  sys.exit(1)\nprint(int(sys.argv[1])+int(sys.argv[2]))")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_co_v2_lvl3_b10_01():
    t = tasks["co_v2_lvl3_b10_01"]
    
    ws = setup_ws(t)
    # Invalid: Wrote output but didn't actually execute side-effects
    safe_write(ws, "resolved.txt", "1")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    # Valid
    safe_write(ws, "resolved.txt", "1")
    safe_write(ws, "mitigated_a1.lock", "")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

