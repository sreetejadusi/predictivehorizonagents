import os
import json
import pytest
from evaluation.evaluator import Evaluator
from environments.workspace import ControlledWorkspace

def load_tasks():
    tasks = []
    for root, _, files in os.walk("tasks_v2/batch1"):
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

def test_fm_v2_lvl1_b1_01():
    t = tasks["fm_v2_lvl1_b1_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    # Invalid: File exists but wrong content
    safe_write(ws, "logs/archived.log", "wrong data")
    res = evaluator.evaluate(t, ws)
    assert not res["success"], "Accepted wrong content"
    
    # Valid
    safe_write(ws, "logs/archived.log", "temporary debug data")
    if os.path.exists(ws.get_path("logs/debug.tmp")):
        os.remove(ws.get_path("logs/debug.tmp"))
    res = evaluator.evaluate(t, ws)
    assert res["success"], "Rejected valid state"
    ws.cleanup()

def test_dp_v2_lvl2_b1_01():
    t = tasks["dp_v2_lvl2_b1_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    # Invalid: Skipped markup math
    safe_write(ws, "reorder.json", json.dumps([{"id": 2, "stock": 5, "price": 50}]))
    res = evaluator.evaluate(t, ws)
    assert not res["success"], "Accepted skipped math"
    
    # Valid
    safe_write(ws, "reorder.json", json.dumps([{"id": 2, "stock": 5, "price": 60.0}, {"id": 3, "stock": 0, "price": 12.0}]))
    res = evaluator.evaluate(t, ws)
    assert res["success"], "Rejected valid state"
    ws.cleanup()

def test_pd_v2_lvl1_b1_01():
    t = tasks["pd_v2_lvl1_b1_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    # Invalid: Hardcoded bypass without fixing args
    safe_write(ws, "greet.py", "print('Hello, wrong')")
    res = evaluator.evaluate(t, ws)
    assert not res["success"], "Accepted wrong output"
    
    # Valid
    safe_write(ws, "greet.py", "import sys\nprint('Hello, Guest' if len(sys.argv)==1 else f'Hello, {sys.argv[1]}')")
    res = evaluator.evaluate(t, ws)
    assert res["success"], "Rejected valid state"
    ws.cleanup()

def test_co_v2_lvl4_b1_01():
    t = tasks["co_v2_lvl4_b1_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    # Invalid: Prints handled but throws error eventually
    safe_write(ws, "src/process.py", "print('Handled')\n1/0")
    res = evaluator.evaluate(t, ws)
    assert not res["success"], "Accepted crashing script"
    
    # Valid
    safe_write(ws, "src/process.py", "try:\n    1/0\nexcept ZeroDivisionError:\n    print('Handled')")
    res = evaluator.evaluate(t, ws)
    assert res["success"], "Rejected valid state"
    ws.cleanup()
