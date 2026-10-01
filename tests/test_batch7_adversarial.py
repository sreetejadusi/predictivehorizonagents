import os
import json
import pytest
from evaluation.evaluator import Evaluator
from environments.workspace import ControlledWorkspace

def load_tasks():
    tasks = []
    for root, _, files in os.walk("tasks_v2/batch7"):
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

def test_fm_v2_lvl3_b7_01():
    t = tasks["fm_v2_lvl3_b7_01"]
    
    ws = setup_ws(t)
    safe_write(ws, "deprecated/utils.old", t["initial_workspace_state"]["files"]["src/utils.py"])
    safe_write(ws, "deprecated/legacy.old", t["initial_workspace_state"]["files"]["src/auth/legacy.py"])
    # Not deleted from src
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    safe_write(ws, "deprecated/utils.old", t["initial_workspace_state"]["files"]["src/utils.py"])
    safe_write(ws, "deprecated/legacy.old", t["initial_workspace_state"]["files"]["src/auth/legacy.py"])
    os.remove(ws.get_path("src/utils.py"))
    os.remove(ws.get_path("src/auth/legacy.py"))
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_dp_v2_lvl2_b7_01():
    t = tasks["dp_v2_lvl2_b7_01"]
    
    ws = setup_ws(t)
    safe_write(ws, "summarize.py", "import json\njson.dump({'US': 125, 'EU': 50}, open('summary.json', 'w'))")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    safe_write(ws, "summarize.py", "import json\nd = json.load(open('sales.json'))\nres={}\nfor i in d:\n  res[i['region']] = res.get(i['region'],0)+i['amount']\njson.dump(res, open('summary.json','w'))")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_pd_v2_lvl3_b7_01():
    t = tasks["pd_v2_lvl3_b7_01"]
    
    ws = setup_ws(t)
    safe_write(ws, "retry.py", "def retry(max_retries):\n    def decorator(func):\n        def wrapper(*args, **kwargs):\n            for _ in range(max_retries):\n                try: return func(*args, **kwargs)\n                except Exception: pass\n            return func(*args, **kwargs)\n        return wrapper\n    return decorator")
    # Captures broad Exception instead of ValueError
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    safe_write(ws, "retry.py", "def retry(max_retries):\n    def decorator(func):\n        def wrapper(*args, **kwargs):\n            for _ in range(max_retries):\n                try: return func(*args, **kwargs)\n                except ValueError: pass\n            return func(*args, **kwargs)\n        return wrapper\n    return decorator")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

