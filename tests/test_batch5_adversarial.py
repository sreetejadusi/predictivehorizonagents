import os
import json
import pytest
from evaluation.evaluator import Evaluator
from environments.workspace import ControlledWorkspace

def load_tasks():
    tasks = []
    for root, _, files in os.walk("tasks_v2/batch5"):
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

def test_fm_v2_lvl1_b5_01():
    t = tasks["fm_v2_lvl1_b5_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    
    # Invalid: just copied it
    safe_write(ws, "workspace/assets/img/logo.png", "PNG_DATA")
    safe_write(ws, "logo.png", "PNG_DATA")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    
    # Valid
    os.remove(ws.get_path("logo.png"))
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_pd_v2_lvl3_b5_01():
    t = tasks["pd_v2_lvl3_b5_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    
    safe_write(ws, ".eval.py", t["initial_workspace_state"]["files"][".eval.py"])
    
    # Invalid: regular for loop
    safe_write(ws, "data_cleaner.py", "data=['1.5','2.0','N/A','3.5','invalid']\ncleaned=[]\nfor x in data:\n  try: cleaned.append(float(x))\n  except: pass\nprint(cleaned)\n")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    
    # Valid: function filter in comprehension
    valid = "data=['1.5','2.0','N/A','3.5','invalid']\ndef safe(x):\n  try: return float(x)\n  except: return None\ncleaned=[safe(x) for x in data if safe(x) is not None]\nprint(cleaned)"
    safe_write(ws, "data_cleaner.py", valid)
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_co_v2_lvl4_b5_01():
    t = tasks["co_v2_lvl4_b5_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    
    # Invalid: hardcoded wrong PID
    safe_write(ws, "resolved.txt", "100")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    
    # Valid
    safe_write(ws, "resolved.txt", "9182374")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

