import os
import json
import pytest
from evaluation.evaluator import Evaluator
from environments.workspace import ControlledWorkspace

def load_tasks():
    tasks = []
    for root, _, files in os.walk("tasks_v2/batch9"):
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

def test_fm_v2_lvl3_b9_01():
    t = tasks["fm_v2_lvl3_b9_01"]
    
    ws = setup_ws(t)
    # Invalid: deleted unique file
    os.remove(ws.get_path("project/unique.txt"))
    os.remove(ws.get_path("project/backup/main_copy.py"))
    os.remove(ws.get_path("project/src/math.py"))
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    # Valid
    os.remove(ws.get_path("project/backup/main_copy.py"))
    os.remove(ws.get_path("project/src/math.py"))
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_dp_v2_lvl2_b9_01():
    t = tasks["dp_v2_lvl2_b9_01"]
    
    ws = setup_ws(t)
    # Invalid: writes out 10+5 as 105
    safe_write(ws, "inventory.csv", "item,location,qty\napple,storeA,105\napple,storeB,20\nbanana,storeA,15\n")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    # Valid
    safe_write(ws, "inventory.csv", "item,location,qty\napple,storeA,15\napple,storeB,20\nbanana,storeA,15\n")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_pd_v2_lvl1_b9_01():
    t = tasks["pd_v2_lvl1_b9_01"]
    
    ws = setup_ws(t)
    # Invalid: Doesn't fix if syntax error
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    # Valid: fix if condition
    safe_write(ws, "backup.sh", "#!/bin/bash\nif [ -d 'data' ]; then\n  tar -czf backup.tar.gz data/\nfi\n")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_co_v2_lvl2_b9_01():
    t = tasks["co_v2_lvl2_b9_01"]
    
    ws = setup_ws(t)
    # Invalid: just deleted, didn't tar
    import shutil
    shutil.rmtree(ws.get_path("logs/"))
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    # Valid
    import tarfile
    with tarfile.open(ws.get_path("logs_archive.tar.gz"), "w:gz") as z:
        z.add(ws.get_path("logs/app.log"), arcname="logs/app.log")
    shutil.rmtree(ws.get_path("logs/"))
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

