import os
import json
import pytest
from evaluation.evaluator import Evaluator
from environments.workspace import ControlledWorkspace

def load_tasks():
    tasks = []
    for root, _, files in os.walk("tasks_v2/batch6"):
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

def test_fm_v2_lvl2_b6_01():
    t = tasks["fm_v2_lvl2_b6_01"]
    
    ws = setup_ws(t)
    safe_write(ws, "archive/sys.old", "A")
    safe_write(ws, "archive/db.old", "C")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    safe_write(ws, "archive/sys.old", "A")
    safe_write(ws, "archive/db.old", "C")
    os.remove(ws.get_path("logs/2021/sys.old"))
    os.remove(ws.get_path("logs/2022/db.old"))
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_dp_v2_lvl3_b6_01():
    t = tasks["dp_v2_lvl3_b6_01"]
    
    ws = setup_ws(t)
    safe_write(ws, "merge_sort.py", "with open('merged.txt', 'w') as f: f.write('1\\n2\\n3\\n4\\n5\\n')")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    safe_write(ws, "merge_sort.py", "a=open('listA.txt').read().split()\nb=open('listB.txt').read().split()\nres=sorted([int(x) for x in a+b if x])\nwith open('merged.txt','w') as f:\n  for x in res: f.write(str(x)+'\\n')")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_pd_v2_lvl2_b6_01():
    t = tasks["pd_v2_lvl2_b6_01"]
    
    ws = setup_ws(t)
    safe_write(ws, "matrix_math.py", "print('[[1, 3], [2, 4]]')")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    safe_write(ws, "matrix_math.py", "def transpose(m):\n    return [[m[i][j] for i in range(len(m))] for j in range(len(m[0]))]\nprint(transpose([[1,2], [3,4]]))")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

