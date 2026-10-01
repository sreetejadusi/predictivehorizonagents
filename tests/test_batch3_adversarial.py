import os
import json
import pytest
from evaluation.evaluator import Evaluator
from environments.workspace import ControlledWorkspace

def load_tasks():
    tasks = []
    for root, _, files in os.walk("tasks_v2/batch3"):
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

def test_dp_v2_lvl2_b3_01():
    t = tasks["dp_v2_lvl2_b3_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    
    # write eval script
    safe_write(ws, ".check_csv.py", t["initial_workspace_state"]["files"][".check_csv.py"])
    
    # invalid: wrong math
    safe_write(ws, "bonus.csv", "id,name,active,salary\n1,Alice,true,100000\n3,Charlie,true,50000\n")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    
    # valid
    safe_write(ws, "bonus.csv", "id,name,active,salary\n1,Alice,true,105000\n3,Charlie,true,52500\n")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_pd_v2_lvl3_b3_01():
    t = tasks["pd_v2_lvl3_b3_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    
    # write eval script
    safe_write(ws, ".eval.py", t["initial_workspace_state"]["files"][".eval.py"])
    
    # invalid (doesn't strip comments)
    safe_write(ws, "parser.py", "def parse_config(path):\n    cfg={}\n    with open(path) as f:\n        for line in f:\n            if '=' in line:\n                k,v=line.split('=',1)\n                cfg[k.strip()] = v.strip()\n    return cfg")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    
    # valid
    safe_write(ws, "parser.py", "def parse_config(path):\n    cfg={}\n    with open(path) as f:\n        for line in f:\n            if '=' in line:\n                k,v=line.split('=',1)\n                v=v.split('#',1)[0]\n                cfg[k.strip()] = v.strip()\n    return cfg")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_co_v2_lvl4_b3_01():
    t = tasks["co_v2_lvl4_b3_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    
    # write eval script
    safe_write(ws, ".eval_db.py", t["initial_workspace_state"]["files"][".eval_db.py"])
    
    # invalid: syntax error
    safe_write(ws, "backup.sql", "INSERT INTO users VALUES (99, 'Bob'")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    
    # valid
    safe_write(ws, "backup.sql", "CREATE TABLE users (id INT, name VARCHAR);\nINSERT INTO users VALUES (1, 'Alice'), (99, 'Bob'), (100, 'Charlie');\n")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

