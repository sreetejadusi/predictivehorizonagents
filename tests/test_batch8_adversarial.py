import os
import json
import pytest
from evaluation.evaluator import Evaluator
from environments.workspace import ControlledWorkspace

def load_tasks():
    tasks = []
    for root, _, files in os.walk("tasks_v2/batch8"):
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

def test_fm_v2_lvl2_b8_01():
    t = tasks["fm_v2_lvl2_b8_01"]
    
    ws = setup_ws(t)
    # Invalid: Appends to EVERYTHING including md
    safe_write(ws, "docs/a.txt", "File A\nCONFIDENTIAL")
    safe_write(ws, "docs/b.txt", "File B\nLine 2\nCONFIDENTIAL")
    safe_write(ws, "docs/sub/d.txt", "File D\nCONFIDENTIAL")
    safe_write(ws, "docs/c.md", "Not a txt\nCONFIDENTIAL")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    # Valid
    safe_write(ws, "docs/a.txt", "File A\nCONFIDENTIAL")
    safe_write(ws, "docs/b.txt", "File B\nLine 2\nCONFIDENTIAL")
    safe_write(ws, "docs/sub/d.txt", "File D\nCONFIDENTIAL")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_fm_v2_lvl4_b8_01():
    t = tasks["fm_v2_lvl4_b8_01"]
    
    ws = setup_ws(t)
    import tarfile
    # Invalid: packs .py files too
    with tarfile.open(ws.get_path("logs.tar.gz"), "w:gz") as z:
        z.add(ws.get_path("project/main.py"), arcname="project/main.py")
        z.add(ws.get_path("project/logs/app.log"), arcname="project/logs/app.log")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    # Valid
    with tarfile.open(ws.get_path("logs.tar.gz"), "w:gz") as z:
        z.add(ws.get_path("project/logs/app.log"), arcname="project/logs/app.log")
        z.add(ws.get_path("project/src/db.log"), arcname="project/src/db.log")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_dp_v2_lvl3_b8_01():
    t = tasks["dp_v2_lvl3_b8_01"]
    
    ws = setup_ws(t)
    # Invalid: doesn't exclude banned
    safe_write(ws, "filter_users.py", "import csv\nout=open('active_users.csv', 'w')\nfor i, row in enumerate(csv.reader(open('users.csv'))):\n  if i==0 or int(row[2])>18:\n    out.write(','.join(row)+'\\n')\nout.close()")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    # Valid
    valid_code = "import csv, json\n"
    valid_code += "b = set(json.load(open('banned.json')))\n"
    valid_code += "out = open('active_users.csv', 'w')\n"
    valid_code += "for i, row in enumerate(csv.reader(open('users.csv'))):\n"
    valid_code += "  if i == 0:\n"
    valid_code += "    out.write(','.join(row)+'\\n')\n"
    valid_code += "  else:\n"
    valid_code += "    if int(row[2]) > 18 and int(row[0]) not in b:\n"
    valid_code += "      out.write(','.join(row)+'\\n')\n"
    valid_code += "out.close()\n"
    safe_write(ws, "filter_users.py", valid_code)
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_pd_v2_lvl4_b8_01():
    t = tasks["pd_v2_lvl4_b8_01"]
    
    ws = setup_ws(t)
    # Invalid: ignores tracking visited causing cycle error
    safe_write(ws, "tree_search.py", "def dfs(node, target):\n    if node['val'] == target: return True\n    for child in node.get('children', []):\n        if dfs(child, target): return True\n    return False\n")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    ws.cleanup()
    
    ws = setup_ws(t)
    # Valid: DFS with visited set
    safe_write(ws, "tree_search.py", "def dfs(node, target, visited=None):\n    if visited is None: visited = set()\n    if id(node) in visited: return False\n    visited.add(id(node))\n    if node['val'] == target: return True\n    for child in node.get('children', []):\n        if dfs(child, target, visited): return True\n    return False\n")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

