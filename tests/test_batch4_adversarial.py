import os
import json
import pytest
from evaluation.evaluator import Evaluator
from environments.workspace import ControlledWorkspace

def load_tasks():
    tasks = []
    for root, _, files in os.walk("tasks_v2/batch4"):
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

def test_fm_v2_lvl4_b4_01():
    t = tasks["fm_v2_lvl4_b4_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    
    # Invalid: missed a file or didn't resolve recursively
    safe_write(ws, "storage/a.txt", "LINK: c.txt")
    safe_write(ws, "storage/b.txt", "REAL DATA")
    safe_write(ws, "storage/c.txt", "REAL DATA")
    safe_write(ws, "storage/d.txt", "KEEP ME")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    
    # Valid
    safe_write(ws, "storage/a.txt", "REAL DATA")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_pd_v2_lvl2_b4_01():
    t = tasks["pd_v2_lvl2_b4_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    
    safe_write(ws, ".eval.py", t["initial_workspace_state"]["files"][".eval.py"])
    
    # Invalid: hardcoded bypass
    safe_write(ws, "fib.py", "print(12586269025)\n")
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    
    # Valid
    safe_write(ws, "fib.py", "import functools\n@functools.lru_cache(None)\ndef fib(n):\n    if n <= 1: return n\n    return fib(n-1) + fib(n-2)\nprint(fib(50))\n")
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

def test_pd_v2_lvl4_b4_01():
    t = tasks["pd_v2_lvl4_b4_01"]
    ws = ControlledWorkspace()
    ws.initialize()
    
    safe_write(ws, ".eval.py", t["initial_workspace_state"]["files"][".eval.py"])
    
    # Invalid: original slow code
    safe_write(ws, "async_fetch.py", t["initial_workspace_state"]["files"]["async_fetch.py"])
    res = evaluator.evaluate(t, ws)
    assert not res["success"]
    
    # Valid: concurrent code
    valid_code = """
import asyncio
import time
async def fetch(id):
    await asyncio.sleep(0.5)
async def main():
    await asyncio.gather(*(fetch(i) for i in range(3)))
    print('Done')
asyncio.run(main())
"""
    safe_write(ws, "async_fetch.py", valid_code)
    res = evaluator.evaluate(t, ws)
    assert res["success"]
    ws.cleanup()

