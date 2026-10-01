import pytest
import os
import json
import tempfile
from configs.task_schema import TaskDefinition
from evaluation.evaluator import Evaluator
from environments.workspace import ControlledWorkspace

def load_all_tasks():
    tasks = []
    for root, _, files in os.walk("tasks"):
        for file in files:
            if file.endswith(".json") and file != "manifest.json":
                with open(os.path.join(root, file), "r") as f:
                    tasks.append(json.load(f))
    return tasks

@pytest.fixture(scope="module")
def all_tasks():
    return load_all_tasks()

def test_1_120_tasks_exist(all_tasks):
    assert len(all_tasks) == 120

def test_2_matrix_balance(all_tasks):
    matrix = {}
    for t in all_tasks:
        cat = t["category"]
        diff = t["difficulty"]
        matrix.setdefault(cat, {}).setdefault(diff, 0)
        matrix[cat][diff] += 1
        
    assert len(matrix) == 6
    for cat in matrix:
        assert len(matrix[cat]) == 4
        for diff in matrix[cat]:
            assert matrix[cat][diff] == 5

def test_3_task_schema_validation(all_tasks):
    for t in all_tasks:
        # Will raise ValidationError if invalid
        TaskDefinition(**t)

def test_4_unique_ids(all_tasks):
    ids = [t["task_id"] for t in all_tasks]
    assert len(ids) == len(set(ids))

def test_5_evaluator_works(all_tasks):
    # Pick first task to test valid/invalid states
    task = all_tasks[0]
    ws = ControlledWorkspace()
    ws.initialize()
    
    # Construct files to satisfy rules
    for rule in task["evaluation_procedure"]["rules"]:
        if rule["type"] == "file_exists":
            with open(ws.get_path(rule["path"]), "w") as f:
                f.write("test")
                
    evaluator = Evaluator()
    res = evaluator.evaluate(task, ws)
    assert res["success"] is True
    
    # Invalid state
    ws.reset()
    res2 = evaluator.evaluate(task, ws)
    assert res2["success"] is False
    
    ws.cleanup()
