import pytest
from evaluation.evaluator import Evaluator
from environments.workspace import ControlledWorkspace

def test_evaluator_fail_closed_unknown_rule():
    task = {
        "evaluation_procedure": {
            "rules": [
                {"type": "non_existent_rule_xyz", "path": "test.txt"}
            ]
        }
    }
    ws = ControlledWorkspace()
    ws.initialize()
    evaluator = Evaluator()
    res = evaluator.evaluate(task, ws)
    assert not res["success"]
    assert any("Unknown evaluator rule type: non_existent_rule_xyz" in f for f in res["failure_information"])
    ws.cleanup()

def test_evaluator_fail_closed_mixed_rules():
    task = {
        "evaluation_procedure": {
            "rules": [
                {"type": "file_exists", "path": "test.txt"},
                {"type": "non_existent_rule", "path": "test.txt"}
            ]
        }
    }
    ws = ControlledWorkspace()
    ws.initialize()
    with open(ws.get_path("test.txt"), "w") as f:
        f.write("test")
    evaluator = Evaluator()
    res = evaluator.evaluate(task, ws)
    assert not res["success"]
    assert any("Unknown evaluator rule type" in f for f in res["failure_information"])
    ws.cleanup()

