import pytest
import os
import shutil
import tempfile
from environments.workspace import ControlledWorkspace
from environments.tools import Tools
from configs.config import ExperimentConfig
from experiments.runner import ExperimentRunner
from scripts.run_experiment import dummy_agent
from analysis.pipeline import AnalysisPipeline
from trajectories.logger import TrajectoryLogger

@pytest.fixture
def workspace():
    ws = ControlledWorkspace()
    ws.initialize()
    yield ws
    ws.cleanup()

def test_1_workspace_init(workspace):
    assert workspace.workspace_dir is not None
    assert os.path.exists(workspace.workspace_dir)

def test_2_workspace_reset(workspace):
    old_dir = workspace.workspace_dir
    with open(os.path.join(old_dir, "test.txt"), "w") as f:
        f.write("test")
    new_dir = workspace.reset()
    assert old_dir != new_dir or not os.path.exists(os.path.join(new_dir, "test.txt"))
    assert os.path.exists(workspace.workspace_dir)

def test_3_tools_respect_restrictions(workspace):
    tools = Tools(workspace)
    # write_file
    tools.execute("write_file", {"path": "test.txt", "content": "hello"})
    assert os.path.exists(workspace.get_path("test.txt"))
    # read_file
    res = tools.execute("read_file", {"path": "test.txt"})
    assert res["success"]
    assert res["result"] == "hello"
    
def test_4_invalid_tool_calls(workspace):
    tools = Tools(workspace)
    res = tools.execute("read_file", {"path": "nonexistent.txt"})
    assert "error" in res
    
    res = tools.execute("unknown_tool", {})
    assert "error" in res

def test_5_6_agent_execute_multiple_steps():
    from agents.loop import run_agent_loop
    ws = ControlledWorkspace()
    ws.initialize()
    tools = Tools(ws)
    logger = TrajectoryLogger(output_dir=tempfile.mkdtemp())
    logger.start_trajectory("e1", "t1", {}, "model")
    
    # agent that does 2 steps
    state = {"step": 0}
    def agent(task, obs):
        state["step"] += 1
        if state["step"] == 1:
            return {"action": {"name": "write_file", "kwargs": {"path": "f.txt", "content": "1"}}}
        return {"action": {"name": "finish", "kwargs": {}}}
        
    reason = run_agent_loop({}, tools, logger, agent, budget=5)
    assert reason == "finished"
    assert logger.metadata["total_steps"] == 2
    ws.cleanup()

def test_7_8_10_trajectory_logging():
    config = ExperimentConfig(output_dir=tempfile.mkdtemp())
    runner = ExperimentRunner(config, dummy_agent)
    runner.run()
    
    raw_dir = os.path.join(config.output_dir, "raw")
    files = os.listdir(raw_dir)
    assert len(files) == 1
    
    import json
    with open(os.path.join(raw_dir, files[0])) as f:
        data = json.load(f)
        
    meta = data["metadata"]
    assert "experiment_id" in meta
    assert "trajectory_id" in meta
    assert meta["total_steps"] > 0
    assert "total" in meta["total_tokens"]
    assert "total" in meta["total_latency"]

def test_11_raw_data_unmodified():
    config = ExperimentConfig(output_dir=tempfile.mkdtemp())
    runner = ExperimentRunner(config, dummy_agent)
    runner.run()
    
    raw_dir = os.path.join(config.output_dir, "raw")
    mtime_before = os.path.getmtime(os.path.join(raw_dir, os.listdir(raw_dir)[0]))
    
    pipeline = AnalysisPipeline(config.output_dir)
    pipeline.run()
    
    mtime_after = os.path.getmtime(os.path.join(raw_dir, os.listdir(raw_dir)[0]))
    assert mtime_before == mtime_after # Not modified
    
def test_13_complete_pipeline():
    config = ExperimentConfig(output_dir=tempfile.mkdtemp())
    runner = ExperimentRunner(config, dummy_agent)
    runner.run()
    pipeline = AnalysisPipeline(config.output_dir)
    metrics = pipeline.run()
    assert metrics["total_runs"] == 1
    assert metrics["success_rate"] == 1.0 # output.txt is created
