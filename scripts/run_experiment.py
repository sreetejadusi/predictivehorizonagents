import argparse
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from configs.config import ExperimentConfig
from experiments.runner import ExperimentRunner
from analysis.pipeline import AnalysisPipeline

def dummy_agent(task, observation):
    # Very simple dummy agent for testing the pipeline
    if "Task started" in observation:
        return {
            "action": {"name": "write_file", "kwargs": {"path": "output.txt", "content": "hello world"}},
            "tokens": {"input": 10, "output": 5, "total": 15}
        }
    else:
        return {
            "action": {"name": "finish", "kwargs": {}},
            "tokens": {"input": 10, "output": 5, "total": 15}
        }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    
    config = ExperimentConfig()
    runner = ExperimentRunner(config, dummy_agent)
    runner.run()
    
    pipeline = AnalysisPipeline(config.output_dir)
    metrics = pipeline.run()
    print("Experiment finished. Metrics:", metrics)

if __name__ == "__main__":
    main()
