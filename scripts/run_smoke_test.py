import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from configs.config import ExperimentConfig
from experiments.runner import ExperimentRunner
from experiments.model_bridge import AgentModel
import argparse
import json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    args = parser.parse_args()
    
    config = ExperimentConfig(
        model=args.model,
        output_dir="data/validation",
        task_source="validation_tasks.json",
        execution_budget=5
    )
    
    agent_model = AgentModel(args.model)
    try:
        agent_model.load()
    except Exception as e:
        print(f"Failed to load model {args.model}: {e}")
        sys.exit(1)
        
    def real_agent(task, observation):
        raw_resp, stats = agent_model.generate(task, observation)
        try:
            parsed = agent_model.parse_action(raw_resp)
            action = parsed.get("action")
        except ValueError as e:
            action = {"name": "invalid_format", "kwargs": {"error": str(e), "raw": raw_resp}}
            
        return {
            "action": action,
            "tokens": {"input": stats["input"], "output": stats["output"], "total": stats["total"]},
            "latency": {"model": stats["latency"], "tool": 0.0, "total": stats["latency"]},
            "raw_output": raw_resp
        }
        
    runner = ExperimentRunner(config, real_agent)
    runner.run()
    
    print(f"Completed run for {args.model}. Check data/validation/raw/ for logs.")

if __name__ == "__main__":
    main()
