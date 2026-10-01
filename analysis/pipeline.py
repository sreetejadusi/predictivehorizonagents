import os
import json
from typing import Dict, Any, List

class AnalysisPipeline:
    def __init__(self, output_dir: str):
        self.raw_dir = os.path.join(output_dir, "raw")
        self.processed_dir = os.path.join(output_dir, "processed")
        os.makedirs(self.processed_dir, exist_ok=True)

    def run(self):
        if not os.path.exists(self.raw_dir):
            return
            
        metrics = {
            "total_runs": 0,
            "successes": 0,
            "total_steps": 0,
            "total_tokens": 0,
            "total_latency": 0.0
        }
        
        for filename in os.listdir(self.raw_dir):
            if filename.endswith(".json"):
                filepath = os.path.join(self.raw_dir, filename)
                with open(filepath, "r") as f:
                    data = json.load(f)
                
                meta = data.get("metadata", {})
                metrics["total_runs"] += 1
                if meta.get("success"):
                    metrics["successes"] += 1
                metrics["total_steps"] += meta.get("total_steps", 0)
                metrics["total_tokens"] += meta.get("total_tokens", {}).get("total", 0)
                metrics["total_latency"] += meta.get("total_latency", {}).get("total", 0.0)
                
        if metrics["total_runs"] > 0:
            metrics["success_rate"] = metrics["successes"] / metrics["total_runs"]
            metrics["avg_steps"] = metrics["total_steps"] / metrics["total_runs"]
            
        with open(os.path.join(self.processed_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
            
        return metrics
