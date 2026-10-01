import time
from datetime import datetime
from typing import Dict, Any, Callable
from environments.tools import Tools
from trajectories.logger import TrajectoryLogger

def run_agent_loop(
    task: Dict[str, Any],
    tools: Tools,
    logger: TrajectoryLogger,
    agent_step_fn: Callable,
    budget: int = 10
) -> str:
    observation = "Task started."
    
    for step in range(budget):
        step_start_time = time.time()
        
        # Agent produces ONE action
        try:
            agent_output = agent_step_fn(task, observation)
            action = agent_output.get("action")
            tool_name = action.get("name")
            tool_kwargs = action.get("kwargs", {})
        except Exception as e:
            observation = f"Agent error: {e}"
            logger.log_step({
                "step_number": step + 1,
                "timestamp": datetime.utcnow().isoformat(),
                "error": observation,
                "tokens": agent_output.get("tokens", {}),
                "latency": {"model": time.time() - step_start_time, "tool": 0.0, "total": time.time() - step_start_time}
            })
            return "agent_error"

        model_latency = time.time() - step_start_time
        
        tool_start_time = time.time()
        # Execute tool
        result = tools.execute(tool_name, tool_kwargs)
        tool_latency = time.time() - tool_start_time
        
        total_latency = time.time() - step_start_time
        
        # Update observation
        if "error" in result:
            observation = f"Error: {result['error']}"
        else:
            observation = f"Result: {result['result']}"
            
        # Log step
        logger.log_step({
            "step_number": step + 1,
            "timestamp": datetime.utcnow().isoformat(),
            "agent_action": action,
            "tool_name": tool_name,
            "tool_input": tool_kwargs,
            "tool_output": result.get("result"),
            "error": result.get("error"),
            "tokens": agent_output.get("tokens", {"input": 0, "output": 0, "total": 0}),
            "latency": {"model": model_latency, "tool": tool_latency, "total": total_latency}
        })
        
        if tools.is_finished:
            return "finished"
            
    return "budget_exhausted"
