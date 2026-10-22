import time
from datetime import datetime
from typing import Dict, Any, Callable, Optional
from environments.tools import Tools
from trajectories.logger import TrajectoryLogger
from agents.interventions import (
    ACT_0,
    ACT_5,
    InterventionDecision,
    InterventionHandler
)

def run_agent_loop(
    task: Dict[str, Any],
    tools: Tools,
    logger: TrajectoryLogger,
    agent_step_fn: Callable,
    budget: int = 10,
    intervention_handler: Optional[InterventionHandler] = None,
    on_step_completed: Optional[Callable[[int, Dict[str, Any], TrajectoryLogger], None]] = None
) -> str:
    """Executes the agent loop with support for dynamic supervisory interventions.

    When intervention_handler is None, executes identical unassisted baseline.
    When intervention_handler is provided, intercepts actions (pre-action hook)
    and observations (post-execution hook) according to approved supervisory operations.
    """
    observation = "Task started."
    context = {
        "tools": tools,
        "workspace": getattr(tools, "workspace", None)
    }

    for step in range(budget):
        step_start_time = time.time()
        agent_output = {}

        # 1. Agent produces ONE action
        try:
            agent_output = agent_step_fn(task, observation)
            action = agent_output.get("action", {})
            tool_name = action.get("name") if isinstance(action, dict) else None
            tool_kwargs = action.get("kwargs", {}) if isinstance(action, dict) else {}
            context["tokens"] = agent_output.get("tokens", {}) if isinstance(agent_output, dict) else {}
        except Exception as e:
            observation = f"Agent error: {e}"
            tokens = agent_output.get("tokens", {}) if isinstance(agent_output, dict) else {}
            logger.log_step({
                "step_number": step + 1,
                "timestamp": datetime.utcnow().isoformat(),
                "error": observation,
                "tokens": tokens,
                "latency": {
                    "model": time.time() - step_start_time,
                    "tool": 0.0,
                    "total": time.time() - step_start_time
                }
            })
            return "agent_error"

        model_latency = time.time() - step_start_time

        # 2. Pre-Action Intervention Hook
        ctrl_pre_start = time.perf_counter()
        pre_decision = InterventionDecision(action_id=ACT_0)
        if intervention_handler is not None:
            try:
                pre_decision = intervention_handler.pre_action_hook(
                    step=step + 1,
                    task=task,
                    agent_action=action,
                    context=context
                )
            except Exception as e:
                # Fail-safe principle: hook errors must not crash the agent
                pre_decision = InterventionDecision(
                    action_id=ACT_0,
                    metadata={"pre_hook_exception": str(e)}
                )
        ctrl_pre_latency = time.perf_counter() - ctrl_pre_start

        # Check for supervisory early abort (ACT_5)
        if pre_decision.abort_episode:
            total_latency = time.time() - step_start_time
            logger.log_step({
                "step_number": step + 1,
                "timestamp": datetime.utcnow().isoformat(),
                "agent_action": action,
                "tool_name": tool_name,
                "tool_input": tool_kwargs,
                "tool_output": None,
                "error": "Execution halted by supervisory controller (ACT_5).",
                "tokens": agent_output.get("tokens", {"input": 0, "output": 0, "total": 0}),
                "latency": {
                    "model": model_latency,
                    "tool": 0.0,
                    "controller": ctrl_pre_latency,
                    "total": total_latency
                },
                "intervention": {
                    "action_id": pre_decision.action_id,
                    "blocked": True,
                    "prompt_injected": False,
                    "injected_tokens": pre_decision.injected_tokens,
                    "metadata": pre_decision.metadata
                }
            })
            return "supervisor_halt"

        # 3. Tool Dispatch or Gating
        tool_start_time = time.time()
        if pre_decision.block_execution:
            # Execution blocked by supervisor (e.g., ACT_3 deliverable gate, ACT_4 repetition gate)
            tool_latency = 0.0
            synthetic_msg = pre_decision.synthetic_observation or "Action execution blocked by supervisor."
            result = {
                "success": False,
                "blocked": True,
                "error": synthetic_msg
            }
        else:
            # Execute tool normally in environment
            result = tools.execute(tool_name, tool_kwargs)
            tool_latency = time.time() - tool_start_time

        total_latency = time.time() - step_start_time

        # 4. Format Environment Observation
        if result.get("blocked"):
            observation = result.get("error", "Action blocked by supervisor.")
        elif "error" in result:
            observation = f"Error: {result['error']}"
        else:
            observation = f"Result: {result['result']}"

        # 5. Post-Execution Intervention Hook
        ctrl_post_start = time.perf_counter()
        post_decision = InterventionDecision(action_id=ACT_0)
        if intervention_handler is not None:
            try:
                observation, post_decision = intervention_handler.post_execution_hook(
                    step=step + 1,
                    task=task,
                    agent_action=action,
                    tool_result=result,
                    observation=observation,
                    context=context
                )
            except Exception as e:
                # Fail-safe principle: hook errors must not corrupt observation
                post_decision = InterventionDecision(
                    action_id=ACT_0,
                    metadata={"post_hook_exception": str(e)}
                )
        ctrl_post_latency = time.perf_counter() - ctrl_post_start
        ctrl_step_latency = ctrl_pre_latency + ctrl_post_latency

        # 6. Aggregate Intervention Telemetry
        combined_meta = {**pre_decision.metadata, **post_decision.metadata}
        if pre_decision.action_id != ACT_0:
            active_action = pre_decision.action_id
            blocked = pre_decision.block_execution
            prompt_injected = bool(pre_decision.prompt_injection)
            injected_tokens = pre_decision.injected_tokens
        elif post_decision.action_id != ACT_0:
            active_action = post_decision.action_id
            blocked = False
            prompt_injected = bool(post_decision.prompt_injection)
            injected_tokens = post_decision.injected_tokens
        else:
            active_action = ACT_0
            blocked = False
            prompt_injected = False
            injected_tokens = 0

        # 7. Log Step with Intervention Data
        logger.log_step({
            "step_number": step + 1,
            "timestamp": datetime.utcnow().isoformat(),
            "agent_action": action,
            "tool_name": tool_name,
            "tool_input": tool_kwargs,
            "tool_output": result.get("result"),
            "error": result.get("error"),
            "tokens": agent_output.get("tokens", {"input": 0, "output": 0, "total": 0}),
            "latency": {
                "model": model_latency,
                "tool": tool_latency,
                "controller": ctrl_step_latency,
                "total": total_latency
            },
            "intervention": {
                "action_id": active_action,
                "blocked": blocked,
                "prompt_injected": prompt_injected,
                "injected_tokens": injected_tokens,
                "metadata": combined_meta
            }
        })

        # 7b. Optional step completion hook (e.g., git push or live monitoring)
        if on_step_completed is not None:
            try:
                on_step_completed(step + 1, logger.steps[-1], logger)
            except Exception as e:
                print(f"[Warning] on_step_completed callback error: {e}")

        # 8. Check Completion Status
        if tools.is_finished:
            return "finished"

    return "budget_exhausted"
