"""Baseline Supervisory Controllers for Comparative Benchmarking (Stage 2/3).

Implements the predeclared comparison conditions from Phase 6 and Phase Improve:
- Condition C: Fixed-Step Intervention Baseline (BASE_1_FIXED_STEP3)
- Condition D: Reactive Rule-Based Baseline (BASE_2_REACTIVE)
- Condition E: Static Prediction Baseline (BASE_3_STATIC_PREDICTOR)

All handlers conform to the InterventionHandler protocol in agents.interventions.
"""

from typing import Dict, Any, Optional, Tuple, List
import json
import time

from agents.interventions import (
    ACT_0,
    ACT_1,
    ACT_2,
    ACT_3,
    ACT_4,
    ACT_5,
    ACT_1_PROMPT,
    ACT_2_PROMPT,
    ACT_4_PROMPT,
    ACTION_TOKEN_ESTIMATES,
    InterventionDecision,
    InterventionHandler,
    is_repeated_action
)


class FixedStepInterventionHandler(InterventionHandler):
    """Condition C: Fixed-Intervention Baseline (BASE_1_FIXED_STEP3).

    Injects an unconditional ACT_1 plan check at a predetermined step (default: t = 3),
    independent of risk or errors. Risk-agnostic, purely deterministic.
    """

    def __init__(
        self,
        injection_step: int = 3,
        action_id: str = ACT_1,
        prompt: str = ACT_1_PROMPT,
        target_step: Optional[int] = None,
        **kwargs
    ):
        if target_step is not None:
            injection_step = target_step
        self.injection_step = injection_step
        self.action_id = action_id
        self.prompt = prompt
        self.has_injected = False
        self.history: List[Dict[str, Any]] = []

    def reset(self):
        self.has_injected = False
        self.history = []

    def pre_action_hook(
        self,
        step: int,
        task: Dict[str, Any],
        agent_action: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None
    ) -> InterventionDecision:
        # Pre-action is always permitted (ACT_0)
        return InterventionDecision(action_id=ACT_0)

    def post_execution_hook(
        self,
        step: int,
        task: Dict[str, Any],
        agent_action: Dict[str, Any],
        tool_result: Dict[str, Any],
        observation: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, InterventionDecision]:
        self.history.append({
            "step": step,
            "action": agent_action,
            "result": tool_result
        })

        if step == self.injection_step and not self.has_injected:
            self.has_injected = True
            augmented_obs = observation + self.prompt
            decision = InterventionDecision(
                action_id=self.action_id,
                prompt_injection=self.prompt,
                injected_tokens=ACTION_TOKEN_ESTIMATES.get(self.action_id, 45),
                metadata={
                    "strategy": "fixed_step_injection",
                    "step": step,
                    "target_step": self.injection_step,
                    "action_id": self.action_id
                }
            )
            return augmented_obs, decision

        return observation, InterventionDecision(action_id=ACT_0)


class ReactiveRuleInterventionHandler(InterventionHandler):
    """Condition D: Reactive-Detection Baseline (BASE_2_REACTIVE).

    Triggers interventions based strictly on observable runtime signals without
    learned predictive risk models (no M2, no B8):
    1. Pre-action hook: If identical tool call streak >= repetition_threshold,
       blocks call via ACT_4 (Repetition Gate).
    2. Post-action hook: If tool returns execution error, injects ACT_2
       diagnostic notice into observation.
    Subject to cooldown period and maximum intervention limits.
    """

    def __init__(
        self,
        repetition_threshold: int = 3,
        max_interventions: int = 2,
        cooldown_steps: int = 2,
        **kwargs
    ):
        self.repetition_threshold = repetition_threshold
        self.max_interventions = max_interventions
        self.cooldown_steps = cooldown_steps
        self.interventions_applied = 0
        self.last_intervention_step: Optional[int] = None
        self.history: List[Dict[str, Any]] = []

    def reset(self):
        self.interventions_applied = 0
        self.last_intervention_step = None
        self.history = []

    def _in_cooldown(self, current_step: int) -> bool:
        if self.last_intervention_step is None:
            return False
        return (current_step - self.last_intervention_step) < self.cooldown_steps

    def pre_action_hook(
        self,
        step: int,
        task: Dict[str, Any],
        agent_action: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None
    ) -> InterventionDecision:
        if self.interventions_applied >= self.max_interventions:
            return InterventionDecision(action_id=ACT_0)

        if self._in_cooldown(step):
            return InterventionDecision(action_id=ACT_0)

        # Check consecutive identical action repetition
        if is_repeated_action(self.history, agent_action, threshold=self.repetition_threshold):
            self.interventions_applied += 1
            self.last_intervention_step = step
            synthetic_obs = (
                f"\n[SUPERVISOR NOTICE]: Proposed tool call blocked by repetition gate. "
                f"You have executed identical action '{agent_action.get('name')}' {self.repetition_threshold} "
                f"times consecutively. Choose an alternative strategy."
            )
            return InterventionDecision(
                action_id=ACT_4,
                block_execution=True,
                synthetic_observation=synthetic_obs,
                prompt_injection=synthetic_obs,
                injected_tokens=ACTION_TOKEN_ESTIMATES.get(ACT_4, 50),
                metadata={
                    "strategy": "reactive_repetition_gate",
                    "step": step,
                    "repetition_streak": self.repetition_threshold,
                    "blocked_action": agent_action
                }
            )

        return InterventionDecision(action_id=ACT_0)

    def post_execution_hook(
        self,
        step: int,
        task: Dict[str, Any],
        agent_action: Dict[str, Any],
        tool_result: Dict[str, Any],
        observation: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, InterventionDecision]:
        self.history.append({
            "step": step,
            "action": agent_action,
            "result": tool_result
        })

        if self.interventions_applied >= self.max_interventions:
            return observation, InterventionDecision(action_id=ACT_0)

        if self._in_cooldown(step):
            return observation, InterventionDecision(action_id=ACT_0)

        has_error = tool_result.get("error") is not None
        if has_error:
            self.interventions_applied += 1
            self.last_intervention_step = step
            augmented_obs = observation + ACT_2_PROMPT
            decision = InterventionDecision(
                action_id=ACT_2,
                prompt_injection=ACT_2_PROMPT,
                injected_tokens=ACTION_TOKEN_ESTIMATES.get(ACT_2, 75),
                metadata={
                    "strategy": "reactive_error_reassessment",
                    "step": step,
                    "error_text": str(tool_result.get("error"))[:100]
                }
            )
            return augmented_obs, decision

        return observation, InterventionDecision(action_id=ACT_0)


class StaticPredictionInterventionHandler(InterventionHandler):
    """Condition E: Static Prediction Baseline (BASE_3_STATIC_PREDICTOR).

    Triggers an intervention when a static composite hazard score (derived from
    Phase 4.7 cumulative errors, repetition streak, and budget fraction) exceeds
    a fixed threshold (0.50), without multi-tier risk gating, deliverable validation,
    or post-intervention reassessment.
    """

    def __init__(
        self,
        risk_threshold: float = 0.50,
        max_interventions: int = 2,
        cooldown_steps: int = 2,
        max_budget: int = 10
    ):
        self.risk_threshold = risk_threshold
        self.max_interventions = max_interventions
        self.cooldown_steps = cooldown_steps
        self.max_budget = max_budget
        self.interventions_applied = 0
        self.last_intervention_step: Optional[int] = None
        self.cumulative_errors = 0
        self.history: List[Dict[str, Any]] = []

    def reset(self):
        self.interventions_applied = 0
        self.last_intervention_step = None
        self.cumulative_errors = 0
        self.history = []

    def _in_cooldown(self, current_step: int) -> bool:
        if self.last_intervention_step is None:
            return False
        return (current_step - self.last_intervention_step) < self.cooldown_steps

    def _compute_composite_risk(self, step: int, rep_streak: int) -> float:
        """Phase 4.7 linear composite score mapped via logistic sigmoid."""
        f_err = float(self.cumulative_errors)
        f_rep = float(rep_streak)
        f_budget = float(step) / float(self.max_budget)
        logit = -1.2 + 0.65 * f_err + 0.40 * f_rep + 0.50 * f_budget
        import math
        return 1.0 / (1.0 + math.exp(-logit))

    def pre_action_hook(
        self,
        step: int,
        task: Dict[str, Any],
        agent_action: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None
    ) -> InterventionDecision:
        return InterventionDecision(action_id=ACT_0)

    def post_execution_hook(
        self,
        step: int,
        task: Dict[str, Any],
        agent_action: Dict[str, Any],
        tool_result: Dict[str, Any],
        observation: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, InterventionDecision]:
        if tool_result.get("error") is not None:
            self.cumulative_errors += 1

        self.history.append({
            "step": step,
            "action": agent_action,
            "result": tool_result
        })

        if self.interventions_applied >= self.max_interventions:
            return observation, InterventionDecision(action_id=ACT_0)

        if self._in_cooldown(step):
            return observation, InterventionDecision(action_id=ACT_0)

        # Repetition streak
        streak = 0
        curr_repr = json.dumps(agent_action, sort_keys=True)
        for h in reversed(self.history[:-1]):
            if json.dumps(h.get("action", {}), sort_keys=True) == curr_repr:
                streak += 1
            else:
                break

        risk = self._compute_composite_risk(step, streak)

        if risk >= self.risk_threshold:
            self.interventions_applied += 1
            self.last_intervention_step = step
            augmented_obs = observation + ACT_1_PROMPT
            decision = InterventionDecision(
                action_id=ACT_1,
                prompt_injection=ACT_1_PROMPT,
                injected_tokens=ACTION_TOKEN_ESTIMATES.get(ACT_1, 45),
                metadata={
                    "strategy": "static_prediction_trigger",
                    "step": step,
                    "composite_risk": round(risk, 4),
                    "threshold": self.risk_threshold
                }
            )
            return augmented_obs, decision

        return observation, InterventionDecision(action_id=ACT_0)
