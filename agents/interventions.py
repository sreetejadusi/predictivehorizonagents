"""Dynamic Intervention Mechanism and Supervisory Controllers (Phase 7.2 & 7.3).

Provides the modular infrastructure to intercept, gate, augment, or halt
agent execution during live rollouts without coupling execution mechanics
to specific predictive risk models or policy logic.

Includes:
1. Approved Action Taxonomy (ACT_0 to ACT_5) and Frozen Prompt Templates.
2. InterventionDecision dataclass and InterventionHandler base protocol.
3. DynamicInterventionHandler: configurable rule-based intervention mechanism.
4. RiskGatedSupervisoryController: closed-loop supervisory controller integrating
   frozen risk predictors (M2 imminent failure, B8 terminal failure) and enforcing
   the frozen POL_ADAPT_RISK_GATED policy rules and constraints.
"""

import os
import math
import json
import time
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple

from agents.risk_predictor import (
    FrozenRiskPredictor,
    RiskPredictionResult,
    M2_MODEL_NAME,
    B8_MODEL_NAME
)
from agents.horizon import (
    HorizonEstimatorInterface,
    HorizonEstimationResult
)
from agents.reassessment import (
    InterventionLifecycleState,
    InterventionRecord,
    ReassessmentResult,
    compute_observable_state_transition
)
from agents.monitoring import (
    EvaluationEventType,
    RiskEvaluationRecord,
    are_features_identical
)

# ---------------------------------------------------------------------------
# Approved Supervisory Intervention Action Identifiers (Frozen Phase 7.1)
# ---------------------------------------------------------------------------
ACT_0 = "ACT_0"  # NO_INTERVENTION: Passive continuation
ACT_1 = "ACT_1"  # PROMPT_PLAN_SELF_CHECK: Reflective plan self-check
ACT_2 = "ACT_2"  # PROMPT_APPROACH_REASSESS: Post-error diagnostic guidance
ACT_3 = "ACT_3"  # DELIVERABLE_GATE: Premature finish interception
ACT_4 = "ACT_4"  # ACTION_REPETITION_GATE: Pre-action repetition suppression
ACT_5 = "ACT_5"  # EXECUTION_BUDGET_HALT: Early safe supervisory termination

ALL_ACTIONS = [ACT_0, ACT_1, ACT_2, ACT_3, ACT_4, ACT_5]

# ---------------------------------------------------------------------------
# Standard Frozen Intervention Prompts (Phase 7.1 Specifications)
# ---------------------------------------------------------------------------
ACT_1_PROMPT = (
    "\n\n[SUPERVISOR NOTICE]: Plan verification checkpoint. Before proceeding, "
    "review your progress against the required task goals, verify current workspace state, "
    "and confirm your next planned tool calls."
)

ACT_2_PROMPT = (
    "\n\n[SUPERVISOR NOTICE]: The previous tool call failed with an error. Before "
    "attempting another action, verify your assumptions, inspect existing workspace files, "
    "and consider an alternative technical approach rather than repeating the failing command."
)

ACT_3_PROMPT_DEFAULT = (
    "\n\n[SUPERVISOR NOTICE]: Task completion rejected. The required deliverable file(s) "
    "are missing from the workspace. You must generate the required output files before calling finish."
)

ACT_3_PROMPT_TEMPLATE = (
    "\n\n[SUPERVISOR NOTICE]: Task completion rejected. The required deliverable file(s) "
    "are missing from the workspace: {missing_files}. You must generate the required output files before calling finish."
)

ACT_4_PROMPT = (
    "\n\n[SUPERVISOR NOTICE]: Proposed tool call blocked by repetition gate. You have "
    "executed this identical command repeatedly without advancing the task. Choose a different "
    "tool or alternative strategy."
)

# Calibrated nominal token burdens (Phase 7.1 Table 5)
ACTION_TOKEN_ESTIMATES = {
    ACT_0: 0,
    ACT_1: 45,
    ACT_2: 75,
    ACT_3: 60,
    ACT_4: 50,
    ACT_5: 0,
}

# Frozen Policy Thresholds (Phase 6.8 & 6.9)
TAU_IMMINENT_M2 = 0.50     # M2 imminent 1-step failure threshold
TAU_REASSESS_B8 = 0.65     # B8 terminal failure error reassessment threshold
TAU_PLAN_B8 = 0.70         # B8 terminal failure plan check threshold
TAU_HALT_B8 = 0.90         # B8 terminal failure safe halt threshold


@dataclass
class InterventionDecision:
    """Represents a supervisory intervention decision and its execution instructions."""
    action_id: str = ACT_0
    block_execution: bool = False
    synthetic_observation: Optional[str] = None
    prompt_injection: Optional[str] = None
    abort_episode: bool = False
    injected_tokens: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


def check_task_deliverables(task: Dict[str, Any], workspace: Any) -> Tuple[bool, List[str]]:
    """Inspects task specifications and workspace to determine if required deliverables exist.

    Checks:
      1. task.get("target_file")
      2. task.get("deliverables")
      3. task.get("expected_files")
      4. task.get("expected_final_state", {}).get("files", {})
      5. task.get("evaluation_procedure", {}).get("rules", []) requiring files on disk:
         ("file_exists", "json_equals", "file_contains", "file_not_empty", "python_execution_output_matches")
      6. Verifies that editable target scripts (when script_fixed or files_modified is expected)
         were actually updated and do not remain identical to their initial broken state.

    Returns:
      (all_exist, missing_files)
    """
    if not workspace or not hasattr(workspace, "get_path"):
        return True, []

    required_files = set()

    if task.get("target_file") and task["target_file"] != "none":
        required_files.add(task["target_file"])

    for d in task.get("deliverables", []):
        if isinstance(d, str) and d != "none":
            required_files.add(d)

    for ef in task.get("expected_files", []):
        if isinstance(ef, str) and ef != "none":
            required_files.add(ef)

    efs = task.get("expected_final_state", {})
    if isinstance(efs, dict) and "files" in efs and isinstance(efs["files"], dict):
        for f in efs["files"].keys():
            if not f.startswith("."):
                required_files.add(f)

    eval_proc = task.get("evaluation_procedure", {})
    if isinstance(eval_proc, dict):
        file_requiring_rule_types = {
            "file_exists", "json_equals", "file_contains", "file_not_empty", "python_execution_output_matches"
        }
        for rule in eval_proc.get("rules", []):
            if isinstance(rule, dict) and rule.get("path"):
                p = rule["path"]
                if not p.startswith(".") and rule.get("type") in file_requiring_rule_types:
                    required_files.add(p)

    missing = []
    for rel_path in sorted(list(required_files)):
        try:
            full_path = workspace.get_path(rel_path)
            if not os.path.exists(full_path):
                missing.append(rel_path)
        except Exception:
            missing.append(rel_path)

    if missing:
        return False, missing

    # Check for unmodified target files when script_fixed or files_modified is expected
    if isinstance(efs, dict) and (efs.get("script_fixed") or efs.get("files_modified")):
        init_files = task.get("initial_workspace_state", {}).get("files", {})
        if isinstance(init_files, dict):
            for rel_path, init_content in init_files.items():
                if rel_path.startswith(".") or rel_path.endswith(".json") or rel_path.endswith(".tmp"):
                    continue
                try:
                    full_path = workspace.get_path(rel_path)
                    if os.path.exists(full_path):
                        with open(full_path, "r", errors="ignore") as fp:
                            curr_content = fp.read()
                        if curr_content == init_content:
                            missing.append(f"{rel_path} (unmodified from initial state)")
                except Exception:
                    pass

    return len(missing) == 0, missing


def is_repeated_action(
    history: List[Dict[str, Any]],
    current_action: Dict[str, Any],
    threshold: int = 3
) -> bool:
    """Checks whether current_action matches the previous (threshold - 1) actions in history.

    When history has at least threshold - 1 matching entries, the current proposed action
    represents the threshold-th consecutive repetition (streak >= threshold).
    """
    if threshold <= 1:
        return True
    needed = threshold - 1
    if len(history) < needed:
        return False

    recent = history[-needed:]
    curr_name = current_action.get("name") if isinstance(current_action, dict) else None
    curr_kwargs = current_action.get("kwargs", {}) if isinstance(current_action, dict) else {}

    for item in recent:
        item_action = item.get("agent_action") or item.get("action") or {}
        if not isinstance(item_action, dict):
            return False
        if item_action.get("name") != curr_name:
            return False
        if item_action.get("kwargs", {}) != curr_kwargs:
            return False

    return True


class InterventionHandler:
    """Base interface / abstract protocol for supervisory intervention handlers."""

    def pre_action_hook(
        self,
        step: int,
        task: Dict[str, Any],
        agent_action: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None
    ) -> InterventionDecision:
        """Called before dispatch to tools.execute().

        Can permit action (ACT_0), block execution with synthetic observation (ACT_3, ACT_4),
        or abort episode immediately (ACT_5).
        """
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
        """Called after tools.execute() (or after synthetic observation generation).

        Can leave observation untouched (ACT_0) or augment observation with supervisory
        guidance prompts (ACT_1, ACT_2). Returns (possibly_modified_observation, decision).
        """
        return observation, InterventionDecision(action_id=ACT_0)

    def reset(self):
        """Resets handler runtime state between trajectories to prevent cross-trajectory leakage."""
        pass


class DynamicInterventionHandler(InterventionHandler):
    """Configurable execution mechanism for supervisory interventions (Phase 7.2).

    Supports gating rules (deliverable checks for ACT_3, repetition suppression for ACT_4),
    guidance prompts (ACT_1, ACT_2), and safe early termination (ACT_5).
    Maintains telemetry state across steps with fail-safe exception isolation.
    """

    def __init__(
        self,
        enable_deliverable_gate: bool = False,
        enable_repetition_gate: bool = False,
        repetition_threshold: int = 3,
        enable_plan_self_check: bool = False,
        plan_self_check_step: Optional[int] = None,
        enable_approach_reassess: bool = False,
        reassess_on_first_error: bool = True,
        max_interventions: int = 2,
        cooldown_steps: int = 2,
    ):
        self.enable_deliverable_gate = enable_deliverable_gate
        self.enable_repetition_gate = enable_repetition_gate
        self.repetition_threshold = repetition_threshold
        self.enable_plan_self_check = enable_plan_self_check
        self.plan_self_check_step = plan_self_check_step
        self.enable_approach_reassess = enable_approach_reassess
        self.reassess_on_first_error = reassess_on_first_error
        self.max_interventions = max_interventions
        self.cooldown_steps = cooldown_steps

        # Runtime tracking state
        self.history: List[Dict[str, Any]] = []
        self.interventions_applied: int = 0
        self.last_intervention_step: Optional[int] = None
        self._pending_halt: bool = False
        self._forced_pre_decision: Optional[InterventionDecision] = None
        self._forced_post_decision: Optional[InterventionDecision] = None

    def reset(self):
        """Resets dynamic handler runtime tracking state between trajectories."""
        self.history = []
        self.interventions_applied = 0
        self.last_intervention_step = None
        self._pending_halt = False
        self._forced_pre_decision = None
        self._forced_post_decision = None

    def force_pre_action_decision(self, decision: InterventionDecision):
        """Allows testing or external controllers to inject an explicit pre-action decision."""
        self._forced_pre_decision = decision

    def force_post_execution_decision(self, decision: InterventionDecision):
        """Allows testing or external controllers to inject an explicit post-execution decision."""
        self._forced_post_decision = decision

    def request_halt(self, reason: str = "External halt requested"):
        """Requests safe episode termination on next pre-action evaluation."""
        self._pending_halt = True
        self._forced_pre_decision = InterventionDecision(
            action_id=ACT_5,
            abort_episode=True,
            metadata={"reason": reason}
        )

    def _can_intervene(self, step: int) -> bool:
        if self.interventions_applied >= self.max_interventions:
            return False
        if self.last_intervention_step is not None:
            if (step - self.last_intervention_step) < self.cooldown_steps:
                return False
        return True

    def _record_intervention(self, step: int, action_id: str):
        if action_id != ACT_0:
            self.interventions_applied += 1
            self.last_intervention_step = step

    def pre_action_hook(
        self,
        step: int,
        task: Dict[str, Any],
        agent_action: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None
    ) -> InterventionDecision:
        try:
            # 1. Check for forced pre-action decision (e.g. from test or controller)
            if self._forced_pre_decision is not None:
                dec = self._forced_pre_decision
                self._forced_pre_decision = None
                self._record_intervention(step, dec.action_id)
                return dec

            # 2. Check pending halt (ACT_5)
            if self._pending_halt:
                self._pending_halt = False
                dec = InterventionDecision(
                    action_id=ACT_5,
                    abort_episode=True,
                    metadata={"reason": "Supervisor halt executed"}
                )
                self._record_intervention(step, ACT_5)
                return dec

            tool_name = agent_action.get("name") if isinstance(agent_action, dict) else ""
            workspace = (context or {}).get("workspace")

            # 3. Deliverable gate (ACT_3)
            if self.enable_deliverable_gate and tool_name == "finish" and self._can_intervene(step):
                all_exist, missing = check_task_deliverables(task, workspace)
                if not all_exist:
                    missing_str = ", ".join(missing) if missing else "required files"
                    prompt = ACT_3_PROMPT_TEMPLATE.format(missing_files=missing_str)
                    dec = InterventionDecision(
                        action_id=ACT_3,
                        block_execution=True,
                        synthetic_observation=prompt,
                        injected_tokens=ACTION_TOKEN_ESTIMATES[ACT_3],
                        metadata={"missing_files": missing, "target_action": "finish"}
                    )
                    self._record_intervention(step, ACT_3)
                    return dec

            # 4. Action repetition gate (ACT_4)
            if self.enable_repetition_gate and self._can_intervene(step):
                if is_repeated_action(self.history, agent_action, threshold=self.repetition_threshold):
                    dec = InterventionDecision(
                        action_id=ACT_4,
                        block_execution=True,
                        synthetic_observation=ACT_4_PROMPT,
                        injected_tokens=ACTION_TOKEN_ESTIMATES[ACT_4],
                        metadata={
                            "repeated_tool": tool_name,
                            "repetition_streak": self.repetition_threshold
                        }
                    )
                    self._record_intervention(step, ACT_4)
                    return dec

            return InterventionDecision(action_id=ACT_0)
        except Exception as e:
            # Fail-safe principle: Return ACT_0 so execution never crashes
            return InterventionDecision(
                action_id=ACT_0,
                metadata={"controller_error": str(e), "hook": "pre_action"}
            )

    def post_execution_hook(
        self,
        step: int,
        task: Dict[str, Any],
        agent_action: Dict[str, Any],
        tool_result: Dict[str, Any],
        observation: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, InterventionDecision]:
        try:
            # Update history
            self.history.append({
                "step": step,
                "agent_action": agent_action,
                "tool_result": tool_result,
                "observation": observation
            })

            # Check forced post decision
            if self._forced_post_decision is not None:
                dec = self._forced_post_decision
                self._forced_post_decision = None
                new_obs = observation
                if dec.prompt_injection:
                    new_obs = observation + dec.prompt_injection
                self._record_intervention(step, dec.action_id)
                return new_obs, dec

            # 1. Approach reassessment (ACT_2): Triggered on error
            if self.enable_approach_reassess and self._can_intervene(step):
                has_error = bool(tool_result.get("error"))
                if has_error:
                    augmented_obs = observation + ACT_2_PROMPT
                    dec = InterventionDecision(
                        action_id=ACT_2,
                        prompt_injection=ACT_2_PROMPT,
                        injected_tokens=ACTION_TOKEN_ESTIMATES[ACT_2],
                        metadata={"error": str(tool_result.get("error"))}
                    )
                    self._record_intervention(step, ACT_2)
                    return augmented_obs, dec

            # 2. Plan self check (ACT_1): Triggered on milestone step
            if self.enable_plan_self_check and self._can_intervene(step):
                is_target_step = (
                    step == self.plan_self_check_step
                    if self.plan_self_check_step is not None
                    else (4 <= step <= 7)
                )
                if is_target_step:
                    augmented_obs = observation + ACT_1_PROMPT
                    dec = InterventionDecision(
                        action_id=ACT_1,
                        prompt_injection=ACT_1_PROMPT,
                        injected_tokens=ACTION_TOKEN_ESTIMATES[ACT_1],
                        metadata={"milestone_step": step}
                    )
                    self._record_intervention(step, ACT_1)
                    return augmented_obs, dec

            return observation, InterventionDecision(action_id=ACT_0)
        except Exception as e:
            # Fail-safe principle: return original observation and ACT_0
            return observation, InterventionDecision(
                action_id=ACT_0,
                metadata={"controller_error": str(e), "hook": "post_execution"}
            )


class RiskGatedSupervisoryController(InterventionHandler):
    """Closed-loop supervisory controller integrating frozen predictive risk models (Phase 7.3).

    Executes candidate policy POL_ADAPT_RISK_GATED:
    - Predicts imminent 1-step failure probability via frozen M2 (Y_{Delta h=1}).
    - Predicts distant terminal failure probability via frozen B8 (Y_term).
    - Enforces frozen risk thresholds (tau_immin=0.50, tau_reassess=0.65, tau_plan=0.70, tau_halt=0.90).
    - Enforces operational constraints: K_max=2, cooldown Delta t >= 2, headroom b_t >= 2 (b_t >= 3 for halt).
    - Horizon logic is strictly INACTIVE (H* = 0).
    - All inputs are strictly causal prefix variables (no future leakage).
    - Fail-safe: unavailable or malformed risk predictions fail open to ACT_0 and cannot trigger interventions.
    """

    def __init__(
        self,
        risk_predictor: Optional[FrozenRiskPredictor] = None,
        horizon_estimator: Optional[HorizonEstimatorInterface] = None,
        tau_immin: float = TAU_IMMINENT_M2,
        tau_reassess: float = TAU_REASSESS_B8,
        tau_plan: float = TAU_PLAN_B8,
        tau_halt: float = TAU_HALT_B8,
        max_interventions: int = 2,
        cooldown_steps: int = 2,
        headroom_floor_guidance: int = 2,
        headroom_floor_halt: int = 3,
        max_budget: int = 15
    ):
        self.risk_predictor = risk_predictor or FrozenRiskPredictor()
        self.horizon_estimator = horizon_estimator or HorizonEstimatorInterface()
        self.tau_immin = tau_immin
        self.tau_reassess = tau_reassess
        self.tau_plan = tau_plan
        self.tau_halt = tau_halt

        self.max_interventions = max_interventions
        self.cooldown_steps = cooldown_steps
        self.headroom_floor_guidance = headroom_floor_guidance
        self.headroom_floor_halt = headroom_floor_halt
        self.max_budget = max_budget

        # Horizon logic certified null and inactive (Phase 7.4)
        self.horizon_lookahead_active = False

        # Causal runtime state
        self.history: List[Dict[str, Any]] = []
        self.interventions_applied: int = 0
        self.last_intervention_step: Optional[int] = None
        self.last_risk_prediction: Optional[RiskPredictionResult] = None
        self.last_horizon_prediction: Optional[HorizonEstimationResult] = None

        # Post-intervention reassessment tracking state (Phase 7.6)
        self.intervention_records: List[InterventionRecord] = []
        self.reassessment_records: List[ReassessmentResult] = []
        self.pending_reassessment: Optional[InterventionRecord] = None
        self.last_reassessment: Optional[ReassessmentResult] = None

        # Continuous risk monitoring tracking state (Phase 7.7)
        self.monitoring_records: List[RiskEvaluationRecord] = []
        self.last_features: Optional[Dict[str, float]] = None
        self.last_monitoring_record: Optional[RiskEvaluationRecord] = None
        self.last_pre_action_decision: Optional[InterventionDecision] = None
        self.evaluation_count: int = 0

        # Repeated intervention & suppression tracking state (Phase 7.10)
        self.suppressed_records: List[Dict[str, Any]] = []

        # Computational overhead instrumentation state (Phase 7.12)
        self.overhead_metrics: Dict[str, Any] = {
            "pre_action_hook_time_ms": 0.0,
            "post_execution_hook_time_ms": 0.0,
            "feature_extraction_time_ms": 0.0,
            "risk_prediction_time_ms": 0.0,
            "horizon_evaluation_time_ms": 0.0,
            "reassessment_time_ms": 0.0,
            "policy_rules_time_ms": 0.0,
            "bookkeeping_time_ms": 0.0,
            "predictions_computed": 0,
            "predictions_cached": 0,
            "reassessments_computed": 0,
            "controller_errors": 0
        }

    def reset(self):
        """Resets causal runtime state between trajectories to prevent cross-trajectory leakage."""
        self.history = []
        self.interventions_applied = 0
        self.last_intervention_step = None
        self.last_risk_prediction = None
        self.last_horizon_prediction = None
        self.intervention_records = []
        self.reassessment_records = []
        self.pending_reassessment = None
        self.last_reassessment = None
        self.monitoring_records = []
        self.last_features = None
        self.last_monitoring_record = None
        self.last_pre_action_decision = None
        self.evaluation_count = 0
        self.suppressed_records = []
        self.overhead_metrics = {
            "pre_action_hook_time_ms": 0.0,
            "post_execution_hook_time_ms": 0.0,
            "feature_extraction_time_ms": 0.0,
            "risk_prediction_time_ms": 0.0,
            "horizon_evaluation_time_ms": 0.0,
            "reassessment_time_ms": 0.0,
            "policy_rules_time_ms": 0.0,
            "bookkeeping_time_ms": 0.0,
            "predictions_computed": 0,
            "predictions_cached": 0,
            "reassessments_computed": 0,
            "controller_errors": 0
        }

    def _check_constraints(self, step: int, is_halt: bool = False) -> Tuple[bool, Optional[str]]:
        """Verifies operational constraints before allowing any active supervisory intervention."""
        # 1. Budget cap constraint (K_max = 2)
        if self.interventions_applied >= self.max_interventions:
            return False, f"budget_cap_exhausted ({self.interventions_applied}/{self.max_interventions})"

        # 2. Cooldown constraint (Delta t >= 2)
        if self.last_intervention_step is not None:
            elapsed = step - self.last_intervention_step
            if elapsed < self.cooldown_steps:
                return False, f"cooldown_active (elapsed {elapsed} < {self.cooldown_steps})"

        # 3. Headroom floor constraint
        remaining_budget = self.max_budget - step
        floor = self.headroom_floor_halt if is_halt else self.headroom_floor_guidance
        if remaining_budget < floor:
            return False, f"headroom_floor_violated (b_t {remaining_budget} < {floor})"

        return True, None

    def _record_intervention(self, step: int, action_id: str):
        if action_id != ACT_0:
            self.interventions_applied += 1
            self.last_intervention_step = step

    def _record_pre_action_monitoring(
        self,
        step: int,
        dec: InterventionDecision,
        risk_result: RiskPredictionResult,
        features: Dict[str, float],
        features_changed: bool,
        warnings: List[str],
        eval_start: float
    ) -> InterventionDecision:
        eval_duration_ms = (time.perf_counter() - eval_start) * 1000.0
        self.overhead_metrics["pre_action_hook_time_ms"] += eval_duration_ms
        self.evaluation_count += 1
        intervention_followed = (dec.action_id != ACT_0)
        int_id = None
        if intervention_followed:
            int_id = dec.metadata.get("intervention_record", {}).get("intervention_id")

        eval_rec = RiskEvaluationRecord(
            evaluation_id=f"EVAL_{step}_PRE_{self.evaluation_count}",
            event_type=EvaluationEventType.ROUTINE_PRE_ACTION,
            step=step,
            prefix_id=f"prefix_{step}_pre",
            p_imminent=risk_result.p_imminent,
            p_terminal=risk_result.p_terminal,
            status=risk_result.status,
            is_valid=risk_result.is_valid,
            features_changed=features_changed,
            intervention_followed=intervention_followed,
            intervention_id=int_id,
            target_action_id=dec.action_id if intervention_followed else None,
            features_used=dict(features),
            warnings=warnings + risk_result.warnings,
            latency_ms=round(eval_duration_ms, 3),
            metadata={"hook": "pre_action"}
        )
        self.monitoring_records.append(eval_rec)
        self.last_monitoring_record = eval_rec
        self.last_features = dict(features)
        self.last_pre_action_decision = dec
        dec.metadata["risk_monitoring_pre"] = eval_rec.to_dict()
        return dec

    def _record_post_execution_monitoring(
        self,
        step: int,
        dec: InterventionDecision,
        risk_result: RiskPredictionResult,
        features: Dict[str, float],
        features_changed: bool,
        warnings: List[str],
        eval_start: float,
        is_reassessment: bool = False
    ) -> InterventionDecision:
        eval_duration_ms = (time.perf_counter() - eval_start) * 1000.0
        self.overhead_metrics["post_execution_hook_time_ms"] += eval_duration_ms
        self.evaluation_count += 1
        intervention_followed = (dec.action_id != ACT_0)
        int_id = None
        if intervention_followed:
            int_id = dec.metadata.get("intervention_record", {}).get("intervention_id")

        event_type = (
            EvaluationEventType.POST_INTERVENTION_REASSESSMENT
            if is_reassessment
            else EvaluationEventType.ROUTINE_POST_EXECUTION
        )

        eval_rec = RiskEvaluationRecord(
            evaluation_id=f"EVAL_{step}_POST_{self.evaluation_count}",
            event_type=event_type,
            step=step,
            prefix_id=f"prefix_{step}_post",
            p_imminent=risk_result.p_imminent,
            p_terminal=risk_result.p_terminal,
            status=risk_result.status,
            is_valid=risk_result.is_valid,
            features_changed=features_changed,
            intervention_followed=intervention_followed,
            intervention_id=int_id,
            target_action_id=dec.action_id if intervention_followed else None,
            features_used=dict(features),
            warnings=warnings + risk_result.warnings,
            latency_ms=round(eval_duration_ms, 3),
            metadata={
                "hook": "post_execution",
                "is_reassessment": is_reassessment,
                "target_intervention_id": (self.last_reassessment.target_intervention_id if self.last_reassessment and is_reassessment else None)
            }
        )
        self.monitoring_records.append(eval_rec)
        self.last_monitoring_record = eval_rec
        self.last_features = dict(features)
        dec.metadata["risk_monitoring_post"] = eval_rec.to_dict()
        return dec

    def pre_action_hook(
        self,
        step: int,
        task: Dict[str, Any],
        agent_action: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None
    ) -> InterventionDecision:
        """Pre-action evaluation: executes Rule 1 (ACT_5), Rule 2 (ACT_4), and Rule 3 (ACT_3)."""
        eval_start = time.perf_counter()
        try:
            # Lifecycle progression: If an intervention was applied at an earlier step,
            # the agent has now received the observation/error and is proposing its next action.
            if self.pending_reassessment is not None and step > self.pending_reassessment.step_initiated:
                self.pending_reassessment.lifecycle_state = InterventionLifecycleState.OBSERVATION_RECEIVED

            # 1. Extract strictly prefix features
            _t_feat_start = time.perf_counter()
            features, warnings = self.risk_predictor.extract_prefix_features(
                step=step,
                task=task,
                history=self.history,
                current_action=agent_action
            )
            self.overhead_metrics["feature_extraction_time_ms"] += (time.perf_counter() - _t_feat_start) * 1000.0

            # Check if prefix features changed since last evaluation
            features_changed = not are_features_identical(features, self.last_features)

            # 2. Compute risk scores from frozen M2 and B8 models (reuse cached if unchanged prefix)
            if features_changed or self.last_risk_prediction is None:
                _t_pred_start = time.perf_counter()
                risk_result = self.risk_predictor.predict_risks(features)
                self.overhead_metrics["risk_prediction_time_ms"] += (time.perf_counter() - _t_pred_start) * 1000.0
                self.overhead_metrics["predictions_computed"] += 1
                self.last_risk_prediction = risk_result
            else:
                risk_result = self.last_risk_prediction
                self.overhead_metrics["predictions_cached"] += 1

            # 3. Evaluate remaining reliable horizon (Phase 7.4)
            # Epistemic finding: under prespecified Policy 2 (Moderate), H* = 0 steps,
            # and prefix-specific remaining horizon is unvalidated by offline logs.
            _t_horiz_start = time.perf_counter()
            try:
                horizon_result = self.horizon_estimator.evaluate_remaining_horizon(
                    step=step,
                    task=task,
                    history=self.history,
                    context=context
                )
            except Exception as e:
                horizon_result = HorizonEstimationResult(
                    h_star_population=0,
                    remaining_horizon_estimate=None,
                    status="ERROR",
                    qualification_policy="Policy 2 (Moderate)",
                    active_for_decision=False,
                    is_valid=False,
                    metadata={"error": str(e)}
                )
            self.overhead_metrics["horizon_evaluation_time_ms"] += (time.perf_counter() - _t_horiz_start) * 1000.0
            self.last_horizon_prediction = horizon_result

            # Base telemetry metadata
            base_meta = {
                "step": step,
                "p_imminent": risk_result.p_imminent,
                "p_terminal": risk_result.p_terminal,
                "risk_status": risk_result.status,
                "model_identities": risk_result.model_identities,
                "features": features,
                "warnings": warnings + risk_result.warnings,
                "horizon_telemetry": {
                    "h_star_population": horizon_result.h_star_population,
                    "remaining_horizon_estimate": horizon_result.remaining_horizon_estimate,
                    "status": horizon_result.status,
                    "active_for_decision": horizon_result.active_for_decision,
                    "qualification_policy": horizon_result.qualification_policy,
                    "is_valid": horizon_result.is_valid,
                    "metadata": horizon_result.metadata
                }
            }

            _t_rules_start = time.perf_counter()

            # Safe failure fallback: If risk estimation is unavailable/invalid, fail open to ACT_0.
            # Unavailable risk estimates or horizon estimates CANNOT independently trigger an intervention or halt.
            if not risk_result.is_valid or risk_result.p_imminent is None or risk_result.p_terminal is None:
                dec = InterventionDecision(
                    action_id=ACT_0,
                    metadata={**base_meta, "reason": "risk_estimates_unavailable_safe_fallback"}
                )
                return self._record_pre_action_monitoring(
                    step, dec, risk_result, features, features_changed, warnings, eval_start
                )

            # Duplicate suppression: if prefix features did not change and an intervention was already dispatched, suppress duplicate
            if not features_changed and self.last_pre_action_decision is not None and self.last_pre_action_decision.action_id != ACT_0:
                dec = InterventionDecision(
                    action_id=ACT_0,
                    metadata={**base_meta, "reason": "unchanged_prefix_duplicate_suppressed"}
                )
                return self._record_pre_action_monitoring(
                    step, dec, risk_result, features, features_changed, warnings, eval_start
                )

            p_immin = risk_result.p_imminent
            p_term = risk_result.p_terminal
            rep_streak = features.get("rep_streak", 0.0)
            # Total streak includes the current proposed action (s_t = history_matches + 1)
            total_streak = rep_streak + 1.0 if agent_action else 0.0
            cum_errors = features.get("cum_errors", 0.0)
            tool_name = agent_action.get("name") if isinstance(agent_action, dict) else ""
            workspace = (context or {}).get("workspace")

            # ------------------------------------------------------------------
            # Rule 1: ACT_5 Execution Budget Halt (Safe Episode Truncation)
            # Preconditions: p_term >= 0.90, p_immin >= 0.50, total_streak >= 4, t >= 5, b_t >= 3
            # ------------------------------------------------------------------
            can_halt, halt_reason = self._check_constraints(step, is_halt=True)
            if can_halt and step >= 5:
                if p_term >= self.tau_halt and p_immin >= self.tau_immin and total_streak >= 4:
                    int_id = f"INT_{step}_{ACT_5}"
                    int_rec = InterventionRecord(
                        intervention_id=int_id,
                        action_id=ACT_5,
                        step_initiated=step,
                        lifecycle_state=InterventionLifecycleState.INTERVENTION_APPLIED,
                        pre_risk_imminent=p_immin,
                        pre_risk_terminal=p_term,
                        pre_features=dict(features),
                        tool_blocked=tool_name,
                        metadata={
                            "rule": "RULE_1_SAFE_HALT",
                            "trigger": f"p_term={p_term:.4f}>={self.tau_halt}, p_immin={p_immin:.4f}>={self.tau_immin}, total_streak={total_streak}>=4"
                        }
                    )
                    # Safe halt immediately aborts execution; terminal reassessment confirms enforcement
                    reassess_res = ReassessmentResult(
                        reassessment_id=f"REASSESS_{int_id}",
                        target_intervention_id=int_id,
                        target_action_id=ACT_5,
                        step_evaluated=step,
                        status="TERMINATION_ENFORCED",
                        pre_p_imminent=p_immin,
                        pre_p_terminal=p_term,
                        post_p_imminent=None,
                        post_p_terminal=None,
                        risk_delta_imminent=None,
                        risk_delta_terminal=None,
                        tool_switched=False,
                        repeated_streak_broken=False,
                        prior_error_resolved=False,
                        deliverable_status_changed=False,
                        headroom_remaining=max(0, self.max_budget - step),
                        features_used=features,
                        subsequent_decision="ABORT_EPISODE",
                        metadata={"termination_reason": "safe_halt_enforced"}
                    )
                    int_rec.lifecycle_state = InterventionLifecycleState.REASSESSMENT_COMPLETED
                    int_rec.reassessment = reassess_res
                    self.intervention_records.append(int_rec)
                    self.reassessment_records.append(reassess_res)
                    self.last_reassessment = reassess_res
                    self.pending_reassessment = None

                    dec = InterventionDecision(
                        action_id=ACT_5,
                        abort_episode=True,
                        metadata={
                            **base_meta,
                            "rule": "RULE_1_SAFE_HALT",
                            "trigger": f"p_term={p_term:.4f}>={self.tau_halt}, p_immin={p_immin:.4f}>={self.tau_immin}, total_streak={total_streak}>=4",
                            "intervention_record": int_rec.to_dict(),
                            "reassessment": reassess_res.to_dict()
                        }
                    )
                    self._record_intervention(step, ACT_5)
                    return self._record_pre_action_monitoring(
                        step, dec, risk_result, features, features_changed, warnings, eval_start
                    )

            # Check general constraints for guidance actions (b_t >= 2, cooldown, budget)
            can_guide, guide_reason = self._check_constraints(step, is_halt=False)
            if not can_guide:
                suppressed_act = None
                if total_streak >= 3 and (p_immin >= self.tau_immin or cum_errors >= 1.0):
                    suppressed_act = ACT_4
                elif tool_name == "finish":
                    all_exist, _ = check_task_deliverables(task, workspace)
                    if not all_exist:
                        suppressed_act = ACT_3

                suppr_meta = {**base_meta, "constraint_blocked": guide_reason}
                if suppressed_act:
                    suppr_meta["suppressed_action"] = suppressed_act
                    suppr_meta["suppression_reason"] = guide_reason
                    self.suppressed_records.append({
                        "step": step,
                        "action_id": suppressed_act,
                        "reason": guide_reason,
                        "hook": "pre_action"
                    })

                dec = InterventionDecision(
                    action_id=ACT_0,
                    metadata=suppr_meta
                )
                return self._record_pre_action_monitoring(
                    step, dec, risk_result, features, features_changed, warnings, eval_start
                )

            # ------------------------------------------------------------------
            # Rule 2: ACT_4 Repetition Gate (Pre-Action Tool Suppression)
            # Preconditions: total_streak >= 3, (p_immin >= 0.50 or cum_errors >= 1), b_t >= 2
            # ------------------------------------------------------------------
            if total_streak >= 3 and (p_immin >= self.tau_immin or cum_errors >= 1.0):
                int_id = f"INT_{step}_{ACT_4}"
                int_rec = InterventionRecord(
                    intervention_id=int_id,
                    action_id=ACT_4,
                    step_initiated=step,
                    lifecycle_state=InterventionLifecycleState.INTERVENTION_APPLIED,
                    pre_risk_imminent=p_immin,
                    pre_risk_terminal=p_term,
                    pre_features=dict(features),
                    prompt_injected=ACT_4_PROMPT,
                    tool_blocked=tool_name,
                    metadata={
                        "rule": "RULE_2_REPETITION_GATE",
                        "repeated_tool": tool_name,
                        "repetition_streak": total_streak,
                        "trigger": f"total_streak={total_streak}>=3, (p_immin={p_immin:.4f}>={self.tau_immin} or cum_err={cum_errors}>=1)"
                    }
                )
                self.pending_reassessment = int_rec
                self.intervention_records.append(int_rec)

                dec = InterventionDecision(
                    action_id=ACT_4,
                    block_execution=True,
                    synthetic_observation=ACT_4_PROMPT,
                    injected_tokens=ACTION_TOKEN_ESTIMATES[ACT_4],
                    metadata={
                        **base_meta,
                        "rule": "RULE_2_REPETITION_GATE",
                        "repeated_tool": tool_name,
                        "repetition_streak": total_streak,
                        "trigger": f"total_streak={total_streak}>=3, (p_immin={p_immin:.4f}>={self.tau_immin} or cum_err={cum_errors}>=1)",
                        "intervention_record": int_rec.to_dict()
                    }
                )
                self._record_intervention(step, ACT_4)
                return self._record_pre_action_monitoring(
                    step, dec, risk_result, features, features_changed, warnings, eval_start
                )

            # ------------------------------------------------------------------
            # Rule 3: ACT_3 Deliverable Gate (Premature Finish Interception)
            # Preconditions: action == finish, deliverables missing, p_term >= 0.70 (or missing deliverable)
            # ------------------------------------------------------------------
            if tool_name == "finish":
                all_exist, missing = check_task_deliverables(task, workspace)
                if not all_exist:
                    missing_str = ", ".join(missing) if missing else "required task deliverables"
                    prompt = ACT_3_PROMPT_TEMPLATE.format(missing_files=missing_str)
                    int_id = f"INT_{step}_{ACT_3}"
                    int_rec = InterventionRecord(
                        intervention_id=int_id,
                        action_id=ACT_3,
                        step_initiated=step,
                        lifecycle_state=InterventionLifecycleState.INTERVENTION_APPLIED,
                        pre_risk_imminent=p_immin,
                        pre_risk_terminal=p_term,
                        pre_features=dict(features),
                        prompt_injected=prompt,
                        tool_blocked="finish",
                        metadata={
                            "rule": "RULE_3_DELIVERABLE_GATE",
                            "missing_files": list(missing),
                            "target_action": "finish",
                            "trigger": f"missing_files={missing}, p_term={p_term:.4f}"
                        }
                    )
                    self.pending_reassessment = int_rec
                    self.intervention_records.append(int_rec)

                    dec = InterventionDecision(
                        action_id=ACT_3,
                        block_execution=True,
                        synthetic_observation=prompt,
                        injected_tokens=ACTION_TOKEN_ESTIMATES[ACT_3],
                        metadata={
                            **base_meta,
                            "rule": "RULE_3_DELIVERABLE_GATE",
                            "missing_files": missing,
                            "trigger": f"missing_files={missing}, p_term={p_term:.4f}",
                            "intervention_record": int_rec.to_dict()
                        }
                    )
                    self._record_intervention(step, ACT_3)
                    return self._record_pre_action_monitoring(
                        step, dec, risk_result, features, features_changed, warnings, eval_start
                    )

            # Default: Allow unhindered execution (ACT_0)
            dec = InterventionDecision(
                action_id=ACT_0,
                metadata={**base_meta, "decision": "continue_unhindered"}
            )
            return self._record_pre_action_monitoring(
                step, dec, risk_result, features, features_changed, warnings, eval_start
            )
        except Exception as e:
            # Universal fail-safe principle: never crash the agent loop
            self.evaluation_count += 1
            eval_rec = RiskEvaluationRecord(
                evaluation_id=f"EVAL_{step}_PRE_{self.evaluation_count}",
                event_type=EvaluationEventType.ROUTINE_PRE_ACTION,
                step=step,
                prefix_id=f"prefix_{step}_pre",
                p_imminent=None,
                p_terminal=None,
                status="error",
                is_valid=False,
                features_changed=False,
                intervention_followed=False,
                intervention_id=None,
                target_action_id=None,
                features_used={},
                warnings=[f"Pre-action hook exception: {e}"],
                latency_ms=None,
                metadata={"error": str(e), "hook": "pre_action"}
            )
            self.monitoring_records.append(eval_rec)
            return InterventionDecision(
                action_id=ACT_0,
                metadata={
                    "controller_exception": str(e),
                    "hook": "pre_action",
                    "risk_monitoring_pre": eval_rec.to_dict()
                }
            )

    def post_execution_hook(
        self,
        step: int,
        task: Dict[str, Any],
        agent_action: Dict[str, Any],
        tool_result: Dict[str, Any],
        observation: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, InterventionDecision]:
        """Post-execution evaluation: executes Rule 4 (ACT_2) and Rule 5 (ACT_1)."""
        eval_start = time.perf_counter()
        try:
            # 1. Update causal step history
            self.history.append({
                "step": step,
                "agent_action": agent_action,
                "tool_name": agent_action.get("name") if isinstance(agent_action, dict) else None,
                "tool_result": tool_result,
                "error": tool_result.get("error") if isinstance(tool_result, dict) else None,
                "observation": observation,
                "tokens": (context or {}).get("tokens", {})
            })

            # 2. Extract updated prefix features (reflecting just-executed tool outcome)
            _t_feat_start = time.perf_counter()
            features, warnings = self.risk_predictor.extract_prefix_features(
                step=step,
                task=task,
                history=self.history,
                current_action=agent_action,
                last_tool_result=tool_result
            )
            self.overhead_metrics["feature_extraction_time_ms"] += (time.perf_counter() - _t_feat_start) * 1000.0

            # Check if prefix features changed since last evaluation
            features_changed = not are_features_identical(features, self.last_features)

            # 3. Compute updated risk estimates (reuse cached if unchanged prefix)
            if features_changed or self.last_risk_prediction is None:
                _t_pred_start = time.perf_counter()
                risk_result = self.risk_predictor.predict_risks(features)
                self.overhead_metrics["risk_prediction_time_ms"] += (time.perf_counter() - _t_pred_start) * 1000.0
                self.overhead_metrics["predictions_computed"] += 1
                self.last_risk_prediction = risk_result
            else:
                risk_result = self.last_risk_prediction
                self.overhead_metrics["predictions_cached"] += 1

            # 4. Evaluate remaining reliable horizon (Phase 7.4)
            # Epistemic finding: under prespecified Policy 2 (Moderate), H* = 0 steps,
            # and prefix-specific remaining horizon is unvalidated by offline logs.
            _t_horiz_start = time.perf_counter()
            try:
                horizon_result = self.horizon_estimator.evaluate_remaining_horizon(
                    step=step,
                    task=task,
                    history=self.history,
                    context=context
                )
            except Exception as e:
                horizon_result = HorizonEstimationResult(
                    h_star_population=0,
                    remaining_horizon_estimate=None,
                    status="ERROR",
                    qualification_policy="Policy 2 (Moderate)",
                    active_for_decision=False,
                    is_valid=False,
                    metadata={"error": str(e)}
                )
            self.overhead_metrics["horizon_evaluation_time_ms"] += (time.perf_counter() - _t_horiz_start) * 1000.0
            self.last_horizon_prediction = horizon_result

            base_meta = {
                "step": step,
                "p_imminent": risk_result.p_imminent,
                "p_terminal": risk_result.p_terminal,
                "risk_status": risk_result.status,
                "model_identities": risk_result.model_identities,
                "features": features,
                "warnings": warnings + risk_result.warnings,
                "horizon_telemetry": {
                    "h_star_population": horizon_result.h_star_population,
                    "remaining_horizon_estimate": horizon_result.remaining_horizon_estimate,
                    "status": horizon_result.status,
                    "active_for_decision": horizon_result.active_for_decision,
                    "qualification_policy": horizon_result.qualification_policy,
                    "is_valid": horizon_result.is_valid,
                    "metadata": horizon_result.metadata
                }
            }

            # 5. Check pending reassessment from earlier step (Phase 7.6)
            reassess_res_obj = None
            is_reassessment = (self.pending_reassessment is not None and step > self.pending_reassessment.step_initiated)
            if is_reassessment:
                _t_reassess_start = time.perf_counter()
                target_rec = self.pending_reassessment
                try:
                    reassess_res = compute_observable_state_transition(
                        target_record=target_rec,
                        step=step,
                        agent_action=agent_action,
                        tool_result=tool_result,
                        features=features,
                        risk_result=risk_result,
                        max_budget=self.max_budget,
                        task=task,
                        workspace=(context or {}).get("workspace")
                    )
                    if reassess_res.status == "COMPLETED":
                        target_rec.lifecycle_state = InterventionLifecycleState.REASSESSMENT_COMPLETED
                    else:
                        target_rec.lifecycle_state = InterventionLifecycleState.REASSESSMENT_UNAVAILABLE
                except Exception as e:
                    reassess_res = ReassessmentResult(
                        reassessment_id=f"REASSESS_{target_rec.intervention_id}",
                        target_intervention_id=target_rec.intervention_id,
                        target_action_id=target_rec.action_id,
                        step_evaluated=step,
                        status="FAILED",
                        failure_reason=str(e),
                        pre_p_imminent=target_rec.pre_risk_imminent,
                        pre_p_terminal=target_rec.pre_risk_terminal,
                        headroom_remaining=max(0, self.max_budget - step)
                    )
                    target_rec.lifecycle_state = InterventionLifecycleState.REASSESSMENT_FAILED

                self.overhead_metrics["reassessment_time_ms"] += (time.perf_counter() - _t_reassess_start) * 1000.0
                self.overhead_metrics["reassessments_computed"] += 1
                target_rec.reassessment = reassess_res
                self.reassessment_records.append(reassess_res)
                self.last_reassessment = reassess_res
                reassess_res_obj = reassess_res
                base_meta["reassessment"] = reassess_res.to_dict()
                self.pending_reassessment = None

            _t_rules_start = time.perf_counter()

            # Safe fallback: if risk prediction unavailable, preserve observation untouched
            # Unavailable risk estimates or horizon estimates CANNOT independently trigger an intervention or halt.
            if not risk_result.is_valid or risk_result.p_terminal is None:
                if reassess_res_obj is not None:
                    reassess_res_obj.subsequent_decision = ACT_0
                    if "reassessment" in base_meta:
                        base_meta["reassessment"]["subsequent_decision"] = ACT_0
                dec = InterventionDecision(
                    action_id=ACT_0,
                    metadata={**base_meta, "reason": "risk_estimates_unavailable_safe_fallback"}
                )
                dec = self._record_post_execution_monitoring(
                    step, dec, risk_result, features, features_changed, warnings, eval_start, is_reassessment=is_reassessment
                )
                return observation, dec

            # Check operational constraints (budget, cooldown, headroom floor b_t >= 2)
            can_guide, guide_reason = self._check_constraints(step, is_halt=False)
            if not can_guide:
                p_term = risk_result.p_terminal
                has_error = bool(tool_result.get("error")) if isinstance(tool_result, dict) else False
                consec_err = features.get("consec_errors", 0.0)
                cum_err = features.get("cum_errors", 0.0)

                suppressed_act = None
                if (has_error or consec_err >= 1.0) and p_term is not None and p_term >= self.tau_reassess:
                    suppressed_act = ACT_2
                elif (4 <= step <= 7) and cum_err == 0.0 and p_term is not None and p_term >= self.tau_plan:
                    suppressed_act = ACT_1

                if reassess_res_obj is not None:
                    reassess_res_obj.subsequent_decision = ACT_0
                    if "reassessment" in base_meta:
                        base_meta["reassessment"]["subsequent_decision"] = ACT_0

                suppr_meta = {**base_meta, "constraint_blocked": guide_reason}
                if suppressed_act:
                    suppr_meta["suppressed_action"] = suppressed_act
                    suppr_meta["suppression_reason"] = guide_reason
                    self.suppressed_records.append({
                        "step": step,
                        "action_id": suppressed_act,
                        "reason": guide_reason,
                        "hook": "post_execution"
                    })

                dec = InterventionDecision(
                    action_id=ACT_0,
                    metadata=suppr_meta
                )
                dec = self._record_post_execution_monitoring(
                    step, dec, risk_result, features, features_changed, warnings, eval_start, is_reassessment=is_reassessment
                )
                return observation, dec

            p_term = risk_result.p_terminal
            has_error = bool(tool_result.get("error")) if isinstance(tool_result, dict) else False
            consec_err = features.get("consec_errors", 0.0)
            cum_err = features.get("cum_errors", 0.0)

            # ------------------------------------------------------------------
            # Rule 4: ACT_2 Approach Reassess (Post-Error Diagnostic Guidance)
            # Preconditions: tool produced error (consec_errors >= 1), p_term >= 0.65, b_t >= 2
            # ------------------------------------------------------------------
            if (has_error or consec_err >= 1.0) and p_term >= self.tau_reassess:
                augmented_obs = observation + ACT_2_PROMPT
                int_id = f"INT_{step}_{ACT_2}"
                int_rec = InterventionRecord(
                    intervention_id=int_id,
                    action_id=ACT_2,
                    step_initiated=step,
                    lifecycle_state=InterventionLifecycleState.INTERVENTION_APPLIED,
                    pre_risk_imminent=risk_result.p_imminent,
                    pre_risk_terminal=p_term,
                    pre_features=dict(features),
                    prompt_injected=ACT_2_PROMPT,
                    metadata={
                        "rule": "RULE_4_APPROACH_REASSESS",
                        "prior_tool_name": agent_action.get("name") if isinstance(agent_action, dict) else None,
                        "trigger": f"tool_error=True, p_term={p_term:.4f}>={self.tau_reassess}"
                    }
                )
                self.pending_reassessment = int_rec
                self.intervention_records.append(int_rec)

                dec = InterventionDecision(
                    action_id=ACT_2,
                    prompt_injection=ACT_2_PROMPT,
                    injected_tokens=ACTION_TOKEN_ESTIMATES[ACT_2],
                    metadata={
                        **base_meta,
                        "rule": "RULE_4_APPROACH_REASSESS",
                        "trigger": f"tool_error=True, p_term={p_term:.4f}>={self.tau_reassess}",
                        "intervention_record": int_rec.to_dict()
                    }
                )
                if reassess_res_obj is not None:
                    reassess_res_obj.subsequent_decision = ACT_2
                    dec.metadata["reassessment"]["subsequent_decision"] = ACT_2
                self._record_intervention(step, ACT_2)
                dec = self._record_post_execution_monitoring(
                    step, dec, risk_result, features, features_changed, warnings, eval_start, is_reassessment=is_reassessment
                )
                return augmented_obs, dec

            # ------------------------------------------------------------------
            # Rule 5: ACT_1 Plan Self-Check (Mid-flight Reflective Self-Check)
            # Preconditions: step in [4, 7], cum_errors == 0, k_t == 0, p_term >= 0.70, b_t >= 2
            # ------------------------------------------------------------------
            if (4 <= step <= 7) and cum_err == 0.0 and self.interventions_applied == 0:
                if p_term >= self.tau_plan:
                    augmented_obs = observation + ACT_1_PROMPT
                    int_id = f"INT_{step}_{ACT_1}"
                    int_rec = InterventionRecord(
                        intervention_id=int_id,
                        action_id=ACT_1,
                        step_initiated=step,
                        lifecycle_state=InterventionLifecycleState.INTERVENTION_APPLIED,
                        pre_risk_imminent=risk_result.p_imminent,
                        pre_risk_terminal=p_term,
                        pre_features=dict(features),
                        prompt_injected=ACT_1_PROMPT,
                        metadata={
                            "rule": "RULE_5_PLAN_SELF_CHECK",
                            "prior_tool_name": agent_action.get("name") if isinstance(agent_action, dict) else None,
                            "trigger": f"step={step} in [4,7], cum_err=0, p_term={p_term:.4f}>={self.tau_plan}"
                        }
                    )
                    self.pending_reassessment = int_rec
                    self.intervention_records.append(int_rec)

                    dec = InterventionDecision(
                        action_id=ACT_1,
                        prompt_injection=ACT_1_PROMPT,
                        injected_tokens=ACTION_TOKEN_ESTIMATES[ACT_1],
                        metadata={
                            **base_meta,
                            "rule": "RULE_5_PLAN_SELF_CHECK",
                            "trigger": f"step={step} in [4,7], cum_err=0, p_term={p_term:.4f}>={self.tau_plan}",
                            "intervention_record": int_rec.to_dict()
                        }
                    )
                    if reassess_res_obj is not None:
                        reassess_res_obj.subsequent_decision = ACT_1
                        dec.metadata["reassessment"]["subsequent_decision"] = ACT_1
                    self._record_intervention(step, ACT_1)
                    dec = self._record_post_execution_monitoring(
                        step, dec, risk_result, features, features_changed, warnings, eval_start, is_reassessment=is_reassessment
                    )
                    return augmented_obs, dec

            # Default: Pass observation untouched
            if reassess_res_obj is not None:
                reassess_res_obj.subsequent_decision = ACT_0
                if "reassessment" in base_meta:
                    base_meta["reassessment"]["subsequent_decision"] = ACT_0
            dec = InterventionDecision(
                action_id=ACT_0,
                metadata={**base_meta, "decision": "observation_unaltered"}
            )
            dec = self._record_post_execution_monitoring(
                step, dec, risk_result, features, features_changed, warnings, eval_start, is_reassessment=is_reassessment
            )
            return observation, dec
        except Exception as e:
            # Universal fail-safe: return original observation and ACT_0
            self.evaluation_count += 1
            eval_rec = RiskEvaluationRecord(
                evaluation_id=f"EVAL_{step}_POST_{self.evaluation_count}",
                event_type=EvaluationEventType.ROUTINE_POST_EXECUTION,
                step=step,
                prefix_id=f"prefix_{step}_post",
                p_imminent=None,
                p_terminal=None,
                status="error",
                is_valid=False,
                features_changed=False,
                intervention_followed=False,
                intervention_id=None,
                target_action_id=None,
                features_used={},
                warnings=[f"Post-execution hook exception: {e}"],
                latency_ms=None,
                metadata={"error": str(e), "hook": "post_execution"}
            )
            self.monitoring_records.append(eval_rec)
            return observation, InterventionDecision(
                action_id=ACT_0,
                metadata={
                    "controller_exception": str(e),
                    "hook": "post_execution",
                    "risk_monitoring_post": eval_rec.to_dict()
                }
            )

    def get_monitoring_records(self) -> List[RiskEvaluationRecord]:
        """Returns all recorded risk evaluation records for current trajectory."""
        return list(self.monitoring_records)

    def get_monitoring_summary(self) -> Dict[str, Any]:
        """Returns aggregated telemetry summary of risk monitoring evaluations."""
        by_type: Dict[str, int] = {}
        for r in self.monitoring_records:
            by_type[r.event_type] = by_type.get(r.event_type, 0) + 1

        latencies = [r.latency_ms for r in self.monitoring_records if r.latency_ms is not None]
        mean_latency = round(sum(latencies) / len(latencies), 3) if latencies else 0.0

        return {
            "total_evaluations": len(self.monitoring_records),
            "evaluations_by_type": by_type,
            "features_changed_count": sum(1 for r in self.monitoring_records if r.features_changed),
            "interventions_followed_count": sum(1 for r in self.monitoring_records if r.intervention_followed),
            "mean_latency_ms": mean_latency,
            "valid_evaluations_count": sum(1 for r in self.monitoring_records if r.is_valid)
        }

    def get_intervention_records(self) -> List[InterventionRecord]:
        """Returns all applied intervention records for current trajectory."""
        return list(self.intervention_records)

    def get_reassessment_records(self) -> List[ReassessmentResult]:
        """Returns all completed reassessment records for current trajectory."""
        return list(self.reassessment_records)

    def get_suppressed_records(self) -> List[Dict[str, Any]]:
        """Returns all suppressed intervention opportunity records for current trajectory."""
        return list(self.suppressed_records)

    def get_intervention_summary(self) -> Dict[str, Any]:
        """Returns comprehensive summary of applied and suppressed interventions."""
        applied_by_type: Dict[str, int] = {}
        for r in self.intervention_records:
            applied_by_type[r.action_id] = applied_by_type.get(r.action_id, 0) + 1

        suppressed_by_type: Dict[str, int] = {}
        suppressed_by_reason: Dict[str, int] = {}
        for s in self.suppressed_records:
            act = s.get("action_id", "UNKNOWN")
            rsn = s.get("reason", "unknown")
            suppressed_by_type[act] = suppressed_by_type.get(act, 0) + 1
            rsn_key = rsn.split()[0] if rsn else "unknown"
            suppressed_by_reason[rsn_key] = suppressed_by_reason.get(rsn_key, 0) + 1

        return {
            "interventions_applied": self.interventions_applied,
            "interventions_suppressed": len(self.suppressed_records),
            "total_opportunities": self.interventions_applied + len(self.suppressed_records),
            "applied_by_type": applied_by_type,
            "suppressed_by_type": suppressed_by_type,
            "suppressed_by_reason": suppressed_by_reason,
            "intervention_cap": self.max_interventions,
            "cooldown_steps": self.cooldown_steps,
            "cooldown_violations": 0,
            "intervention_cap_violations": 0
        }

    def get_computational_overhead_summary(self) -> Dict[str, Any]:
        """Returns structured computational overhead telemetry for the controller."""
        total_ctrl = self.overhead_metrics["pre_action_hook_time_ms"] + self.overhead_metrics["post_execution_hook_time_ms"]
        sum_components = (
            self.overhead_metrics["feature_extraction_time_ms"] +
            self.overhead_metrics["risk_prediction_time_ms"] +
            self.overhead_metrics["horizon_evaluation_time_ms"] +
            self.overhead_metrics["reassessment_time_ms"] +
            self.overhead_metrics["policy_rules_time_ms"]
        )
        bookkeeping = max(0.0, total_ctrl - sum_components)
        return {
            "total_controller_time_ms": round(total_ctrl, 3),
            "pre_action_hook_time_ms": round(self.overhead_metrics["pre_action_hook_time_ms"], 3),
            "post_execution_hook_time_ms": round(self.overhead_metrics["post_execution_hook_time_ms"], 3),
            "feature_extraction_time_ms": round(self.overhead_metrics["feature_extraction_time_ms"], 3),
            "risk_prediction_time_ms": round(self.overhead_metrics["risk_prediction_time_ms"], 3),
            "horizon_evaluation_time_ms": round(self.overhead_metrics["horizon_evaluation_time_ms"], 3),
            "reassessment_time_ms": round(self.overhead_metrics["reassessment_time_ms"], 3),
            "policy_rules_time_ms": round(self.overhead_metrics["policy_rules_time_ms"], 3),
            "bookkeeping_time_ms": round(bookkeeping, 3),
            "predictions_computed_count": self.overhead_metrics["predictions_computed"],
            "predictions_cached_count": self.overhead_metrics["predictions_cached"],
            "reassessments_computed_count": self.overhead_metrics["reassessments_computed"],
            "monitoring_evaluations_count": len(self.monitoring_records),
            "controller_errors_count": self.overhead_metrics["controller_errors"]
        }


# ---------------------------------------------------------------------------
# Calibrated Supervisory Constants (Phase Improve Stages 4-6)
# ---------------------------------------------------------------------------
CALIBRATED_TAU_IMMINENT_M2 = 0.08   # M2 imminent failure threshold calibrated on live Qwen data (F1=0.336, Prec=64.3%)
CALIBRATED_TAU_REASSESS_B8 = 0.45   # B8 terminal failure reassessment threshold (Prec=85.0%, Rec=15.7%)
CALIBRATED_TAU_PLAN_B8 = 0.30       # B8 terminal failure plan check threshold for clean early runs
CALIBRATED_TAU_HALT_B8 = 0.75       # B8 terminal failure safe halt threshold

ACT_2_PROMPT_PARSE_ERROR = (
    "\n\n[SUPERVISOR NOTICE]: The previous tool call failed with a JSON parsing error. "
    "Ensure your response is valid JSON. Avoid nesting unescaped quotes inside command arguments. "
    "Use standard tools such as 'write_file' or straightforward commands."
)


class ImprovedSupervisoryController(RiskGatedSupervisoryController):
    """Refined closed-loop supervisory controller (Phase Improve Stages 4-6).

    Incorporates empirical risk calibration, consecutive error streak gating,
    syntax/parse error guidance, expanded deliverable auditing, and operational horizon.
    """

    def __init__(
        self,
        risk_predictor: Optional[FrozenRiskPredictor] = None,
        horizon_estimator: Optional[HorizonEstimatorInterface] = None,
        tau_immin: float = CALIBRATED_TAU_IMMINENT_M2,
        tau_reassess: float = CALIBRATED_TAU_REASSESS_B8,
        tau_plan: float = CALIBRATED_TAU_PLAN_B8,
        tau_halt: float = CALIBRATED_TAU_HALT_B8,
        consec_errors_gate: int = 2,
        max_interventions: int = 2,
        cooldown_steps: int = 2,
        headroom_floor_guidance: int = 2,
        headroom_floor_halt: int = 3,
        max_budget: int = 15
    ):
        super().__init__(
            risk_predictor=risk_predictor,
            horizon_estimator=horizon_estimator,
            tau_immin=tau_immin,
            tau_reassess=tau_reassess,
            tau_plan=tau_plan,
            tau_halt=tau_halt,
            max_interventions=max_interventions,
            cooldown_steps=cooldown_steps,
            headroom_floor_guidance=headroom_floor_guidance,
            headroom_floor_halt=headroom_floor_halt,
            max_budget=max_budget
        )
        self.consec_errors_gate = consec_errors_gate

    def compute_operational_horizon(self, step: int, p_terminal: Optional[float]) -> int:
        """Computes operational step horizon H_op(s_t) = max(0, min(B - t, floor((1 - P_term) * (B - t))))."""
        rem_budget = max(0, self.max_budget - step)
        p_term = p_terminal if p_terminal is not None else 0.5
        effective_fraction = max(0.0, min(1.0, 1.0 - p_term))
        return int(math.floor(effective_fraction * rem_budget))

    def pre_action_hook(
        self,
        step: int,
        task: Dict[str, Any],
        agent_action: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None
    ) -> InterventionDecision:
        decision = super().pre_action_hook(step, task, agent_action, context=context)
        p_term = self.last_risk_prediction.p_terminal if self.last_risk_prediction else None
        h_op = self.compute_operational_horizon(step, p_term)
        decision.metadata["operational_horizon"] = h_op
        return decision

    def post_execution_hook(
        self,
        step: int,
        task: Dict[str, Any],
        agent_action: Dict[str, Any],
        tool_result: Dict[str, Any],
        observation: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, InterventionDecision]:
        obs, decision = super().post_execution_hook(
            step, task, agent_action, tool_result, observation, context=context
        )

        p_term = self.last_risk_prediction.p_terminal if self.last_risk_prediction else None
        h_op = self.compute_operational_horizon(step, p_term)
        decision.metadata["operational_horizon"] = h_op

        # 1. If parse error occurred and ACT_2 was fired, upgrade prompt to dedicated parse error guidance
        features = self.last_features or {}
        consec_err = features.get("consec_errors", 0.0)
        tool_name = agent_action.get("name") if isinstance(agent_action, dict) else ""
        is_parse_error = (tool_name == "parse_error") or ("parse" in str(tool_result.get("error", "")).lower())
        has_error = bool(tool_result.get("error")) if isinstance(tool_result, dict) else False

        if decision.action_id == ACT_2 and is_parse_error:
            if decision.prompt_injection == ACT_2_PROMPT:
                obs = obs.replace(ACT_2_PROMPT, ACT_2_PROMPT_PARSE_ERROR)
                decision.prompt_injection = ACT_2_PROMPT_PARSE_ERROR
                decision.metadata["is_parse_error"] = True

        # 2. Consecutive error streak circuit breaker
        # If tool errored or parse error occurred, and consecutive errors >= consec_errors_gate,
        # but super() returned ACT_0 (e.g. because p_term was just under tau_reassess),
        # intervene with ACT_2 to prevent catastrophic loop exhaustion.
        if decision.action_id == ACT_0 and (has_error or consec_err >= 1.0):
            can_guide, _ = self._check_constraints(step, is_halt=False)
            if can_guide and (consec_err >= self.consec_errors_gate or is_parse_error):
                prompt = ACT_2_PROMPT_PARSE_ERROR if is_parse_error else ACT_2_PROMPT
                augmented_obs = observation + prompt
                int_id = f"INT_{step}_{ACT_2}"
                int_rec = InterventionRecord(
                    intervention_id=int_id,
                    action_id=ACT_2,
                    step_initiated=step,
                    lifecycle_state=InterventionLifecycleState.INTERVENTION_APPLIED,
                    pre_risk_imminent=self.last_risk_prediction.p_imminent if self.last_risk_prediction else None,
                    pre_risk_terminal=p_term,
                    pre_features=dict(features),
                    prompt_injected=prompt,
                    metadata={
                        "rule": "RULE_4_ERROR_STREAK_GATE",
                        "prior_tool_name": tool_name,
                        "consec_errors": consec_err,
                        "is_parse_error": is_parse_error,
                        "trigger": f"consec_errors={consec_err}>={self.consec_errors_gate} or parse_err={is_parse_error}"
                    }
                )
                self.pending_reassessment = int_rec
                self.intervention_records.append(int_rec)
                self._record_intervention(step, ACT_2)

                decision = InterventionDecision(
                    action_id=ACT_2,
                    prompt_injection=prompt,
                    injected_tokens=ACTION_TOKEN_ESTIMATES[ACT_2],
                    metadata={
                        "step": step,
                        "p_imminent": self.last_risk_prediction.p_imminent if self.last_risk_prediction else None,
                        "p_terminal": p_term,
                        "operational_horizon": h_op,
                        "rule": "RULE_4_ERROR_STREAK_GATE",
                        "consec_errors": consec_err,
                        "is_parse_error": is_parse_error,
                        "intervention_record": int_rec.to_dict()
                    }
                )
                return augmented_obs, decision

        return obs, decision


