"""Post-Intervention Reassessment Module (Phase 7.6).

Provides the structured infrastructure to evaluate the observable state of the agent
and environment following a supervisory intervention (ACT_1 to ACT_5):
1. Distinguishes full intervention lifecycle states:
   - DECISION_GENERATED
   - INTERVENTION_DISPATCHED
   - INTERVENTION_APPLIED
   - OBSERVATION_RECEIVED
   - REASSESSMENT_COMPLETED
   - REASSESSMENT_UNAVAILABLE
   - REASSESSMENT_FAILED
2. Reassesses observable state changes:
   - Tool switching relative to blocked/warned tool
   - Repetition streak broken
   - Prior error resolution status
   - Deliverable creation progress
   - Remaining budget headroom (b_t = 15 - t)
3. Recomputes post-intervention imminent (M2) and terminal (B8) risk scores strictly
   using current prefix features (never future information or evaluator labels).
4. Maintains fail-open safety: unavailable or malformed inputs produce an explicit
   UNAVAILABLE or FAILED status without crashing or generating spurious interventions.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple


class InterventionLifecycleState:
    """Explicit lifecycle states for supervisory interventions."""
    DECISION_GENERATED = "DECISION_GENERATED"
    INTERVENTION_DISPATCHED = "INTERVENTION_DISPATCHED"
    INTERVENTION_APPLIED = "INTERVENTION_APPLIED"
    OBSERVATION_RECEIVED = "OBSERVATION_RECEIVED"
    REASSESSMENT_COMPLETED = "REASSESSMENT_COMPLETED"
    REASSESSMENT_UNAVAILABLE = "REASSESSMENT_UNAVAILABLE"
    REASSESSMENT_FAILED = "REASSESSMENT_FAILED"


@dataclass
class ReassessmentResult:
    """Structured container for post-intervention reassessment telemetry."""
    reassessment_id: str
    target_intervention_id: str
    target_action_id: str
    step_evaluated: int
    status: str  # "COMPLETED", "UNAVAILABLE", "FAILED", "TERMINATION_ENFORCED"

    # Pre-intervention reference scores
    pre_p_imminent: Optional[float] = None
    pre_p_terminal: Optional[float] = None

    # Recomputed post-intervention risk scores
    post_p_imminent: Optional[float] = None
    post_p_terminal: Optional[float] = None
    risk_delta_imminent: Optional[float] = None  # post - pre
    risk_delta_terminal: Optional[float] = None  # post - pre

    # Observable state transition indicators
    tool_switched: Optional[bool] = None
    repeated_streak_broken: Optional[bool] = None
    prior_error_resolved: Optional[bool] = None
    deliverable_status_changed: Optional[bool] = None
    headroom_remaining: int = 0  # b_t = 15 - step

    # Epistemic & feature audit
    features_used: Dict[str, float] = field(default_factory=dict)
    subsequent_decision: Optional[str] = None
    failure_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes reassessment result to standard JSON-compatible dictionary."""
        return {
            "reassessment_id": self.reassessment_id,
            "target_intervention_id": self.target_intervention_id,
            "target_action_id": self.target_action_id,
            "step_evaluated": self.step_evaluated,
            "status": self.status,
            "pre_p_imminent": self.pre_p_imminent,
            "pre_p_terminal": self.pre_p_terminal,
            "post_p_imminent": self.post_p_imminent,
            "post_p_terminal": self.post_p_terminal,
            "risk_delta_imminent": self.risk_delta_imminent,
            "risk_delta_terminal": self.risk_delta_terminal,
            "tool_switched": self.tool_switched,
            "repeated_streak_broken": self.repeated_streak_broken,
            "prior_error_resolved": self.prior_error_resolved,
            "deliverable_status_changed": self.deliverable_status_changed,
            "headroom_remaining": self.headroom_remaining,
            "subsequent_decision": self.subsequent_decision,
            "failure_reason": self.failure_reason,
            "features_used": self.features_used,
            "metadata": self.metadata
        }


@dataclass
class InterventionRecord:
    """Historical audit record for an initiated supervisory intervention."""
    intervention_id: str
    action_id: str
    step_initiated: int
    lifecycle_state: str
    pre_risk_imminent: Optional[float] = None
    pre_risk_terminal: Optional[float] = None
    pre_features: Dict[str, float] = field(default_factory=dict)
    prompt_injected: Optional[str] = None
    tool_blocked: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    reassessment: Optional[ReassessmentResult] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serializes intervention record to standard JSON-compatible dictionary."""
        return {
            "intervention_id": self.intervention_id,
            "action_id": self.action_id,
            "step_initiated": self.step_initiated,
            "lifecycle_state": self.lifecycle_state,
            "pre_risk_imminent": self.pre_risk_imminent,
            "pre_risk_terminal": self.pre_risk_terminal,
            "prompt_injected": self.prompt_injected,
            "tool_blocked": self.tool_blocked,
            "metadata": self.metadata,
            "reassessment": self.reassessment.to_dict() if self.reassessment else None
        }


def compute_observable_state_transition(
    target_record: InterventionRecord,
    step: int,
    agent_action: Dict[str, Any],
    tool_result: Dict[str, Any],
    features: Dict[str, float],
    risk_result: Any,
    max_budget: int = 15,
    task: Optional[Dict[str, Any]] = None,
    workspace: Any = None
) -> ReassessmentResult:
    """Evaluates causal post-intervention observable transitions and recomputed risks.

    Strictly uses current prefix observations available at turn `step`.
    Does not access future trajectory steps, terminal outcomes, or evaluator labels.
    """
    reassessment_id = f"REASSESS_{target_record.intervention_id}"

    # 1. Check feature and prediction validity
    is_valid_risk = (
        risk_result is not None
        and getattr(risk_result, "is_valid", False)
        and getattr(risk_result, "p_terminal", None) is not None
    )

    # 2. Observable tool switching
    curr_tool = agent_action.get("name") if isinstance(agent_action, dict) else None
    tool_switched = None
    if target_record.tool_blocked:
        tool_switched = (curr_tool != target_record.tool_blocked)
    elif target_record.metadata.get("prior_tool_name"):
        tool_switched = (curr_tool != target_record.metadata.get("prior_tool_name"))

    # 3. Repetition streak indicator
    rep_streak = features.get("rep_streak", 0.0) if isinstance(features, dict) else 0.0
    repeated_streak_broken = (rep_streak < 2.0)

    # 4. Error resolution indicator
    has_error = bool(tool_result.get("error")) if isinstance(tool_result, dict) else False
    prior_error_resolved = not has_error

    # 5. Deliverable change indicator (for ACT_3)
    deliverable_status_changed = None
    if target_record.action_id == "ACT_3" and task and workspace and hasattr(workspace, "get_path"):
        missing_pre = target_record.metadata.get("missing_files", [])
        still_missing = []
        for mf in missing_pre:
            try:
                full_p = workspace.get_path(mf)
                import os
                if not os.path.exists(full_p):
                    still_missing.append(mf)
            except Exception:
                still_missing.append(mf)
        deliverable_status_changed = (len(still_missing) < len(missing_pre))

    # 6. Budget headroom
    headroom = max(0, max_budget - step)

    # 7. Post-intervention risk recomputation
    post_immin = getattr(risk_result, "p_imminent", None) if is_valid_risk else None
    post_term = getattr(risk_result, "p_terminal", None) if is_valid_risk else None

    delta_immin = None
    if post_immin is not None and target_record.pre_risk_imminent is not None:
        delta_immin = round(post_immin - target_record.pre_risk_imminent, 4)

    delta_term = None
    if post_term is not None and target_record.pre_risk_terminal is not None:
        delta_term = round(post_term - target_record.pre_risk_terminal, 4)

    status = "COMPLETED" if is_valid_risk else "UNAVAILABLE"
    failure_reason = None if is_valid_risk else "recomputed_risk_unavailable_or_invalid"

    return ReassessmentResult(
        reassessment_id=reassessment_id,
        target_intervention_id=target_record.intervention_id,
        target_action_id=target_record.action_id,
        step_evaluated=step,
        status=status,
        pre_p_imminent=target_record.pre_risk_imminent,
        pre_p_terminal=target_record.pre_risk_terminal,
        post_p_imminent=post_immin,
        post_p_terminal=post_term,
        risk_delta_imminent=delta_immin,
        risk_delta_terminal=delta_term,
        tool_switched=tool_switched,
        repeated_streak_broken=repeated_streak_broken,
        prior_error_resolved=prior_error_resolved,
        deliverable_status_changed=deliverable_status_changed,
        headroom_remaining=headroom,
        features_used=features if isinstance(features, dict) else {},
        failure_reason=failure_reason,
        metadata={
            "intervention_step": target_record.step_initiated,
            "reassessment_step": step,
            "elapsed_steps": step - target_record.step_initiated
        }
    )
