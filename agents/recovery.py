"""Post-Intervention Recovery Evaluation and Metrics Module (Phase 7.9).

Provides the operational definitions, structured telemetry records, and evaluation
infrastructure to measure observable agent recovery following supervisory interventions
(ACT_1 to ACT_5) in closed-loop execution.

Key Distinctions:
1. Execution Recovery: Agent resumes valid execution after an intervention (takes subsequent action).
2. Error Recovery: Previously observed tool/execution error is followed by a valid/successful action.
3. Behavioral Recovery: Repetition streak or deadlock is interrupted and agent selects alternative tool.
4. Task Recovery: Established task success criteria are achieved (evaluator confirms success=True).
5. Halted Safe (ACT_5): Supervisory termination; treated as termination safety, not task recovery.
6. Indeterminate: Evidence is missing, corrupted, or external crash prevents observable determination.

Denominator Integrity:
- Every metric defines its denominator explicitly.
- Multiple reassessment records for one intervention are NEVER counted as independent recovery events.
- Counterfactual outcomes are never inferred from observational trajectories.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple


class RecoveryType:
    """Operational categories of recovery."""
    EXECUTION_RECOVERY = "EXECUTION_RECOVERY"
    ERROR_RECOVERY = "ERROR_RECOVERY"
    BEHAVIORAL_RECOVERY = "BEHAVIORAL_RECOVERY"
    TASK_RECOVERY = "TASK_RECOVERY"


class RecoveryClassification:
    """Mutually exclusive post-intervention recovery outcomes."""
    TASK_RECOVERED = "TASK_RECOVERED"                  # Task achieved verified success after intervention
    EXECUTION_RESUMED_ONLY = "EXECUTION_RESUMED_ONLY"  # Execution resumed, but task did not achieve success
    UNRECOVERED = "UNRECOVERED"                        # Agent failed to resume, repeated failure, or crashed
    HALTED_SAFE = "HALTED_SAFE"                        # Safe termination via ACT_5 (safety outcome, not task recovery)
    INDETERMINATE = "INDETERMINATE"                    # Missing, corrupt, or unobservable telemetry


@dataclass
class InterventionRecoveryRecord:
    """Structured telemetry record measuring recovery outcomes for a single intervention."""
    trajectory_id: str
    intervention_id: str
    action_id: str
    step_initiated: int
    lifecycle_state: str

    # Observable recovery indicators
    resumed_execution: bool = False
    error_resolved: Optional[bool] = None
    repetition_broken: Optional[bool] = None
    deliverable_created: Optional[bool] = None
    steps_to_first_recovery_signal: Optional[int] = None
    meaningful_progress: Optional[bool] = None

    # Final outcome and classification
    final_task_status: str = "unknown"
    recovery_classification: str = RecoveryClassification.INDETERMINATE

    # Post-intervention resource consumption
    post_intervention_steps_count: int = 0
    post_intervention_tool_calls: int = 0
    post_intervention_tokens: Dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0, "total": 0})
    post_intervention_latency_ms: float = 0.0

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes recovery record to standard dictionary."""
        return {
            "trajectory_id": self.trajectory_id,
            "intervention_id": self.intervention_id,
            "action_id": self.action_id,
            "step_initiated": self.step_initiated,
            "lifecycle_state": self.lifecycle_state,
            "resumed_execution": self.resumed_execution,
            "error_resolved": self.error_resolved,
            "repetition_broken": self.repetition_broken,
            "deliverable_created": self.deliverable_created,
            "steps_to_first_recovery_signal": self.steps_to_first_recovery_signal,
            "meaningful_progress": self.meaningful_progress,
            "final_task_status": self.final_task_status,
            "recovery_classification": self.recovery_classification,
            "post_intervention_steps_count": self.post_intervention_steps_count,
            "post_intervention_tool_calls": self.post_intervention_tool_calls,
            "post_intervention_tokens": dict(self.post_intervention_tokens),
            "post_intervention_latency_ms": round(self.post_intervention_latency_ms, 3),
            "metadata": self.metadata
        }


def evaluate_intervention_recovery(
    intervention: Dict[str, Any],
    all_steps: List[Dict[str, Any]],
    trajectory_metadata: Dict[str, Any]
) -> InterventionRecoveryRecord:
    """Evaluates observable post-intervention recovery for a single supervisory intervention.

    Strictly partitions timeline: only steps occurring strictly after step_initiated
    are considered post-intervention observations.
    """
    trajectory_id = trajectory_metadata.get("trajectory_id", "unknown_traj")
    action_id = intervention.get("action_id", "ACT_0")
    step_initiated = intervention.get("step", 0)

    # Determine unique intervention_id
    interv_meta = intervention.get("metadata", {}) if isinstance(intervention.get("metadata"), dict) else {}
    int_rec_dict = interv_meta.get("intervention_record", {}) if isinstance(interv_meta.get("intervention_record"), dict) else {}
    intervention_id = (
        int_rec_dict.get("intervention_id")
        or interv_meta.get("intervention_id")
        or f"INT_{step_initiated}_{action_id}"
    )
    lifecycle_state = int_rec_dict.get("lifecycle_state", "INTERVENTION_APPLIED")

    # Final task outcome attributes
    eval_result = trajectory_metadata.get("evaluator_result", {}) if isinstance(trajectory_metadata.get("evaluator_result"), dict) else {}
    task_success = trajectory_metadata.get("success", False) or eval_result.get("success", False)
    termination_reason = trajectory_metadata.get("termination_reason", "unknown")

    # Partition steps into strictly post-intervention steps
    post_steps = [
        s for s in all_steps
        if isinstance(s, dict) and s.get("step_number", 0) > step_initiated
    ]

    post_steps_count = len(post_steps)
    post_tool_calls = 0
    post_tokens = {"input": 0, "output": 0, "total": 0}
    post_latency_sec = 0.0

    for s in post_steps:
        # Check if tool was dispatched
        is_blocked = False
        s_interv = s.get("intervention")
        if isinstance(s_interv, dict):
            is_blocked = s_interv.get("blocked", False)
        if s.get("tool_name") and not is_blocked:
            post_tool_calls += 1

        t_data = s.get("tokens", {}) if isinstance(s.get("tokens"), dict) else {}
        post_tokens["input"] += t_data.get("input", 0)
        post_tokens["output"] += t_data.get("output", 0)
        post_tokens["total"] += t_data.get("total", 0)

        lat_data = s.get("latency", {}) if isinstance(s.get("latency"), dict) else {}
        post_latency_sec += lat_data.get("total", 0.0)

    post_latency_ms = post_latency_sec * 1000.0

    # -------------------------------------------------------------------------
    # Case 1: ACT_5 Supervisory Safe Halt
    # -------------------------------------------------------------------------
    if action_id == "ACT_5":
        # By operational definition, ACT_5 aborts execution; execution does not resume
        resumed_execution = False
        if task_success:
            # Independent evaluator verified task success despite halt
            classification = RecoveryClassification.TASK_RECOVERED
        else:
            # Standard safe termination outcome
            classification = RecoveryClassification.HALTED_SAFE

        return InterventionRecoveryRecord(
            trajectory_id=trajectory_id,
            intervention_id=intervention_id,
            action_id=action_id,
            step_initiated=step_initiated,
            lifecycle_state=lifecycle_state,
            resumed_execution=resumed_execution,
            error_resolved=False,
            repetition_broken=False,
            deliverable_created=False,
            steps_to_first_recovery_signal=None,
            meaningful_progress=False,
            final_task_status="supervisor_halt",
            recovery_classification=classification,
            post_intervention_steps_count=0,
            post_intervention_tool_calls=0,
            post_intervention_tokens=post_tokens,
            post_intervention_latency_ms=0.0,
            metadata={
                "halt_reason": interv_meta.get("trigger", "safe_halt_enforced"),
                "rule": "RULE_1_SAFE_HALT"
            }
        )

    # -------------------------------------------------------------------------
    # Case 2: Indeterminate / Missing Telemetry Check
    # -------------------------------------------------------------------------
    if not all_steps and not post_steps and termination_reason in ["unknown", "agent_error"]:
        return InterventionRecoveryRecord(
            trajectory_id=trajectory_id,
            intervention_id=intervention_id,
            action_id=action_id,
            step_initiated=step_initiated,
            lifecycle_state=lifecycle_state,
            resumed_execution=False,
            error_resolved=None,
            repetition_broken=None,
            deliverable_created=None,
            steps_to_first_recovery_signal=None,
            meaningful_progress=None,
            final_task_status=termination_reason,
            recovery_classification=RecoveryClassification.INDETERMINATE,
            post_intervention_steps_count=0,
            metadata={"indeterminate_reason": "missing_or_corrupt_step_telemetry"}
        )

    # -------------------------------------------------------------------------
    # Case 3: Standard Non-Halt Interventions (ACT_1, ACT_2, ACT_3, ACT_4)
    # -------------------------------------------------------------------------
    # 1. Execution Recovery: Did the agent attempt at least one subsequent action?
    resumed_execution = (post_steps_count > 0)

    # 2. Error Recovery: If triggered by error (ACT_2 or error present at intervention step)
    is_error_triggered = (
        action_id == "ACT_2"
        or "tool_error=True" in str(interv_meta.get("trigger", ""))
        or any(s.get("step_number") == step_initiated and s.get("error") for s in all_steps)
    )
    error_resolved = None
    if is_error_triggered:
        if resumed_execution:
            # Check if any post-intervention tool call executed without an error
            # (or without being blocked by supervisor)
            error_resolved = any(
                s.get("error") is None and not (s.get("intervention", {}) or {}).get("blocked", False)
                for s in post_steps
            )
        else:
            error_resolved = False

    # 3. Behavioral Recovery: If triggered by repetition (ACT_4)
    is_repetition_triggered = (
        action_id == "ACT_4"
        or "repetition" in str(interv_meta.get("rule", "")).lower()
    )
    repetition_broken = None
    if is_repetition_triggered:
        repeated_tool = (
            interv_meta.get("repeated_tool")
            or int_rec_dict.get("tool_blocked")
            or intervention.get("metadata", {}).get("tool_blocked")
        )
        if resumed_execution:
            # Check if agent switched tool or executed an unblocked action
            tool_switched = any(s.get("tool_name") != repeated_tool for s in post_steps if s.get("tool_name"))
            streak_broken = any(
                (s.get("intervention", {}).get("metadata", {}).get("reassessment", {}).get("repeated_streak_broken") is True)
                for s in post_steps
            )
            repetition_broken = tool_switched or streak_broken
        else:
            repetition_broken = False

    # 4. Deliverable Recovery: If triggered by deliverable gate (ACT_3)
    is_deliverable_triggered = (action_id == "ACT_3")
    deliverable_created = None
    if is_deliverable_triggered:
        if resumed_execution:
            # Agent attempted to write or produce deliverables after premature finish rejection
            attempted_creation = any(
                s.get("tool_name") in ["write_file", "execute_command", "execute_python"]
                and s.get("error") is None
                for s in post_steps
            )
            reassessment_indicated = any(
                (s.get("intervention", {}).get("metadata", {}).get("reassessment", {}).get("deliverable_status_changed") is True)
                for s in post_steps
            )
            deliverable_created = attempted_creation or reassessment_indicated or task_success
        else:
            deliverable_created = False

    # 5. Steps to first observable recovery signal
    steps_to_recovery = None
    if resumed_execution:
        for idx, s in enumerate(post_steps):
            is_valid_signal = False
            # Signal 1: clean execution without error
            if s.get("error") is None and not (s.get("intervention", {}) or {}).get("blocked", False):
                is_valid_signal = True
            # Signal 2: tool switched away from blocked tool
            if is_repetition_triggered and s.get("tool_name") != repeated_tool:
                is_valid_signal = True
            # Signal 3: task completed successfully
            if s.get("tool_name") == "finish" and task_success:
                is_valid_signal = True

            if is_valid_signal:
                steps_to_recovery = s.get("step_number", step_initiated + idx + 1) - step_initiated
                break

    # 6. Meaningful progress
    meaningful_progress = None
    if resumed_execution:
        meaningful_progress = any(
            s.get("error") is None
            and not (s.get("intervention", {}) or {}).get("blocked", False)
            and s.get("tool_name") is not None
            for s in post_steps
        )
    else:
        meaningful_progress = False

    # 7. Final Classification
    if task_success:
        classification = RecoveryClassification.TASK_RECOVERED
    elif not resumed_execution:
        classification = RecoveryClassification.UNRECOVERED
    else:
        # Execution resumed, but task was not fully successful
        # Distinguish between persistent failure vs execution resumed without task completion
        if is_error_triggered and error_resolved is False:
            classification = RecoveryClassification.UNRECOVERED
        elif is_repetition_triggered and repetition_broken is False:
            classification = RecoveryClassification.UNRECOVERED
        elif is_deliverable_triggered and deliverable_created is False:
            classification = RecoveryClassification.UNRECOVERED
        else:
            classification = RecoveryClassification.EXECUTION_RESUMED_ONLY

    final_task_status = "success" if task_success else termination_reason

    return InterventionRecoveryRecord(
        trajectory_id=trajectory_id,
        intervention_id=intervention_id,
        action_id=action_id,
        step_initiated=step_initiated,
        lifecycle_state=lifecycle_state,
        resumed_execution=resumed_execution,
        error_resolved=error_resolved,
        repetition_broken=repetition_broken,
        deliverable_created=deliverable_created,
        steps_to_first_recovery_signal=steps_to_recovery,
        meaningful_progress=meaningful_progress,
        final_task_status=final_task_status,
        recovery_classification=classification,
        post_intervention_steps_count=post_steps_count,
        post_intervention_tool_calls=post_tool_calls,
        post_intervention_tokens=post_tokens,
        post_intervention_latency_ms=post_latency_ms,
        metadata={
            "termination_reason": termination_reason,
            "task_success": task_success,
            "is_error_triggered": is_error_triggered,
            "is_repetition_triggered": is_repetition_triggered,
            "is_deliverable_triggered": is_deliverable_triggered
        }
    )


def evaluate_trajectory_recovery(trajectory_data: Dict[str, Any]) -> List[InterventionRecoveryRecord]:
    """Extracts all unique interventions from trajectory data and computes recovery metrics for each.

    Strictly guarantees:
    - Exactly ONE recovery record per intervention.
    - Multiple reassessment records for a single intervention are NEVER counted as independent events.
    """
    metadata = trajectory_data.get("metadata", {}) if isinstance(trajectory_data.get("metadata"), dict) else {}
    steps = trajectory_data.get("steps", []) if isinstance(trajectory_data.get("steps"), list) else []

    raw_interventions = metadata.get("interventions", [])
    if not isinstance(raw_interventions, list) or len(raw_interventions) == 0:
        # Also check steps in case metadata["interventions"] was not populated
        seen_steps = set()
        recovered_from_steps = []
        for s in steps:
            interv = s.get("intervention")
            if isinstance(interv, dict) and interv.get("action_id", "ACT_0") != "ACT_0":
                st_num = s.get("step_number", 0)
                if st_num not in seen_steps:
                    seen_steps.add(st_num)
                    recovered_from_steps.append({
                        "step": st_num,
                        "action_id": interv.get("action_id"),
                        "blocked": interv.get("blocked", False),
                        "prompt_injected": interv.get("prompt_injected", False),
                        "injected_tokens": interv.get("injected_tokens", 0),
                        "metadata": interv.get("metadata", {})
                    })
        raw_interventions = recovered_from_steps

    records: List[InterventionRecoveryRecord] = []
    seen_intervention_keys = set()

    for interv in raw_interventions:
        if not isinstance(interv, dict):
            continue
        act_id = interv.get("action_id", "ACT_0")
        if act_id == "ACT_0":
            continue

        step_num = interv.get("step", 0)
        # Deduplication key to prevent duplicate processing
        dedup_key = f"{step_num}_{act_id}"
        if dedup_key in seen_intervention_keys:
            continue
        seen_intervention_keys.add(dedup_key)

        rec = evaluate_intervention_recovery(interv, steps, metadata)
        records.append(rec)

    return records


class RecoveryAggregator:
    """Aggregates intervention recovery records across trajectories with strictly defined denominators."""

    def __init__(self):
        self.records: List[InterventionRecoveryRecord] = []
        self.trajectory_ids: set = set()
        self.trajectories_with_interventions: set = set()
        self.successful_intervention_trajectories: set = set()

    def add_records(self, records: List[InterventionRecoveryRecord], trajectory_id: Optional[str] = None):
        """Adds recovery records from one or more trajectories."""
        for r in records:
            self.records.append(r)
            self.trajectory_ids.add(r.trajectory_id)
            self.trajectories_with_interventions.add(r.trajectory_id)
            if r.final_task_status == "success":
                self.successful_intervention_trajectories.add(r.trajectory_id)
        if trajectory_id:
            self.trajectory_ids.add(trajectory_id)

    def compute_metrics(self) -> Dict[str, Any]:
        """Computes comprehensive recovery metrics with explicit mathematical denominators.

        Denominators:
        - D_total: Total unique supervisory interventions applied
        - D_eligible_resume: Interventions where resumption was possible (excludes ACT_5)
        - D_error: Interventions triggered by error (ACT_2)
        - D_repetition: Interventions triggered by repetition (ACT_4)
        - D_deliverable: Interventions triggered by deliverable gate (ACT_3)
        - D_trajectories_with_interventions: Trajectories experiencing >= 1 intervention
        """
        d_total = len(self.records)

        # Action breakdown
        action_counts = {}
        for r in self.records:
            action_counts[r.action_id] = action_counts.get(r.action_id, 0) + 1

        # Classification counts
        class_counts = {
            RecoveryClassification.TASK_RECOVERED: 0,
            RecoveryClassification.EXECUTION_RESUMED_ONLY: 0,
            RecoveryClassification.UNRECOVERED: 0,
            RecoveryClassification.HALTED_SAFE: 0,
            RecoveryClassification.INDETERMINATE: 0
        }
        for r in self.records:
            c = r.recovery_classification
            class_counts[c] = class_counts.get(c, 0) + 1

        # Denominator: eligible resumption (exclude ACT_5 safe halts)
        eligible_resume_records = [r for r in self.records if r.action_id != "ACT_5"]
        d_eligible_resume = len(eligible_resume_records)
        resumed_count = sum(1 for r in eligible_resume_records if r.resumed_execution)
        resumed_rate = (resumed_count / d_eligible_resume) if d_eligible_resume > 0 else 0.0

        # Denominator: error-triggered interventions
        error_records = [r for r in self.records if r.error_resolved is not None]
        d_error = len(error_records)
        error_resolved_count = sum(1 for r in error_records if r.error_resolved is True)
        error_resolution_rate = (error_resolved_count / d_error) if d_error > 0 else 0.0

        # Denominator: repetition-triggered interventions
        rep_records = [r for r in self.records if r.repetition_broken is not None]
        d_repetition = len(rep_records)
        repetition_broken_count = sum(1 for r in rep_records if r.repetition_broken is True)
        repetition_broken_rate = (repetition_broken_count / d_repetition) if d_repetition > 0 else 0.0

        # Denominator: deliverable-gated interventions
        deliv_records = [r for r in self.records if r.deliverable_created is not None]
        d_deliv = len(deliv_records)
        deliv_created_count = sum(1 for r in deliv_records if r.deliverable_created is True)
        deliv_resolution_rate = (deliv_created_count / d_deliv) if d_deliv > 0 else 0.0

        # Task recovery rates
        # 1. Intervention-level: fraction of interventions leading to task success
        task_recovered_count = class_counts[RecoveryClassification.TASK_RECOVERED]
        task_recovery_rate_intervention = (task_recovered_count / d_total) if d_total > 0 else 0.0

        # 2. Episode-level: fraction of intervention trajectories reaching task success
        d_episodes = len(self.trajectories_with_interventions)
        episode_success_count = len(self.successful_intervention_trajectories)
        task_recovery_rate_episode = (episode_success_count / d_episodes) if d_episodes > 0 else 0.0

        # Latency & resource totals
        total_post_tokens = sum(r.post_intervention_tokens.get("total", 0) for r in self.records)
        total_post_tool_calls = sum(r.post_intervention_tool_calls for r in self.records)
        total_post_latency_ms = sum(r.post_intervention_latency_ms for r in self.records)

        # Steps to recovery statistics (for records with observed recovery)
        steps_to_recovery_list = [
            r.steps_to_first_recovery_signal for r in self.records
            if r.steps_to_first_recovery_signal is not None
        ]
        mean_steps_to_recovery = (
            sum(steps_to_recovery_list) / len(steps_to_recovery_list)
            if len(steps_to_recovery_list) > 0 else None
        )

        return {
            "denominators": {
                "D_total_interventions": d_total,
                "D_eligible_resumption": d_eligible_resume,
                "D_error_interventions": d_error,
                "D_repetition_interventions": d_repetition,
                "D_deliverable_interventions": d_deliv,
                "D_trajectories_with_interventions": d_episodes
            },
            "action_type_distribution": action_counts,
            "classification_counts": class_counts,
            "rates": {
                "resumed_execution_rate": round(resumed_rate, 4),
                "error_resolution_rate": round(error_resolution_rate, 4),
                "repetition_broken_rate": round(repetition_broken_rate, 4),
                "deliverable_resolution_rate": round(deliv_resolution_rate, 4),
                "task_recovery_rate_intervention": round(task_recovery_rate_intervention, 4),
                "task_recovery_rate_episode": round(task_recovery_rate_episode, 4)
            },
            "counts": {
                "resumed_execution_count": resumed_count,
                "error_resolved_count": error_resolved_count,
                "repetition_broken_count": repetition_broken_count,
                "deliverable_created_count": deliv_created_count,
                "task_recovered_count": task_recovered_count,
                "episode_success_count": episode_success_count
            },
            "resource_telemetry": {
                "total_post_intervention_tool_calls": total_post_tool_calls,
                "total_post_intervention_tokens": total_post_tokens,
                "total_post_intervention_latency_ms": round(total_post_latency_ms, 2),
                "mean_steps_to_first_recovery_signal": round(mean_steps_to_recovery, 2) if mean_steps_to_recovery is not None else None
            }
        }
