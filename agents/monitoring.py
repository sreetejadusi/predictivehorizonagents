"""Continuous Risk Monitoring Module (Phase 7.7).

Provides structured telemetry, event classification, and prefix-causal monitoring records
tracking M2 imminent-risk and B8 terminal-risk across the execution lifecycle.

Core Principles:
1. Strict Prefix-Causality: Evaluates only information available at current decision point t.
2. Frozen Model Preservation: Consumes existing M2 and B8 predictors without retraining or alteration.
3. Decoupled Monitoring & Control: Continuously records risk trajectories without independently
   triggering or modifying supervisory interventions.
4. Duplicate Suppression: Detects unchanged prefixes and suppresses redundant evaluations or duplicate interventions.
5. Integration with Reassessment: Explicitly flags whether an evaluation is routine monitoring or
   post-intervention reassessment.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import time


class EvaluationEventType:
    """Formal identifiers for risk evaluation events in execution lifecycle."""
    ROUTINE_PRE_ACTION = "ROUTINE_PRE_ACTION"
    ROUTINE_POST_EXECUTION = "ROUTINE_POST_EXECUTION"
    POST_INTERVENTION_REASSESSMENT = "POST_INTERVENTION_REASSESSMENT"


def are_features_identical(
    f1: Optional[Dict[str, float]],
    f2: Optional[Dict[str, float]],
    tol: float = 1e-6
) -> bool:
    """Determines whether two feature dictionaries represent identical decision state."""
    if f1 is None or f2 is None:
        return False
    if f1.keys() != f2.keys():
        return False
    for k in f1:
        v1 = f1[k]
        v2 = f2[k]
        if v1 is None or v2 is None:
            if v1 != v2:
                return False
        elif abs(float(v1) - float(v2)) > tol:
            return False
    return True


@dataclass
class RiskEvaluationRecord:
    """Structured telemetry record for a single prefix-causal risk evaluation event."""
    evaluation_id: str
    event_type: str  # ROUTINE_PRE_ACTION, ROUTINE_POST_EXECUTION, POST_INTERVENTION_REASSESSMENT
    step: int
    prefix_id: str   # e.g., "prefix_step_1_pre", "prefix_step_1_post"
    p_imminent: Optional[float]
    p_terminal: Optional[float]
    status: str      # "ok", "unavailable", "fallback_imputed", "error"
    is_valid: bool
    features_changed: bool
    intervention_followed: bool
    intervention_id: Optional[str] = None
    target_action_id: Optional[str] = None
    features_used: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    latency_ms: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes risk evaluation record to standard JSON-compatible dictionary."""
        return {
            "evaluation_id": self.evaluation_id,
            "event_type": self.event_type,
            "step": self.step,
            "prefix_id": self.prefix_id,
            "p_imminent": self.p_imminent,
            "p_terminal": self.p_terminal,
            "status": self.status,
            "is_valid": self.is_valid,
            "features_changed": self.features_changed,
            "intervention_followed": self.intervention_followed,
            "intervention_id": self.intervention_id,
            "target_action_id": self.target_action_id,
            "features_used": self.features_used,
            "warnings": self.warnings,
            "latency_ms": self.latency_ms,
            "metadata": self.metadata
        }
