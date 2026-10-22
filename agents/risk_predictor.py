"""Frozen Risk Predictor Module for Supervisory Control (Phase 7.3).

Implements strictly causal, prefix-only inference for:
1. M2_Risk_Logistic_Interactions: Imminent 1-step failure probability (Y_{Delta h=1}).
2. B8_context_plus_errors: Distant terminal task failure probability (Y_terminal).

Uses exact frozen parameters calibrated on the Phase 4 Pilot partition (Phase 5.6 & 5.7).
Zero retraining, zero recalibration, zero parameter modification.
"""

import math
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Frozen Model Parameters & Artifact Sources
# ---------------------------------------------------------------------------

# 1. B8_context_plus_errors (Terminal Failure Risk, Y_term)
# Source: results/phase5/phase5_6_baseline_results.json
B8_MODEL_NAME = "B8_context_plus_errors"
B8_FEATURE_NAMES = ["task_difficulty", "budget_fraction", "cum_errors"]
B8_MEANS = [2.2921, 0.4492, 3.6835]
B8_STDS = [1.0806, 0.2772, 3.6233]
B8_WEIGHTS = [0.0442, 0.7121, -0.9705, 1.4451]  # [intercept, w_diff, w_budget, w_err]

# 2. M2_Risk_Logistic_Interactions (Imminent 1-Step Failure Risk, Y_{Delta h=1})
# Source: results/phase5/phase5_7_risk_models_results.json & results/phase6/phase6_9_predicted_risk_integration.md
M2_MODEL_NAME = "M2_Risk_Logistic_Interactions"
M2_CORE_FEATURE_NAMES = [
    "task_difficulty",
    "budget_fraction",
    "cum_errors",
    "consec_errors",
    "rep_streak",
    "tool_entropy_nats",
    "unique_tools_count",
    "input_tokens"
]
M2_INTERACTION_FEATURE_NAMES = [
    "err_x_diff",
    "err_x_budget",
    "streak_x_rep"
]
M2_ALL_FEATURE_NAMES = M2_CORE_FEATURE_NAMES + M2_INTERACTION_FEATURE_NAMES

M2_MEANS = [
    2.2921, 0.4492, 3.6835, 2.4719, 1.1966, 0.4844, 2.7172, 1129.65,
    9.1423, 2.3737, 6.6348
]
M2_STDS = [
    1.0806, 0.2772, 3.6233, 3.5998, 2.1986, 0.4566, 1.1528, 642.11,
    11.4171, 3.2076, 18.4698
]
M2_WEIGHTS = [
    -2.7911,   # intercept (reflects base prevalence pi = 3.10%)
    -0.3091,   # task_difficulty
    0.1403,    # budget_fraction
    0.1672,    # cum_errors
    -0.2120,   # consec_errors
    0.0334,    # rep_streak
    0.3513,    # tool_entropy_nats
    0.3262,    # unique_tools_count
    0.2804,    # input_tokens
    0.3224,    # err_x_diff
    0.5783,    # err_x_budget
    0.0175     # streak_x_rep
]


def sigmoid(z: float) -> float:
    """Computes numerically stable sigmoid with logit clipping in [-30, +30]."""
    if math.isnan(z):
        return 0.5
    clipped_z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-clipped_z))


def compute_tool_entropy_nats(tools_window: List[str]) -> float:
    """Calculates Shannon entropy in nats over sliding tool window (w=5)."""
    if not tools_window:
        return 0.0
    n = len(tools_window)
    counts = Counter(tools_window)
    ent = 0.0
    for cnt in counts.values():
        p = cnt / n
        if p > 0:
            ent -= p * math.log(p)
    return ent


@dataclass
class RiskPredictionResult:
    """Structured container for risk predictor inference outputs."""
    p_imminent: Optional[float] = None
    p_terminal: Optional[float] = None
    is_valid: bool = False
    status: str = "uninitialized"  # "ok", "unavailable", "fallback_imputed", "non_finite_input", "error"
    model_identities: Dict[str, str] = field(default_factory=lambda: {
        "imminent": M2_MODEL_NAME,
        "terminal": B8_MODEL_NAME
    })
    features_used: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


class FrozenRiskPredictor:
    """Evaluates frozen M2 (imminent failure) and B8 (terminal failure) logistic models.

    Strictly causal: uses only prefix information available at decision point t.
    Zero access to future steps, evaluator assertions, or terminal outcomes.
    """

    def __init__(
        self,
        b8_artifact_path: Optional[str] = None,
        m2_artifact_path: Optional[str] = None,
        enforce_artifact_loading: bool = False
    ):
        self.b8_weights = list(B8_WEIGHTS)
        self.b8_means = list(B8_MEANS)
        self.b8_stds = list(B8_STDS)

        self.m2_weights = list(M2_WEIGHTS)
        self.m2_means = list(M2_MEANS)
        self.m2_stds = list(M2_STDS)

        self.artifact_status = "frozen_hardcoded"

        # Optionally load from disk to verify external artifact synchronization
        if b8_artifact_path and os.path.exists(b8_artifact_path):
            try:
                with open(b8_artifact_path, "r") as f:
                    data = json.load(f)
                b8_dict = data.get("calibrated_model_parameters", {}).get("y_terminal", {}).get(B8_MODEL_NAME, {})
                if b8_dict:
                    self.b8_weights = b8_dict.get("weights", self.b8_weights)
                    self.b8_means = b8_dict.get("means", self.b8_means)
                    self.b8_stds = b8_dict.get("stds", self.b8_stds)
                    self.artifact_status = "loaded_from_artifact"
            except Exception as e:
                if enforce_artifact_loading:
                    raise RuntimeError(f"Failed to load B8 artifact from {b8_artifact_path}: {e}")

        if m2_artifact_path and os.path.exists(m2_artifact_path):
            try:
                with open(m2_artifact_path, "r") as f:
                    data = json.load(f)
                # Check for fitted parameters
                m2_dict = data.get("fitted_model_parameters", {}).get(M2_MODEL_NAME, {})
                if m2_dict and "means" in m2_dict:
                    self.m2_means = m2_dict.get("means", self.m2_means)
                    self.m2_stds = m2_dict.get("stds", self.m2_stds)
            except Exception as e:
                if enforce_artifact_loading:
                    raise RuntimeError(f"Failed to load M2 artifact from {m2_artifact_path}: {e}")

    def extract_difficulty_from_task(self, task: Dict[str, Any]) -> float:
        """Extracts task difficulty level in [1.0, 4.0] using strict prefix metadata."""
        if not task or not isinstance(task, dict):
            return 2.2921  # Pilot mean default

        # 1. Direct explicit difficulty
        diff = task.get("difficulty") or task.get("difficulty_level")
        if diff is not None:
            try:
                diff_val = float(diff)
                if 1.0 <= diff_val <= 4.0:
                    return diff_val
            except (ValueError, TypeError):
                pass

        # 2. Parse from task ID string (e.g. "data_processing_lvl3_02")
        task_id = str(task.get("task_id") or task.get("id") or "")
        match = re.search(r"lvl([1-4])", task_id)
        if match:
            return float(match.group(1))

        # Default fallback to pilot population mean
        return 2.2921

    def extract_prefix_features(
        self,
        step: int,
        task: Dict[str, Any],
        history: List[Dict[str, Any]],
        current_action: Optional[Dict[str, Any]] = None,
        current_tokens: Optional[Dict[str, Any]] = None,
        last_tool_result: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, float], List[str]]:
        """Extracts all required prefix features strictly from observed causal state.

        Guarantees:
        - No future steps are read.
        - No evaluator assertions or terminal labels are accessed.
        - Returns (features_dict, warnings).
        """
        warnings = []

        # 1. Task difficulty
        task_diff = self.extract_difficulty_from_task(task)

        # 2. Budget fraction (t / 15.0)
        clamped_step = max(1, min(15, step))
        if step > 15:
            warnings.append(f"Step index {step} exceeds administrative cap 15; clamped to 15.")
        budget_frac = clamped_step / 15.0

        # 3. Cumulative and consecutive errors from history
        cum_errors = 0
        consec_errors = 0
        tool_names = []
        action_strings = []

        for h in history:
            # Error tracking
            tool_res = h.get("tool_result")
            err = h.get("error") or (tool_res.get("error") if isinstance(tool_res, dict) else None)
            if err is not None:
                cum_errors += 1
                consec_errors += 1
            else:
                consec_errors = 0

            # Tool tracking
            tname = h.get("tool_name")
            if not tname and isinstance(h.get("agent_action"), dict):
                tname = h["agent_action"].get("name")
            if tname:
                tool_names.append(str(tname))

            # Action representation for repetition tracking
            act = h.get("agent_action") or h.get("action")
            if act and isinstance(act, dict):
                try:
                    act_str = json.dumps(act, sort_keys=True)
                except Exception:
                    act_str = str(act)
                action_strings.append(act_str)

        # If last_tool_result provided from current step execution, integrate it (if not already in history)
        if last_tool_result and isinstance(last_tool_result, dict):
            already_in_history = bool(
                history and (
                    history[-1].get("tool_result") is last_tool_result or
                    (history[-1].get("step") == step and history[-1].get("error") == last_tool_result.get("error"))
                )
            )
            if not already_in_history:
                if last_tool_result.get("error") is not None:
                    cum_errors += 1
                    consec_errors += 1
                else:
                    consec_errors = 0

        # 4. Repetition streak (streak of identical proposed action)
        rep_streak = 0
        if current_action and isinstance(current_action, dict):
            try:
                curr_act_str = json.dumps(current_action, sort_keys=True)
            except Exception:
                curr_act_str = str(current_action)

            # Count consecutive trailing matches in history
            for past_str in reversed(action_strings):
                if past_str == curr_act_str:
                    rep_streak += 1
                else:
                    break

        # 5. Sliding tool entropy (window w=5)
        window = tool_names[-5:] if tool_names else []
        tool_entropy = compute_tool_entropy_nats(window)

        # 6. Unique tools executed to date
        unique_tools = float(len(set(tool_names))) if tool_names else 1.0

        # 7. Input tokens
        in_tokens = 1129.65  # Pilot mean default
        if current_tokens and isinstance(current_tokens, dict):
            tok_val = current_tokens.get("input")
            if tok_val is not None:
                try:
                    in_tokens = float(tok_val)
                except (ValueError, TypeError):
                    pass
        elif history:
            # Fallback to most recent step tokens
            last_tokens = history[-1].get("tokens", {})
            if isinstance(last_tokens, dict) and "input" in last_tokens:
                try:
                    in_tokens = float(last_tokens["input"])
                except (ValueError, TypeError):
                    pass

        # 8. Domain interaction terms
        err_x_diff = float(cum_errors * task_diff)
        err_x_budget = float(cum_errors * budget_frac)
        streak_x_rep = float(consec_errors * rep_streak)

        features = {
            "task_difficulty": float(task_diff),
            "budget_fraction": float(budget_frac),
            "cum_errors": float(cum_errors),
            "consec_errors": float(consec_errors),
            "rep_streak": float(rep_streak),
            "tool_entropy_nats": float(tool_entropy),
            "unique_tools_count": float(unique_tools),
            "input_tokens": float(in_tokens),
            "err_x_diff": err_x_diff,
            "err_x_budget": err_x_budget,
            "streak_x_rep": streak_x_rep
        }

        return features, warnings

    def validate_features(self, features: Dict[str, Any], required_keys: List[str]) -> Tuple[bool, List[str]]:
        """Checks for missing, non-numeric, or non-finite feature values."""
        issues = []
        for k in required_keys:
            if k not in features:
                issues.append(f"Missing feature: {k}")
                continue
            val = features[k]
            if val is None or not isinstance(val, (int, float)):
                issues.append(f"Non-numeric feature {k}: {val}")
                continue
            if math.isnan(val) or math.isinf(val):
                issues.append(f"Non-finite feature {k}: {val}")
        return len(issues) == 0, issues

    def score_b8_terminal(self, features: Dict[str, float]) -> Tuple[Optional[float], Optional[str]]:
        """Computes terminal failure risk probability P_term via model B8."""
        is_valid, issues = self.validate_features(features, B8_FEATURE_NAMES)
        if not is_valid:
            return None, "; ".join(issues)

        try:
            # Extract raw values in exact ordering: task_difficulty, budget_fraction, cum_errors
            x = [features[k] for k in B8_FEATURE_NAMES]

            # Standardize with outlier clipping [-4.0, +4.0] (Phase 6.9 exception matrix)
            z = []
            for j in range(3):
                zj = (x[j] - self.b8_means[j]) / self.b8_stds[j]
                zj = max(-4.0, min(4.0, zj))
                z.append(zj)

            # Compute linear logit: w0 + w1*z1 + w2*z2 + w3*z3
            logit = self.b8_weights[0] + sum(w * zj for w, zj in zip(self.b8_weights[1:], z))
            p_term = sigmoid(logit)
            return p_term, None
        except Exception as e:
            return None, f"B8 computation exception: {e}"

    def score_m2_imminent(self, features: Dict[str, float]) -> Tuple[Optional[float], Optional[str]]:
        """Computes imminent 1-step failure probability P_immin (h=1) via model M2."""
        is_valid, issues = self.validate_features(features, M2_ALL_FEATURE_NAMES)
        if not is_valid:
            return None, "; ".join(issues)

        try:
            # Extract raw values in exact ordering: 8 core + 3 interactions
            x = [features[k] for k in M2_ALL_FEATURE_NAMES]

            # Standardize with outlier clipping [-4.0, +4.0]
            z = []
            for j in range(11):
                zj = (x[j] - self.m2_means[j]) / self.m2_stds[j]
                zj = max(-4.0, min(4.0, zj))
                z.append(zj)

            # Compute linear logit: w0 + sum(wj * zj)
            logit = self.m2_weights[0] + sum(w * zj for w, zj in zip(self.m2_weights[1:], z))
            p_immin = sigmoid(logit)
            return p_immin, None
        except Exception as e:
            return None, f"M2 computation exception: {e}"

    def predict_risks(self, features: Dict[str, float]) -> RiskPredictionResult:
        """Evaluates both M2 imminent failure and B8 terminal failure models.

        Returns structured RiskPredictionResult with explicit validity status.
        Safe failure guarantee: if a predictor encounters an error, returns is_valid=False
        and preserves safe fallback semantics without raising unhandled exceptions.
        """
        warnings = []

        p_term, err_b8 = self.score_b8_terminal(features)
        if err_b8:
            warnings.append(f"B8 error: {err_b8}")

        p_immin, err_m2 = self.score_m2_imminent(features)
        if err_m2:
            warnings.append(f"M2 error: {err_m2}")

        if p_term is None or p_immin is None:
            return RiskPredictionResult(
                p_imminent=p_immin,
                p_terminal=p_term,
                is_valid=False,
                status="unavailable",
                features_used=features,
                warnings=warnings
            )

        return RiskPredictionResult(
            p_imminent=p_immin,
            p_terminal=p_term,
            is_valid=True,
            status="ok",
            features_used=features,
            warnings=warnings
        )
