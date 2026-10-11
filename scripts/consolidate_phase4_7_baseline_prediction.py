#!/usr/bin/env python3
"""
Phase 4.7: Consolidate Baseline Online Failure Prediction Benchmark
Synthesizes completed Phase 4 results to establish the definitive, audited baseline
for online failure prediction prior to intervention (Phase 4.8).

Enforces:
1. Distinction between continuous ranking (AUROC, PR-AUC) and thresholded classification.
2. Transparent prevalence baseline documentation (prior=0.4600, test=0.5387, theoretical PR-AUC=0.5387).
3. Objective model comparison confirming Cumulative Errors as the leading baseline.
"""

import json
import os

def main():
    # Load Phase 4.4 benchmark evaluation
    in_path = "results/phase4/phase4_4_online_failure_evaluation.json"
    with open(in_path, "r") as f:
        p4_4_data = json.load(f)
        
    bench = p4_4_data["eval_benchmark"]
    calib = p4_4_data["calibration"]
    slices = p4_4_data["step_slices"]
    diff_strata = p4_4_data["difficulty_stratification"]
    
    # Model specifications and audited values
    consolidated_models = {
        "cumulative_error_baseline": {
            "name": "Cumulative-Error-Only Baseline",
            "type": "Single-Feature Observable Heuristic",
            "operational_rule": "Alarm if cumulative tool execution errors >= 3 (calibrated on pilot set)",
            "ranking_metrics": {
                "auroc": bench["error_only"]["auroc"],
                "auroc_se": bench["error_only"]["auroc_se"],
                "auroc_95ci": bench["error_only"]["auroc_95ci"],
                "pr_auc": bench["error_only"]["pr_auc"]
            },
            "classification_metrics": {
                "decision_threshold": "f_err >= 3",
                "tp": bench["error_only"]["confusion_matrix"]["tp"],
                "fp": bench["error_only"]["confusion_matrix"]["fp"],
                "tn": bench["error_only"]["confusion_matrix"]["tn"],
                "fn": bench["error_only"]["confusion_matrix"]["fn"],
                "precision": bench["error_only"]["confusion_matrix"]["precision"],
                "precision_95ci": bench["error_only"]["precision_95ci"],
                "recall": bench["error_only"]["confusion_matrix"]["recall"],
                "recall_95ci": bench["error_only"]["recall_95ci"],
                "f1_score": bench["error_only"]["confusion_matrix"]["f1"],
                "accuracy": bench["error_only"]["confusion_matrix"]["accuracy"],
                "accuracy_95ci": bench["error_only"]["accuracy_95ci"],
                "false_positive_rate": bench["error_only"]["confusion_matrix"]["fpr"],
                "fpr_95ci": bench["error_only"]["fpr_95ci"],
                "specificity": bench["error_only"]["confusion_matrix"]["specificity"],
                "balanced_accuracy": (bench["error_only"]["confusion_matrix"]["recall"] + bench["error_only"]["confusion_matrix"]["specificity"]) / 2.0
            },
            "lead_time_metrics": {
                "avg_lead_time_steps_tp": bench["error_only"]["avg_lead_time_tp"],
                "early_alarm_rate_tp": bench["error_only"]["early_alarm_rate_tp"],
                "lead_time_interpretation": "Observational early detection of eventual failure; not demonstrated prevention."
            },
            "relative_rank_auroc": 1,
            "relative_rank_pr_auc": 1,
            "relative_rank_f1": 3
        },
        "action_repetition_baseline": {
            "name": "Action-Repetition-Only Baseline",
            "type": "Single-Feature Observable Heuristic",
            "operational_rule": "Alarm if cumulative identical action repeats >= 1 (calibrated on pilot set)",
            "ranking_metrics": {
                "auroc": bench["repeat_only"]["auroc"],
                "auroc_se": bench["repeat_only"]["auroc_se"],
                "auroc_95ci": bench["repeat_only"]["auroc_95ci"],
                "pr_auc": bench["repeat_only"]["pr_auc"]
            },
            "classification_metrics": {
                "decision_threshold": "f_rep >= 1",
                "tp": bench["repeat_only"]["confusion_matrix"]["tp"],
                "fp": bench["repeat_only"]["confusion_matrix"]["fp"],
                "tn": bench["repeat_only"]["confusion_matrix"]["tn"],
                "fn": bench["repeat_only"]["confusion_matrix"]["fn"],
                "precision": bench["repeat_only"]["confusion_matrix"]["precision"],
                "precision_95ci": bench["repeat_only"]["precision_95ci"],
                "recall": bench["repeat_only"]["confusion_matrix"]["recall"],
                "recall_95ci": bench["repeat_only"]["recall_95ci"],
                "f1_score": bench["repeat_only"]["confusion_matrix"]["f1"],
                "accuracy": bench["repeat_only"]["confusion_matrix"]["accuracy"],
                "accuracy_95ci": bench["repeat_only"]["accuracy_95ci"],
                "false_positive_rate": bench["repeat_only"]["confusion_matrix"]["fpr"],
                "fpr_95ci": bench["repeat_only"]["fpr_95ci"],
                "specificity": bench["repeat_only"]["confusion_matrix"]["specificity"],
                "balanced_accuracy": (bench["repeat_only"]["confusion_matrix"]["recall"] + bench["repeat_only"]["confusion_matrix"]["specificity"]) / 2.0
            },
            "lead_time_metrics": {
                "avg_lead_time_steps_tp": bench["repeat_only"]["avg_lead_time_tp"],
                "early_alarm_rate_tp": bench["repeat_only"]["early_alarm_rate_tp"],
                "lead_time_interpretation": "Observational early detection of eventual failure; not demonstrated prevention."
            },
            "relative_rank_auroc": 2,
            "relative_rank_pr_auc": 3,
            "relative_rank_f1": 1
        },
        "step_budget_baseline": {
            "name": "Step-Budget-Only Baseline (t/15)",
            "type": "Horizon Consumption Heuristic",
            "operational_rule": "Alarm if elapsed step t >= 5 (calibrated on pilot set)",
            "ranking_metrics": {
                "auroc": bench["budget_only"]["auroc"],
                "auroc_se": bench["budget_only"]["auroc_se"],
                "auroc_95ci": bench["budget_only"]["auroc_95ci"],
                "pr_auc": bench["budget_only"]["pr_auc"]
            },
            "classification_metrics": {
                "decision_threshold": "t >= 5 (t/15 >= 0.3333)",
                "tp": bench["budget_only"]["confusion_matrix"]["tp"],
                "fp": bench["budget_only"]["confusion_matrix"]["fp"],
                "tn": bench["budget_only"]["confusion_matrix"]["tn"],
                "fn": bench["budget_only"]["confusion_matrix"]["fn"],
                "precision": bench["budget_only"]["confusion_matrix"]["precision"],
                "precision_95ci": bench["budget_only"]["precision_95ci"],
                "recall": bench["budget_only"]["confusion_matrix"]["recall"],
                "recall_95ci": bench["budget_only"]["recall_95ci"],
                "f1_score": bench["budget_only"]["confusion_matrix"]["f1"],
                "accuracy": bench["budget_only"]["confusion_matrix"]["accuracy"],
                "accuracy_95ci": bench["budget_only"]["accuracy_95ci"],
                "false_positive_rate": bench["budget_only"]["confusion_matrix"]["fpr"],
                "fpr_95ci": bench["budget_only"]["fpr_95ci"],
                "specificity": bench["budget_only"]["confusion_matrix"]["specificity"],
                "balanced_accuracy": (bench["budget_only"]["confusion_matrix"]["recall"] + bench["budget_only"]["confusion_matrix"]["specificity"]) / 2.0
            },
            "lead_time_metrics": {
                "avg_lead_time_steps_tp": bench["budget_only"]["avg_lead_time_tp"],
                "early_alarm_rate_tp": bench["budget_only"]["early_alarm_rate_tp"],
                "lead_time_interpretation": "Observational early detection of eventual failure; not demonstrated prevention."
            },
            "relative_rank_auroc": 3,
            "relative_rank_pr_auc": 2,
            "relative_rank_f1": 2
        },
        "composite_observable_monitor": {
            "name": "Composite Observable Monitor",
            "type": "Calibrated Logistic Hazard Model (Adapted AgentForesight/PrefixGuard Protocol)",
            "operational_rule": "Alarm if p_hat(t) >= 0.56 (calibrated on pilot set)",
            "weights": calib["weights"],
            "ranking_metrics": {
                "auroc": bench["composite"]["auroc"],
                "auroc_se": bench["composite"]["auroc_se"],
                "auroc_95ci": bench["composite"]["auroc_95ci"],
                "pr_auc": bench["composite"]["pr_auc"]
            },
            "classification_metrics": {
                "decision_threshold": "p_hat >= 0.56",
                "tp": bench["composite"]["confusion_matrix"]["tp"],
                "fp": bench["composite"]["confusion_matrix"]["fp"],
                "tn": bench["composite"]["confusion_matrix"]["tn"],
                "fn": bench["composite"]["confusion_matrix"]["fn"],
                "precision": bench["composite"]["confusion_matrix"]["precision"],
                "precision_95ci": bench["composite"]["precision_95ci"],
                "recall": bench["composite"]["confusion_matrix"]["recall"],
                "recall_95ci": bench["composite"]["recall_95ci"],
                "f1_score": bench["composite"]["confusion_matrix"]["f1"],
                "accuracy": bench["composite"]["confusion_matrix"]["accuracy"],
                "accuracy_95ci": bench["composite"]["accuracy_95ci"],
                "false_positive_rate": bench["composite"]["confusion_matrix"]["fpr"],
                "fpr_95ci": bench["composite"]["fpr_95ci"],
                "specificity": bench["composite"]["confusion_matrix"]["specificity"],
                "balanced_accuracy": (bench["composite"]["confusion_matrix"]["recall"] + bench["composite"]["confusion_matrix"]["specificity"]) / 2.0
            },
            "lead_time_metrics": {
                "avg_lead_time_steps_tp": bench["composite"]["avg_lead_time_tp"],
                "early_alarm_rate_tp": bench["composite"]["early_alarm_rate_tp"],
                "lead_time_interpretation": "Observational early detection of eventual failure; not demonstrated prevention."
            },
            "relative_rank_auroc": 4,
            "relative_rank_pr_auc": 4,
            "relative_rank_f1": 5
        },
        "prevalence_baseline": {
            "name": "Prevalence Constant Baseline",
            "type": "Prior Base-Rate Benchmark",
            "operational_rule": "Predict constant calibration split base rate (p_hat = 0.4600); threshold at >= 0.50 yields all negative",
            "ranking_metrics": {
                "auroc": 0.5000,
                "auroc_se": bench["prevalence_baseline"]["auroc_se"],
                "auroc_95ci": bench["prevalence_baseline"]["auroc_95ci"],
                "pr_auc_theoretical_null": 0.5387096774193548,
                "pr_auc_empirical_tie_artifact": bench["prevalence_baseline"]["pr_auc"],
                "audit_note": "The theoretical PR-AUC for an uninformative predictor is exactly the positive class test prevalence (167/310 = 0.5387). The empirical 0.5604 was an artifact of tie-order traversal in sorting."
            },
            "classification_metrics": {
                "decision_threshold": "p_hat >= 0.50 (constant 0.4600 < 0.50 yields 0 alarms)",
                "tp": 0,
                "fp": 0,
                "tn": 143,
                "fn": 167,
                "precision": None,
                "precision_label": "undefined (0 positive alarms)",
                "recall": 0.0,
                "recall_95ci": bench["prevalence_baseline"]["recall_95ci"],
                "f1_score": None,
                "f1_label": "undefined (0 positive alarms)",
                "accuracy": 143.0 / 310.0,
                "accuracy_95ci": bench["prevalence_baseline"]["accuracy_95ci"],
                "false_positive_rate": 0.0,
                "fpr_95ci": bench["prevalence_baseline"]["fpr_95ci"],
                "specificity": 1.0,
                "balanced_accuracy": 0.5000
            },
            "lead_time_metrics": {
                "avg_lead_time_steps_tp": None,
                "early_alarm_rate_tp": None,
                "lead_time_interpretation": "N/A (no alarms triggered)"
            },
            "relative_rank_auroc": 5,
            "relative_rank_pr_auc": 5,
            "relative_rank_f1": "undefined"
        },
        "khanal26_mop_detector": {
            "name": "Khanal26 MOP Detector Baseline",
            "type": "Literature Failure Precursor Indicator (Khanal et al., 2026)",
            "operational_rule": "Alarm if H_w(t) > 0.5 nats and Delta H_w(t) > 0.2 nats (w=5)",
            "ranking_metrics": {
                "auroc": bench["mop_precursor"]["auroc"],
                "auroc_se": bench["mop_precursor"]["auroc_se"],
                "auroc_95ci": bench["mop_precursor"]["auroc_95ci"],
                "pr_auc": bench["mop_precursor"]["pr_auc"]
            },
            "classification_metrics": {
                "decision_threshold": "H_w > 0.5 and Delta H_w > 0.2",
                "tp": bench["mop_precursor"]["confusion_matrix"]["tp"],
                "fp": bench["mop_precursor"]["confusion_matrix"]["fp"],
                "tn": bench["mop_precursor"]["confusion_matrix"]["tn"],
                "fn": bench["mop_precursor"]["confusion_matrix"]["fn"],
                "precision": bench["mop_precursor"]["confusion_matrix"]["precision"],
                "precision_95ci": bench["mop_precursor"]["precision_95ci"],
                "recall": bench["mop_precursor"]["confusion_matrix"]["recall"],
                "recall_95ci": bench["mop_precursor"]["recall_95ci"],
                "f1_score": bench["mop_precursor"]["confusion_matrix"]["f1"],
                "accuracy": bench["mop_precursor"]["confusion_matrix"]["accuracy"],
                "accuracy_95ci": bench["mop_precursor"]["accuracy_95ci"],
                "false_positive_rate": bench["mop_precursor"]["confusion_matrix"]["fpr"],
                "fpr_95ci": bench["mop_precursor"]["fpr_95ci"],
                "specificity": bench["mop_precursor"]["confusion_matrix"]["specificity"],
                "balanced_accuracy": (bench["mop_precursor"]["confusion_matrix"]["recall"] + bench["mop_precursor"]["confusion_matrix"]["specificity"]) / 2.0
            },
            "lead_time_metrics": {
                "avg_lead_time_steps_tp": bench["mop_precursor"]["avg_lead_time_tp"],
                "early_alarm_rate_tp": bench["mop_precursor"]["early_alarm_rate_tp"],
                "lead_time_interpretation": "Severe false alarms (FPR=100%); tool entropy measures exploration diversity in bash."
            },
            "relative_rank_auroc": 6,
            "relative_rank_pr_auc": 6,
            "relative_rank_f1": 4
        }
    }
    
    output_package = {
        "metadata": {
            "protocol": "Phase 4.7 Consolidated Baseline Online Failure Prediction Benchmark",
            "evaluation_dataset": "310 Unseen Phase 4 Trajectories (120 tasks x 3 repetitions minus 50 seed-4242 pilot trajectories)",
            "sample_size": 310,
            "terminal_failures": 167,
            "terminal_successes": 143,
            "test_failure_prevalence": 167.0 / 310.0,
            "calibration_prior_base_rate": 23.0 / 50.0,
            "critical_distinction_1": "Continuous ranking metrics (AUROC, PR-AUC) evaluate score discrimination across all thresholds; thresholded metrics evaluate performance at fixed operational decision points.",
            "critical_distinction_2": "Terminal-outcome prediction from prefix tau_{1:t} is observational early detection, not earliest-error root-cause localization (undetermined per Phase 3.7) and not demonstrated intervention efficacy.",
            "superiority_verdict": "Cumulative-Error-Only Baseline (AUROC=0.7467, PR-AUC=0.8102) is superior to Composite Monitor (AUROC=0.7157, PR-AUC=0.7566). Composite monitor only improves FPR (39.86% vs 47.55%)."
        },
        "consolidated_benchmark_models": consolidated_models,
        "step_stratified_progression": slices,
        "difficulty_stratification": diff_strata
    }
    
    out_path = "results/phase4/phase4_7_baseline_prediction_consolidation.json"
    with open(out_path, "w") as f:
        json.dump(output_package, f, indent=2)
    print(f"Saved consolidated baseline prediction JSON to {out_path}")

if __name__ == "__main__":
    main()
