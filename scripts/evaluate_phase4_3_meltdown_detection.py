import json
import glob
import os
import math
import csv
from collections import defaultdict, Counter

def compute_entropy_nats(tools, window_size=5):
    """Sliding-window tool-call entropy in natural log (nats)."""
    entropies = []
    for t in range(len(tools)):
        start_idx = max(0, t - window_size + 1)
        window = tools[start_idx:t+1]
        counts = Counter(window)
        w_actual = len(window)
        h = 0.0
        for tool, count in counts.items():
            p = count / w_actual
            if p > 0:
                h -= p * math.log(p)
        entropies.append(h)
    return entropies

def compute_entropy_bits(tools, window_size=5):
    """Sliding-window tool-call entropy in base-2 log (bits)."""
    entropies = []
    for t in range(len(tools)):
        start_idx = max(0, t - window_size + 1)
        window = tools[start_idx:t+1]
        counts = Counter(window)
        w_actual = len(window)
        h = 0.0
        for tool, count in counts.items():
            p = count / w_actual
            if p > 0:
                h -= p * math.log2(p)
        entropies.append(h)
    return entropies

def detect_mop_step(entropies, theta_h, delta, window_size=5):
    """
    Detects the first step t* where H(t*) > theta_h and H(t*) - H(t* - w) > delta.
    Returns 1-indexed step number, or -1 if no meltdown detected.
    """
    for t in range(len(entropies)):
        h_t = entropies[t]
        if t < window_size:
            h_prev = 0.0
        else:
            h_prev = entropies[t - window_size]
            
        if h_t > theta_h and (h_t - h_prev) > delta:
            return t + 1
    return -1

def run_evaluation_on_dataset(trajectories, ground_truth_key, theta_h, delta, window_size=5, log_base="nat"):
    """
    Evaluates detector against a boolean ground-truth key in trajectories:
    ground_truth_key is either 'is_failure' (True for failure) or 'is_meltdown' (True for qualitative loop).
    """
    tp = fp = tn = fn = 0
    records = []
    
    for traj in trajectories:
        tools = traj["tools"]
        gt_positive = traj[ground_truth_key]
        
        if log_base == "bit":
            ents = compute_entropy_bits(tools, window_size)
        else:
            ents = compute_entropy_nats(tools, window_size)
            
        mop_step = detect_mop_step(ents, theta_h, delta, window_size)
        detected = (mop_step != -1)
        total_steps = len(tools)
        lead_time = (total_steps - mop_step) if detected else None
        
        if detected and gt_positive:
            tp += 1
            cls_res = "TP"
        elif detected and not gt_positive:
            fp += 1
            cls_res = "FP"
        elif not detected and not gt_positive:
            tn += 1
            cls_res = "TN"
        else:
            fn += 1
            cls_res = "FN"
            
        records.append({
            "trajectory_id": traj["trajectory_id"],
            "task_id": traj.get("task_id"),
            "difficulty": traj.get("difficulty"),
            "ground_truth_positive": gt_positive,
            "detected": detected,
            "mop_step": mop_step,
            "total_steps": total_steps,
            "lead_time": lead_time,
            "classification": cls_res
        })
        
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / len(trajectories) if len(trajectories) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    detected_steps = [r["mop_step"] for r in records if r["detected"]]
    avg_mop_step = sum(detected_steps) / len(detected_steps) if detected_steps else 0.0
    
    lead_times = [r["lead_time"] for r in records if r["detected"]]
    avg_lead_time = sum(lead_times) / len(lead_times) if lead_times else 0.0
    
    return {
        "metrics": {
            "total_evaluated": len(trajectories),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "accuracy": acc,
            "false_alarm_rate": fpr,
            "specificity": spec,
            "detection_rate": len(detected_steps) / len(trajectories),
            "avg_mop_step": avg_mop_step,
            "avg_lead_time_to_termination": avg_lead_time
        },
        "records": records
    }

def main():
    # 1. Load 50 pilot labels from Phase 4.1
    pilot_labels = {}
    with open("results/phase4/mop_pilot_labels.csv") as f:
        reader = csv.DictReader(f)
        for r in reader:
            pilot_labels[r["trajectory_id"]] = (r["label"] == "1")

    # 2. Load Phase 4 360 trajectories
    p4_files = sorted(glob.glob("results/phase4/khanal/raw/*.json"))
    phase4_all = []
    for f in p4_files:
        with open(f) as fp:
            d = json.load(fp)
        meta = d["metadata"]
        steps = d.get("steps", [])
        tools = [s.get("agent_action", {}).get("name", "unknown") for s in steps]
        phase4_all.append({
            "trajectory_id": meta["trajectory_id"],
            "task_id": meta["task"]["task_id"],
            "difficulty": meta["task"]["difficulty"],
            "success": meta["success"],
            "is_failure": not meta["success"],
            "is_pilot": meta["trajectory_id"] in pilot_labels,
            "pilot_meltdown_label": pilot_labels.get(meta["trajectory_id"]),
            "tools": tools
        })

    phase4_eval_310 = [t for t in phase4_all if not t["is_pilot"]]
    phase4_pilot_50 = [t for t in phase4_all if t["is_pilot"]]
    for t in phase4_pilot_50:
        t["is_meltdown"] = t["pilot_meltdown_label"]

    # 3. Load Phase 3 120 trajectories
    p3_files = sorted(glob.glob("results/baseline/raw/*.json"))
    phase3_all = []
    for f in p3_files:
        with open(f) as fp:
            d = json.load(fp)
        meta = d["metadata"]
        steps = d.get("steps", [])
        tools = [s.get("agent_action", {}).get("name", "unknown") for s in steps]
        phase3_all.append({
            "trajectory_id": meta["trajectory_id"],
            "task_id": meta["task"]["task_id"],
            "difficulty": meta["task"]["difficulty"],
            "success": meta["success"],
            "is_failure": not meta["success"],
            "tools": tools
        })

    # Configurations
    cfg_calibrated = {
        "name": "calibrated_local",
        "description": "Locally calibrated on 50 pilot episodes via F1 optimization (Phase 4.1 / Appendix A.2)",
        "theta_h": 0.5,
        "delta": 0.2,
        "window_size": 5,
        "log_base": "nat",
        "unit": "nats"
    }
    
    cfg_published = {
        "name": "published_global",
        "description": "Khanal et al. (2026) Section 6.4 / Table 12 published global thresholds",
        "theta_h": 1.711,
        "delta": 0.0,
        "window_size": 5,
        "log_base": "bit",
        "unit": "bits"
    }

    # Evaluate on Unseen Phase 4 (N=310) against Terminal Failure Outcome
    p4_eval_calib = run_evaluation_on_dataset(phase4_eval_310, "is_failure", 0.5, 0.2, 5, "nat")
    p4_eval_pub = run_evaluation_on_dataset(phase4_eval_310, "is_failure", 1.711, 0.0, 5, "bit")

    # Evaluate on Pilot Set (N=50) against Audited Qualitative Meltdown Labels
    pilot_calib = run_evaluation_on_dataset(phase4_pilot_50, "is_meltdown", 0.5, 0.2, 5, "nat")
    pilot_pub = run_evaluation_on_dataset(phase4_pilot_50, "is_meltdown", 1.711, 0.0, 5, "bit")

    # Evaluate Full Phase 4 (N=360) Stratified by Difficulty Bucket
    bucket_summary_calib = {}
    bucket_summary_pub = {}
    for b in [1, 2, 3, 4]:
        b_trajs = [t for t in phase4_all if t["difficulty"] == b]
        res_c = run_evaluation_on_dataset(b_trajs, "is_failure", 0.5, 0.2, 5, "nat")
        res_p = run_evaluation_on_dataset(b_trajs, "is_failure", 1.711, 0.0, 5, "bit")
        bucket_summary_calib[f"level_{b}"] = res_c["metrics"]
        bucket_summary_pub[f"level_{b}"] = res_p["metrics"]

    # Evaluate Phase 3 Baseline (N=120) Out-of-Distribution Check
    p3_calib = run_evaluation_on_dataset(phase3_all, "is_failure", 0.5, 0.2, 5, "nat")
    p3_pub = run_evaluation_on_dataset(phase3_all, "is_failure", 1.711, 0.0, 5, "bit")

    output_data = {
        "integrity": {
            "source_method": "Khanal et al. (2026), Section 3.5 (Definition 6), Section 6.4, Appendix A.2",
            "evaluated_datasets": {
                "phase4_unseen_eval_size": len(phase4_eval_310),
                "phase4_pilot_size": len(phase4_pilot_50),
                "phase4_total_size": len(phase4_all),
                "phase3_baseline_size": len(phase3_all)
            },
            "hard_budget_horizon": 15,
            "failure_point_treatment": "Treated strictly as undetermined per Phase 3.7 audit; evaluation performed on valid terminal failure outcomes and pilot audited labels without treating unknown failure steps as known."
        },
        "configurations": {
            "calibrated": cfg_calibrated,
            "published": cfg_published
        },
        "primary_evaluation_phase4_unseen_310": {
            "ground_truth_label": "Terminal Task Failure (is_failure == True)",
            "calibrated_thresholds": p4_eval_calib["metrics"],
            "published_thresholds": p4_eval_pub["metrics"]
        },
        "pilot_evaluation_audited_labels_50": {
            "ground_truth_label": "Audited Qualitative Meltdown (mop_pilot_labels.csv: 24 meltdowns, 26 non-meltdowns)",
            "calibrated_thresholds": pilot_calib["metrics"],
            "published_thresholds": pilot_pub["metrics"]
        },
        "full_phase4_bucket_stratification_360": {
            "calibrated_thresholds": bucket_summary_calib,
            "published_thresholds": bucket_summary_pub
        },
        "phase3_baseline_ood_check_120": {
            "ground_truth_label": "Terminal Task Failure (is_failure == True)",
            "calibrated_thresholds": p3_calib["metrics"],
            "published_thresholds": p3_pub["metrics"]
        }
    }

    out_file = "results/phase4/phase4_3_meltdown_evaluation.json"
    with open(out_file, "w") as fp:
        json.dump(output_data, fp, indent=2)

    print("Phase 4.3 Evaluation complete. Saved to:", out_file)
    print("\n[Unseen 310 Eval - Calibrated (0.5 nats, 0.2)]")
    print(f"  F1: {p4_eval_calib['metrics']['f1']:.3f}, Prec: {p4_eval_calib['metrics']['precision']:.3f}, Rec: {p4_eval_calib['metrics']['recall']:.3f}, FPR: {p4_eval_calib['metrics']['false_alarm_rate']:.3f}, DetRate: {p4_eval_calib['metrics']['detection_rate']:.3f}")
    print("\n[Unseen 310 Eval - Published (1.711 bits, 0.0)]")
    print(f"  F1: {p4_eval_pub['metrics']['f1']:.3f}, Prec: {p4_eval_pub['metrics']['precision']:.3f}, Rec: {p4_eval_pub['metrics']['recall']:.3f}, FPR: {p4_eval_pub['metrics']['false_alarm_rate']:.3f}, DetRate: {p4_eval_pub['metrics']['detection_rate']:.3f}")

if __name__ == "__main__":
    main()
