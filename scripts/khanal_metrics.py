import math
from collections import Counter
from typing import List, Dict, Tuple

def compute_vaf(long_task_passes: List[float], short_task_passes: List[float]) -> float:
    """
    Computes the Variance Amplification Factor (VAF).
    VAF = var(pass@1 | long) / var(pass@1 | short)
    Where variance is taken over tasks in the duration bucket.
    """
    def variance(data: List[float]) -> float:
        n = len(data)
        if n < 2:
            return 0.0
        mean = sum(data) / n
        return sum((x - mean) ** 2 for x in data) / (n - 1)
        
    var_long = variance(long_task_passes)
    var_short = variance(short_task_passes)
    
    if var_short == 0:
        return float('inf') if var_long > 0 else 0.0
        
    return var_long / var_short

def compute_mop_entropy(trajectory: List[str], window_size: int = 5) -> List[float]:
    """
    Computes the sliding-window tool-call entropy for MOP.
    H(t) = -sum p_t * log(p_t)
    where p_t is the proportion of tool calls in [t - window_size, t].
    Note: The paper's definition of window [t-w, t] has size w+1, but it divides by w.
    We'll interpret it as a window of size w ending at t (i.e. elements t-w+1 to t).
    """
    entropies = []
    # According to definition: window size w=5.
    for t in range(len(trajectory)):
        # To strictly use a window of size w ending at t:
        start_idx = max(0, t - window_size + 1)
        window = trajectory[start_idx:t+1]
        
        # Calculate distribution
        counts = Counter(window)
        w_actual = len(window)
        
        h = 0.0
        for tool, count in counts.items():
            p = count / w_actual
            if p > 0:
                h -= p * math.log(p) # Natural log used typically, or log2. We use natural log.
        entropies.append(h)
        
    return entropies

def detect_mop(entropies: List[float], theta_h: float, delta: float, window_size: int = 5) -> int:
    """
    Detects the Meltdown Onset Point (MOP).
    Returns the step index (0-based) where MOP occurs, or -1 if no meltdown.
    Condition: H(t) > theta_h AND H(t) - H(t-w) > delta
    """
    for t in range(len(entropies)):
        h_t = entropies[t]
        
        # H(t-w): if t-w < 0, entropy is considered 0 or we just don't check.
        # We assume H(t-w) is 0 if before start, or we only check when t >= w.
        # "H(t*) - H(t*-w) > delta"
        prev_idx = t - window_size
        h_prev = entropies[prev_idx] if prev_idx >= 0 else 0.0
        
        if h_t > theta_h and (h_t - h_prev) > delta:
            return t
    return -1

def calibrate_mop_thresholds(labeled_pilot_data: List[Tuple[List[str], bool]], window_size: int = 5) -> Tuple[float, float]:
    """
    Calibrates theta_H and delta to maximize F1 score on a labeled pilot set.
    Grid: (theta_H, delta) in {0.5, 1.0, 1.5, 2.0} x {0.2, 0.5, 1.0}
    labeled_pilot_data: List of (trajectory, is_meltdown_ground_truth)
    """
    theta_grid = [0.5, 1.0, 1.5, 2.0]
    delta_grid = [0.2, 0.5, 1.0]
    
    best_f1 = -1.0
    best_pair = (None, None)
    
    # Precompute entropies for efficiency
    precomputed = []
    for traj, true_meltdown in labeled_pilot_data:
        ents = compute_mop_entropy(traj, window_size)
        precomputed.append((ents, true_meltdown))
        
    for theta in theta_grid:
        for delta in delta_grid:
            tp = fp = tn = fn = 0
            for ents, true_meltdown in precomputed:
                mop_idx = detect_mop(ents, theta, delta, window_size)
                pred_meltdown = (mop_idx != -1)
                
                if pred_meltdown and true_meltdown: tp += 1
                elif pred_meltdown and not true_meltdown: fp += 1
                elif not pred_meltdown and not true_meltdown: tn += 1
                else: fn += 1
                
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            
            if f1 > best_f1:
                best_f1 = f1
                best_pair = (theta, delta)
                
    return best_pair
