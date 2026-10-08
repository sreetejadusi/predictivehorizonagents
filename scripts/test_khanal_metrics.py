import math
from khanal_metrics import compute_vaf, compute_mop_entropy, detect_mop, calibrate_mop_thresholds

def test_vaf():
    # Long task pass rates for 5 tasks: [0.1, 0.2, 0.1, 0.3, 0.0] -> var is ~0.013
    long_passes = [0.1, 0.2, 0.1, 0.3, 0.0]
    # Short task pass rates for 5 tasks: [0.9, 0.8, 0.9, 0.8, 0.8] -> var is ~0.003
    short_passes = [0.9, 0.8, 0.9, 0.8, 0.8]
    
    vaf = compute_vaf(long_passes, short_passes)
    assert vaf > 1.0, f"VAF {vaf} should be > 1.0"
    print(f"VAF Test Passed: {vaf:.4f}")

def test_mop_entropy():
    # A single repeating tool
    traj1 = ["read"] * 5
    ents = compute_mop_entropy(traj1, window_size=5)
    assert ents[-1] == 0.0, "Entropy of uniform window should be 0"
    
    # Diverse tools
    traj2 = ["read", "write", "search", "execute", "list"]
    ents = compute_mop_entropy(traj2, window_size=5)
    # H(t) = -5 * (1/5 * ln(1/5)) = ln(5) ~ 1.609
    expected = math.log(5)
    assert abs(ents[-1] - expected) < 1e-5, f"Expected {expected}, got {ents[-1]}"
    print("MOP Entropy Test Passed")

def test_mop_detection():
    # Start uniform, then spike to diverse (meltdown simulation where it loops erratically)
    traj = ["read"] * 5 + ["read", "write", "search", "execute", "list"]
    ents = compute_mop_entropy(traj, window_size=5)
    
    # At t=9, window is diverse, H ~ 1.609
    # At t=4, window is uniform, H = 0.0
    # delta = 1.0, theta_h = 1.0
    mop_idx = detect_mop(ents, theta_h=1.0, delta=1.0, window_size=5)
    assert mop_idx == 8, f"MOP should trigger at index 8, got {mop_idx}"
    print("MOP Detection Test Passed")

def test_mop_calibration():
    # Two trajectories: one clear meltdown, one normal
    meltdown_traj = ["read"] * 5 + ["read", "write", "search", "execute", "list"]
    normal_traj = ["read", "write", "read", "write", "read"]
    
    data = [
        (meltdown_traj, True),
        (normal_traj, False)
    ]
    
    best_pair = calibrate_mop_thresholds(data, window_size=5)
    # With theta=1.0, delta=1.0, meltdown_traj triggers (1.6 > 1.0, 1.6-0 > 1.0).
    # normal_traj entropy oscillates around 0.67, so it won't trigger theta=1.0.
    # Therefore, (1.0, 1.0) or similar should yield perfect F1.
    assert best_pair[0] is not None
    print(f"MOP Calibration Test Passed: Selected pair {best_pair}")

if __name__ == "__main__":
    test_vaf()
    test_mop_entropy()
    test_mop_detection()
    test_mop_calibration()
