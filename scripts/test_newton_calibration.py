#!/usr/bin/env python3
import math

def sigmoid(z):
    if z >= 30.0: return 1.0
    elif z <= -30.0: return 0.0
    return 1.0 / (1.0 + math.exp(-z))

def fit_calibration_newton_raphson(y_true, probas):
    """
    Fits logistic regression: logit(P(Y=1)) = a + b * logit(p).
    Using exact 2x2 Newton-Raphson algorithm.
    """
    eps = 1e-12
    z = [math.log(max(eps, min(1.0 - eps, p)) / max(eps, min(1.0 - eps, 1.0 - p))) for p in probas]
    n = len(y_true)
    
    # Initialize
    a = 0.0
    b = 1.0
    
    for it in range(25):
        # Compute gradient and Hessian
        g_a = 0.0
        g_b = 0.0
        H_aa = 0.0
        H_ab = 0.0
        H_bb = 0.0
        
        for i in range(n):
            eta = a + b * z[i]
            p = sigmoid(eta)
            w = p * (1.0 - p)
            err = p - y_true[i]
            
            g_a += err
            g_b += err * z[i]
            H_aa += w
            H_ab += w * z[i]
            H_bb += w * z[i] * z[i]
            
        # Add small ridge to Hessian for numerical stability
        H_aa += 1e-4
        H_bb += 1e-4
        
        # 2x2 matrix inversion
        det = H_aa * H_bb - H_ab * H_ab
        if abs(det) < 1e-12:
            break
            
        inv_aa = H_bb / det
        inv_ab = -H_ab / det
        inv_bb = H_aa / det
        
        delta_a = inv_aa * g_a + inv_ab * g_b
        delta_b = inv_ab * g_a + inv_bb * g_b
        
        a -= delta_a
        b -= delta_b
        
        if abs(delta_a) < 1e-6 and abs(delta_b) < 1e-6:
            break
            
    return a, b

# Test with synthetic calibrated data
p_syn = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] * 100
# Sample y with probability p
import random
random.seed(42)
y_syn = [1 if random.random() < p else 0 for p in p_syn]

a, b = fit_calibration_newton_raphson(y_syn, p_syn)
print(f"Synthetic calibrated data: Intercept={a:.4f}, Slope={b:.4f}")
