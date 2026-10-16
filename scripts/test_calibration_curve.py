#!/usr/bin/env python3
"""
Test calibration slope and intercept fitting via logistic regression.
"""

import math

def sigmoid(z):
    if z >= 30.0: return 1.0
    elif z <= -30.0: return 0.0
    return 1.0 / (1.0 + math.exp(-z))

def fit_calibration_intercept_and_slope(y_true, probas):
    """
    Fits logistic regression: logit(P(Y=1)) = a + b * logit(p).
    Using gradient descent with momentum / Newton-Raphson.
    """
    eps = 1e-12
    z = [math.log(max(eps, min(1.0 - eps, p)) / max(eps, min(1.0 - eps, 1.0 - p))) for p in probas]
    n = len(y_true)
    
    # Initialize a=0, b=1
    a = 0.0
    b = 1.0
    lr = 0.05
    
    for it in range(2000):
        grad_a = 0.0
        grad_b = 0.0
        for i in range(n):
            pred = sigmoid(a + b * z[i])
            err = pred - y_true[i]
            grad_a += err
            grad_b += err * z[i]
        grad_a /= n
        grad_b /= n
        a -= lr * grad_a
        b -= lr * grad_b
        
    return a, b

# Quick test
y_test = [0, 0, 1, 1] * 50
p_test = [0.1, 0.2, 0.8, 0.9] * 50
a, b = fit_calibration_intercept_and_slope(y_test, p_test)
print(f"Test perfect model: Intercept={a:.4f}, Slope={b:.4f}")

p_overconfident = [0.01, 0.05, 0.95, 0.99] * 50
a2, b2 = fit_calibration_intercept_and_slope(y_test, p_overconfident)
print(f"Test overconfident model: Intercept={a2:.4f}, Slope={b2:.4f}")
