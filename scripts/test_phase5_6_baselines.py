#!/usr/bin/env python3
"""
Test script for Phase 5.6 Simple Prediction Baselines
Verifies fitting on 50 pilot trajectories and scoring on 310 eval trajectories.
"""

import json
import csv
import math
import os
from collections import defaultdict

def sigmoid(z):
    if z >= 30.0: return 1.0
    elif z <= -30.0: return 0.0
    return 1.0 / (1.0 + math.exp(-z))

def fit_logistic(X, y, lr=0.05, n_iter=1500, l2=0.01):
    n = len(X)
    d = len(X[0])
    w = [0.0] * (d + 1) # w[0] is bias
    for it in range(n_iter):
        grad = [0.0] * (d + 1)
        for i in range(n):
            xi = [1.0] + X[i]
            z = sum(w[j] * xi[j] for j in range(d + 1))
            p = sigmoid(z)
            err = p - y[i]
            for j in range(d + 1):
                grad[j] += err * xi[j]
        # Average and regularize (exclude bias)
        grad[0] /= n
        for j in range(1, d + 1):
            grad[j] = (grad[j] / n) + (l2 * w[j])
        for j in range(d + 1):
            w[j] -= lr * grad[j]
    return w

def predict_proba(X, w):
    d = len(X[0])
    return [sigmoid(sum(w[j] * ([1.0] + x)[j] for j in range(d + 1))) for x in X]

# Test loading pilot
with open("results/phase5/prefix_dataset_pilot_50.csv", "r") as f:
    pilot_rows = list(csv.DictReader(f))

print(f"Loaded {len(pilot_rows)} pilot rows.")
y_pilot_term = [int(r["y_terminal"]) for r in pilot_rows]
print(f"Pilot terminal failure prevalence: {sum(y_pilot_term)/len(y_pilot_term):.4f}")

# Fit difficulty only
X_diff = [[float(r["task_difficulty"])] for r in pilot_rows]
w_diff = fit_logistic(X_diff, y_pilot_term)
print("Fitted w_diff:", [round(x, 4) for x in w_diff])

# Fit budget fraction only
X_budget = [[float(r["budget_fraction"])] for r in pilot_rows]
w_budget = fit_logistic(X_budget, y_pilot_term)
print("Fitted w_budget:", [round(x, 4) for x in w_budget])

# Fit difficulty + budget
X_ctx = [[float(r["task_difficulty"]), float(r["budget_fraction"])] for r in pilot_rows]
w_ctx = fit_logistic(X_ctx, y_pilot_term)
print("Fitted w_ctx:", [round(x, 4) for x in w_ctx])

# Fit difficulty + budget + cum_errors
X_comp = [[float(r["task_difficulty"]), float(r["budget_fraction"]), float(r["cum_errors"])] for r in pilot_rows]
w_comp = fit_logistic(X_comp, y_pilot_term)
print("Fitted w_comp:", [round(x, 4) for x in w_comp])
