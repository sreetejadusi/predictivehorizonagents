#!/usr/bin/env python3
"""
Prototype testing for Phase 5.7:
1. Feature extraction for Pilot (50), Eval (310), Phase 3 (120).
2. 5-fold Task-Grouped Cross-Validation on Pilot.
3. L2 Regularized Logistic Regression.
4. Interaction Logistic Regression.
5. Shallow Interpretable Decision Tree.
"""

import json
import csv
import math
import os
import random
from collections import defaultdict, Counter

def sigmoid(z):
    if z >= 30.0: return 1.0
    elif z <= -30.0: return 0.0
    return 1.0 / (1.0 + math.exp(-z))

def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0

def std_dev(vals):
    if len(vals) < 2: return 0.0
    m = mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))

def rank_vector(values):
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * len(values)
    i = 0
    n = len(values)
    while i < n:
        j = i
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks

def auroc(y_true, scores):
    n1 = sum(y_true)
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0: return 0.5
    ranks = rank_vector(scores)
    sum_rank_pos = sum(ranks[idx] for idx, y in enumerate(y_true) if y == 1)
    u = sum_rank_pos - (n1 * (n1 + 1)) / 2.0
    return u / (n1 * n0)

def prauc(y_true, scores):
    n1 = sum(y_true)
    if n1 == 0: return 0.0
    combined = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    i = 0
    total = len(combined)
    while i < total:
        j = i
        while j < total and combined[j][0] == combined[i][0]:
            if combined[j][1] == 1: tp += 1
            else: fp += 1
            j += 1
        cur_recall = tp / n1
        cur_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        if cur_recall > prev_recall:
            ap += cur_precision * (cur_recall - prev_recall)
            prev_recall = cur_recall
        i = j
    return ap

# Load pilot
with open("results/phase5/prefix_dataset_pilot_50.csv", "r") as f:
    pilot_rows = list(csv.DictReader(f))

# Group tasks in pilot
pilot_tasks = defaultdict(list)
for r in pilot_rows:
    pilot_tasks[r["task_id"]].append(r)

print(f"Pilot has {len(pilot_tasks)} distinct tasks across {len(pilot_rows)} prefix rows.")

# 5-fold task-grouped split
task_list = sorted(list(pilot_tasks.keys()))
random.seed(4242)
random.shuffle(task_list)

folds = [[] for _ in range(5)]
for idx, tid in enumerate(task_list):
    folds[idx % 5].append(tid)

for i, fld in enumerate(folds):
    n_rows = sum(len(pilot_tasks[t]) for t in fld)
    print(f"Fold {i}: {len(fld)} tasks, {n_rows} rows.")
