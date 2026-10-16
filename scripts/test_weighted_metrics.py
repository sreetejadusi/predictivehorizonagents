#!/usr/bin/env python3
"""
Test Trajectory-Weighted AUROC, Brier, and PR-AUC
"""

def weighted_brier_score(y_true, scores, weights):
    total_w = sum(weights)
    return sum(w * (p - y)**2 for p, y, w in zip(scores, y_true, weights)) / total_w

def weighted_auroc(y_true, scores, weights):
    """Computes sample-weighted AUROC."""
    # Sort by score ascending
    combined = sorted(zip(scores, y_true, weights), key=lambda x: x[0])
    # Compute rank sum for positive class
    w_pos_total = sum(w for _, y, w in combined if y == 1)
    w_neg_total = sum(w for _, y, w in combined if y == 0)
    if w_pos_total == 0 or w_neg_total == 0:
        return 0.5
    
    # Weighted Mann-Whitney U:
    # U = sum_{pos i, neg j} w_i * w_j * I(score_i > score_j + 0.5 * I(score_i == score_j))
    cum_neg_weight = 0.0
    u = 0.0
    i = 0
    n = len(combined)
    while i < n:
        j = i
        pos_w_tie = 0.0
        neg_w_tie = 0.0
        while j < n and combined[j][0] == combined[i][0]:
            if combined[j][1] == 1:
                pos_w_tie += combined[j][2]
            else:
                neg_w_tie += combined[j][2]
            j += 1
        # pos items in tie beat all previous neg items, and tie with neg items in this tie group
        u += pos_w_tie * cum_neg_weight + 0.5 * pos_w_tie * neg_w_tie
        cum_neg_weight += neg_w_tie
        i = j
        
    return u / (w_pos_total * w_neg_total)

# Test simple case
y = [0, 0, 1, 1]
s = [0.1, 0.2, 0.8, 0.9]
w = [1.0, 1.0, 1.0, 1.0]
print("Equal weights AUROC:", weighted_auroc(y, s, w))
w2 = [2.0, 0.5, 0.5, 2.0]
print("Skewed weights AUROC:", weighted_auroc(y, s, w2))
