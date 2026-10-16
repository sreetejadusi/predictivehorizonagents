#!/usr/bin/env python3
"""
Test pure Python Decision Tree for Trajectory Risk Modeling
"""

import math

class TreeNode:
    def __init__(self, is_leaf=False, prob=0.5, feat_idx=None, threshold=None, left=None, right=None, n_samples=0):
        self.is_leaf = is_leaf
        self.prob = prob
        self.feat_idx = feat_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.n_samples = n_samples

def impurity_gini(y):
    if not y: return 0.0
    p = sum(y) / len(y)
    return 2.0 * p * (1.0 - p) # Gini = 1 - p^2 - (1-p)^2 = 2p(1-p)

def build_tree(X, y, depth=0, max_depth=3, min_samples_leaf=20, laplace=1.0):
    n = len(y)
    p = (sum(y) + laplace) / (n + 2.0 * laplace) # Laplace smoothed
    
    if depth >= max_depth or n < 2 * min_samples_leaf:
        return TreeNode(is_leaf=True, prob=p, n_samples=n)
    
    best_gain = -1.0
    best_split = None
    curr_imp = impurity_gini(y)
    
    d = len(X[0])
    for j in range(d):
        vals = sorted(list(set(row[j] for row in X)))
        if len(vals) <= 1:
            continue
        # Candidate thresholds: midpoints
        for k in range(len(vals) - 1):
            thresh = (vals[k] + vals[k+1]) / 2.0
            
            y_left = [y[i] for i in range(n) if X[i][j] <= thresh]
            y_right = [y[i] for i in range(n) if X[i][j] > thresh]
            
            if len(y_left) < min_samples_leaf or len(y_right) < min_samples_leaf:
                continue
                
            imp_left = impurity_gini(y_left)
            imp_right = impurity_gini(y_right)
            gain = curr_imp - ((len(y_left)/n) * imp_left + (len(y_right)/n) * imp_right)
            
            if gain > best_gain:
                best_gain = gain
                best_split = (j, thresh)
                
    if best_split is None or best_gain <= 1e-5:
        return TreeNode(is_leaf=True, prob=p, n_samples=n)
        
    j, thresh = best_split
    X_left = [X[i] for i in range(n) if X[i][j] <= thresh]
    y_left = [y[i] for i in range(n) if X[i][j] <= thresh]
    X_right = [X[i] for i in range(n) if X[i][j] > thresh]
    y_right = [y[i] for i in range(n) if X[i][j] > thresh]
    
    left_node = build_tree(X_left, y_left, depth + 1, max_depth, min_samples_leaf, laplace)
    right_node = build_tree(X_right, y_right, depth + 1, max_depth, min_samples_leaf, laplace)
    
    return TreeNode(is_leaf=False, prob=p, feat_idx=j, threshold=thresh, left=left_node, right=right_node, n_samples=n)

def predict_tree_row(node, x):
    if node.is_leaf:
        return node.prob
    if x[node.feat_idx] <= node.threshold:
        return predict_tree_row(node.left, x)
    else:
        return predict_tree_row(node.right, x)

def print_tree(node, feat_names, indent=""):
    if node.is_leaf:
        print(f"{indent}-> Leaf (N={node.n_samples}): Risk = {node.prob:.3f}")
        return
    fname = feat_names[node.feat_idx]
    print(f"{indent}IF {fname} <= {node.threshold:.3f}:")
    print_tree(node.left, feat_names, indent + "  ")
    print(f"{indent}ELSE ({fname} > {node.threshold:.3f}):")
    print_tree(node.right, feat_names, indent + "  ")

# Quick test with synthetic data
X_test = [[1.0, 0.0], [2.0, 1.0], [1.0, 5.0], [3.0, 4.0]] * 10
y_test = [0, 0, 1, 1] * 10
tree = build_tree(X_test, y_test, max_depth=2, min_samples_leaf=5)
print("Test Tree:")
print_tree(tree, ["featA", "featB"])
