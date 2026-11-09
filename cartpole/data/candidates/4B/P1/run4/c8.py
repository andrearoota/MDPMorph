import numpy as np

NAME = "State Symmetry Action Inversion"


def transform(s0, rng):
    return -s0.copy()


def score(src, fu):
    if src.length != fu.length:
        return float('inf')
    
    steps = src.length
    violations = 0
    for i in range(steps):
        # Actions should be bitwise complements (sum to 1)
        if src.actions[i] + fu.actions[i] != 1:
            violations += 1
            
    return float(violations) / steps
