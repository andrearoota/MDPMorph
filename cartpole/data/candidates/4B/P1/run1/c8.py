import numpy as np
import math

NAME = "ActionSymmetry"


def transform(s0, rng):
    # Negate all components of the state vector to create a mirrored initial state.
    # The environment physics is symmetric under this transformation.
    return -s0.copy()


def score(src, fu):
    # Count steps where actions are identical instead of opposite (bitwise complement).
    min_len = min(len(src.actions), len(fu.actions))
    violations = 0
    
    for i in range(min_len):
        if src.actions[i] == fu.actions[i]:
            violations += 1
            
    return float(violations)
