import numpy as np

NAME = "Symmetric Action Invariance"


def transform(s0, rng):
    # Negate all state components. 
    # Physics are symmetric: -s should yield inverted optimal actions compared to s.
    return -s0.copy()


def score(src, fu):
    # If lengths differ, the symmetry is broken (physics or agent logic inconsistent).
    if src.length != fu.length:
        return 1000.0
    
    # Check if actions are bitwise inverse: action_fu == 1 - action_src
    # Mismatch occurs when |action_src + action_fu - 1| > 0
    mismatches = np.abs(src.actions + fu.actions - 1)
    return float(np.sum(mismatches))
