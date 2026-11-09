import numpy as np

NAME = "State Action Symmetry at Step 0"


def transform(s0, rng):
    """
    Transforms the initial state by negating all coordinates (x, v, theta, omega).
    This creates a symmetric state in the inverted environment.
    """
    return -s0


def score(src, fu):
    """
    Checks if the action taken at step 0 is consistent with state symmetry.
    Relation: src_actions[0] + fu_actions[0] == 1 (bitwise negation).
    Score returns 0 if satisfied, > 0 if violated.
    """
    # Actions are integers 0 or 1. 
    # If correct agent respects symmetry: action_src + action_fu = 1.
    # Violation means sum != 1.
    action_src = src.actions[0]
    action_fu = fu.actions[0]
    
    violation_score = abs(action_src + action_fu - 1)
    return float(violation_score)
