import numpy as np

NAME = "Symmetric Action Invariance"


def transform(s0, rng):
    # Negate all state components to create a physically symmetric initial condition.
    # A correctly trained agent should respond with inverted actions in this state.
    return -s0.copy()


def score(src, fu):
    # Relation: For every step t, action_src[t] + action_fu[t] == 1.
    # If lengths differ or actions don't sum to 1, it is a violation.
    
    src_len = src.length
    fu_len = fu.length
    
    # Length mismatch indicates a violation of the symmetric termination logic
    if src_len != fu_len:
        return float(abs(src_len - fu_len))
    
    mismatches = np.sum((src.actions + fu.actions) != 1).astype(float)
    return mismatches
