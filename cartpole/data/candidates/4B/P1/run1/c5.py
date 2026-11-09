import numpy as np

NAME = "StateActionSymmetry"


def transform(s0, rng):
    # Negate the initial state to create a symmetric test case.
    # The environment is symmetric: flipping all observations should result in 
    # a mirrored trajectory if the agent learns symmetrically.
    return -s0.copy()


def score(src, fu):
    # Relation: The follow-up episode (fu) should be the negation of the source episode (src).
    # Specifically: states in fu should be negatives of states in src, and actions flipped.
    
    # If lengths differ significantly, the relation is violated.
    if src.length != fu.length:
        return float(np.abs(src.length - fu.length) * 100.0)
    
    total_error = 0.0
    
    T = int(src.length)
    
    for t in range(T):
        # Check state symmetry: s_src[t] should be approximately -s_fu[t]
        # We sum the absolute differences across all 4 observation dimensions.
        state_diff = np.sum(np.abs(src.states[t] + fu.states[t]))
        total_error += state_diff
        
        # Check action symmetry: a_src[t] should be flipped (1 - a_fu[t])
        # Since actions are 0 or 1, their sum should be 1. 
        # We use abs difference from expected sum of 1 to handle potential float precision.
        action_diff = abs(src.actions[t] + fu.actions[t] - 1)
        total_error += action_diff
            
    return float(total_error)
