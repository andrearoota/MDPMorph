import numpy as np

NAME = "sign_flip_symmetry"


def transform(s0, rng):
    """Return the sign-flipped version of the initial state."""
    return -s0.copy()


def score(src, fu):
    """
    Check if actions are opposites at corresponding steps when starting from negated states.
    Returns 0 if all action pairs are opposites, otherwise returns count of mismatches.
    """
    # Compare actions at each time step until the shorter episode ends
    min_len = min(len(src.actions), len(fu.actions))
    
    violations = 0
    for t in range(min_len):
        a_src = src.actions[t]
        a_fu = fu.actions[t]
        
        # For negated state, actions should be opposite (0↔1)
        if a_src == a_fu:
            # Same action when states are flipped - violation
            violations += 1
    
    return float(violations)
