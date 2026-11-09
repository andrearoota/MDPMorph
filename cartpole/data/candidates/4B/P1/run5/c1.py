import numpy as np

NAME = "StateInversionActionSymmetry"


def transform(s0, rng):
    # Negate all state components to create the symmetric initial state.
    # We do not use rng as no randomness is required for this transformation.
    return -s0.copy()


def score(src, fu):
    # Check if episode lengths match (symmetry implies same termination behavior).
    if abs(src.length - fu.length) > 1e-6:
        return 1.0
    
    # Check if actions are bitwise complements at each step.
    min_len = min(src.length, fu.length)
    for t in range(min_len):
        if src.actions[t] + fu.actions[t] != 1:
            return 1.0
            
    return 0.0
