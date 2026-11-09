import numpy as np

NAME = "Action Symmetry under State Negation"


def transform(s0, rng):
    # Mirror the initial state by negating all observation values.
    # In a symmetric environment with a trained policy, this leads to 
    # mirrored action sequences (Action 0 becomes Action 1).
    return -s0


def score(src, fu):
    # If episode lengths differ, the symmetry relation is violated immediately.
    if src.length != fu.length:
        return float(100)

    mismatch_count = 0
    for t in range(src.length):
        # For a symmetric policy, action at state s should be bitwise NOT of action at state -s.
        # Action 0 (Left) should correspond to Action 1 (Right) in the mirrored state.
        if src.actions[t] + fu.actions[t] != 1:
            mismatch_count += 1
            
    return float(mismatch_count)
