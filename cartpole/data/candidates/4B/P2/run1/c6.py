import numpy as np

NAME = "symmetry_action_consistency"


def transform(s0, rng):
    # Negate the initial state vector to create a spatially mirrored test case.
    # A correctly trained agent should apply the symmetric action (e.g., flip direction) 
    # in this mirrored state compared to the source state.
    return -s0


def score(src, fu):
    # The relation holds if the actions taken at step 0 are different (flipped).
    # If actions are identical, it violates the expected symmetry.
    if src.actions[0] == fu.actions[0]:
        return 1.0
    else:
        return 0.0
