import numpy as np

NAME = "symmetry_action_consistency"


def transform(s0, rng):
    # Invert the state vector to create a symmetric counterpart. 
    # Physics dictates that pushing 'Right' on inverted state mirrors 'Left' on original state.
    return -s0


def score(src, fu):
    # Check if actions at step 0 are consistent with the symmetry relation.
    # Relation: Action for s should be opposite to Action for -s.
    # Violation: Actions are identical.
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    
    # If actions are the same, it's a violation (score > 0).
    # If actions are different, it's satisfied (score = 0).
    if a_src == a_fu:
        return 1.0
    else:
        return 0.0
