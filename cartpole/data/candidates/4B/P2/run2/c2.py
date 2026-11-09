import numpy as np

NAME = "Action Symmetry Inversion"


def transform(s0, rng):
    # Invert the initial state to exploit the symmetry of the CartPole physics.
    # A symmetric policy should choose the opposite action for the inverted state.
    return -s0.copy()


def score(src, fu):
    # The relation is that the action at step 0 should be bitwise NOT of the source action.
    # If the actions are the same, the symmetry property is violated.
    # Returns 1.0 if violated (score > tau), 0.0 otherwise.
    a_src = int(src.actions[0])
    a_fu = int(fu.actions[0])
    
    if a_src == a_fu:
        return 1.0
    else:
        return 0.0
