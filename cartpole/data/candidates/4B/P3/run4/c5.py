import numpy as np

NAME = "State_Symmetry_Action"


def transform(s0, rng):
    # Transform the initial state by negating all components to create a mirrored scenario.
    # A correct deterministic agent should respond with an opposite action in this mirrored state.
    return -s0


def score(src, fu):
    # Relation: The first actions taken must differ under state negation (XOR relation).
    # If the actions are the same, the symmetry is violated.
    # Score returns 1.0 if actions are identical (violation), 0.0 otherwise.
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    
    if a_src == a_fu:
        return 1.0
    else:
        return 0.0
