import numpy as np

NAME = "Symmetric State Action Inversion"


def transform(s0, rng):
    # Negate the initial state to create a spatially mirrored test case.
    # A correctly trained agent should select the opposite action for the mirrored state.
    return -s0.copy()


def score(src, fu):
    # Check if the first actions are identical.
    # For a correct agent respecting symmetry, actions must differ (sum to 1).
    # If they are equal, the relation is violated.
    return float(src.actions[0] == fu.actions[0])
