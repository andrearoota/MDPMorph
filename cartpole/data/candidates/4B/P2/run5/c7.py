import numpy as np

NAME = "Initial State Symmetry"


def transform(s0, rng):
    # Negate all components of the initial state to create a symmetric follow-up case.
    # Physics is symmetric under (x, v, theta, omega) -> (-x, -v, -theta, -omega).
    # A correctly trained agent should choose the opposite action for this mirrored state.
    # We use .copy() to ensure we do not modify the input array in place.
    return -s0.copy()


def score(src, fu):
    # Check if the first actions are different (symmetric).
    # If they are the same, the relation is violated.
    # Actions are 0 or 1. Opposite means src != fu.
    action_src = src.actions[0]
    action_fu = fu.actions[0]
    
    if action_src == action_fu:
        return 1.0
    else:
        return 0.0
