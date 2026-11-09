import numpy as np

NAME = "Symmetric Action Flip"


def transform(s0, rng):
    # Return the negated state to enforce physical symmetry (x -> -x, v -> -v, etc.)
    return -s0.copy()


def score(src, fu):
    # If start states are identical (e.g., s0 = 0), actions must be equal.
    # Symmetry relation is trivially satisfied for identical inputs (no flip needed).
    if np.allclose(src.states[0], fu.states[0]):
        return 0.0
    
    # For non-zero symmetric states, the agent should choose complementary actions.
    # Sum of actions (0 or 1) should be 1.
    action_sum = src.actions[0] + fu.actions[0]
    # Return deviation from expected sum of 1. Larger means more violated.
    return abs(action_sum - 1.0)
