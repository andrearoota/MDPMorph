import numpy as np

NAME = "spatial_symmetry"


def transform(s0, rng):
    # Transform s0 by negating all components to create a symmetric state.
    # The agent should respond with an opposite action for this inverted state.
    return -s0.copy()


def score(src, fu):
    # Check if the first actions are opposites (0 vs 1).
    # src.actions[0] and fu.actions[0] should sum to 1 for a symmetric policy.
    # If they are equal (e.g., both 0), this indicates a violation of symmetry.
    action_sum = src.actions[0] + fu.actions[0]
    return float(abs(action_sum - 1))
