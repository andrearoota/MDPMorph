import numpy as np

NAME = "Action Symmetry under State Inversion"


def transform(s0, rng):
    # Negate all components of the initial state to create a mirrored test case.
    # The relation relies on the deterministic policy respecting the environment's symmetry.
    return -s0


def score(src, fu):
    # Check if the first actions taken by the agent are inverses (sum to 1).
    # If src.actions[0] is 0 (Left), fu.actions[0] should be 1 (Right) and vice versa.
    # The relation is satisfied when the sum is 1, returning 0 score.
    return float(abs(src.actions[0] + fu.actions[0] - 1.0))
