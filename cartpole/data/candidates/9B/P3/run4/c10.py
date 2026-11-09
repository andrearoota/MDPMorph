import numpy as np

NAME = "SymmetryActionFlip"


def transform(s0, rng):
    # Transform the state by negating all components (x, v, theta, omega).
    # The environment dynamics and termination bounds are symmetric around 0.
    # A correct agent should choose the opposite action for the negated state.
    return -s0


def score(src, fu):
    # Check if the initial actions satisfy the symmetry relation: a + a' = 1.
    # Actions are in {0, 1}, so sum should be exactly 1 for correct agents.
    return abs(src.actions[0] + fu.actions[0] - 1.0)
