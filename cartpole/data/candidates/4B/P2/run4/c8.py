import numpy as np

NAME = "Symmetric First Action"


def transform(s0, rng):
    # Transform the source initial state s0 by negating all elements.
    # This creates a mirrored physical state (x -> -x, v -> -v, theta -> -theta, w -> -w).
    # A correctly trained policy should choose the opposite action to compensate for this inversion.
    return -s0.copy()


def score(src, fu):
    # The relation holds if the first action in the follow-up episode is exactly 1 minus the source's first action.
    # This checks the symmetry of the policy at the initial step before noise affects subsequent states.
    # Score is the absolute difference from 1 (sum of actions should be 1 for symmetric response).
    return abs(src.actions[0] + fu.actions[0] - 1)
