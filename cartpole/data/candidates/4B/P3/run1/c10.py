import numpy as np

NAME = "CartPole State Symmetry"


def transform(s0, rng):
    # Transform: Negate all components of the state (x, v, theta, w).
    # CartPole physics and termination conditions are symmetric under this transformation.
    # A correctly trained agent should respect this symmetry by choosing the opposite action.
    return -s0.copy()


def score(src, fu):
    # Relation: Actions at step 0 must be symmetric (sum to 1).
    # This checks if the policy respects state inversion symmetry at the start of the episode.
    # Correctly trained agent satisfies this; corrupted agents violate it due to broken weights.
    a_src = int(src.actions[0])
    a_fu = int(fu.actions[0])
    return float(abs(a_src + a_fu - 1))
