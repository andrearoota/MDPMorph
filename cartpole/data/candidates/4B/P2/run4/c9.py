import numpy as np

NAME = "Action Symmetry under State Inversion"


def transform(s0, rng):
    # Create a mirrored initial state by negating all components.
    # The CartPole physics are symmetric with respect to sign inversion of the state vector.
    # A correctly trained agent should select the complementary action (1 - a) for the mirrored state.
    return -s0.copy()


def score(src, fu):
    # Check if the initial actions satisfy the symmetry relation: a_src + a_fu = 1.
    # src.actions[0] and fu.actions[0] are the actions chosen at step 0.
    # The score quantifies the violation of this relation (0 for perfect compliance).
    return float(abs(src.actions[0] + fu.actions[0] - 1.0))
