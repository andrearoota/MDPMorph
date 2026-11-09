import numpy as np
import math

NAME = "SymmetryInvariance"


def transform(s0, rng):
    # Negate all components of the initial state to create a mirrored scenario.
    # The CartPole physics and reward are symmetric with respect to the upright position.
    # A correctly trained agent should take the opposite action in the inverted state.
    return -s0


def score(src, fu):
    # Check if the first actions are complementary (Left/Right).
    # src.actions[0] should be 1 - fu.actions[0].
    # The relation is satisfied if sum(a_src, a_fu) equals 1.
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    return float(abs(a_src + a_fu - 1.0))
