import numpy as np
import math

NAME = "CartPoleSymmetryAction"


def transform(s0, rng):
    # Negate all state components (position, velocity, angle, angular velocity).
    # This exploits the physical symmetry of the CartPole environment.
    return -s0


def score(src, fu):
    # Check if actions are complementary (0 becomes 1, 1 becomes 0).
    # For a symmetric policy: action(s) + action(-s) should equal 1.
    # Return the deviation from this expectation.
    return float(abs(src.actions[0] + fu.actions[0] - 1))
