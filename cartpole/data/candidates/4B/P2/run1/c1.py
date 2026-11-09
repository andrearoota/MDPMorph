import numpy as np

NAME = "StateInversionActionSymmetry"


def transform(s0, rng):
    # Negate all state components (position, velocity, angle, angular velocity).
    # This creates a physically symmetric state where the optimal action should be inverted.
    return -s0


def score(src, fu):
    # A correct agent chooses opposite actions for symmetric states (e.g., 0 vs 1).
    # We measure the deviation from this expectation at the first step to avoid noise interference.
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    return float(abs(a_src + a_fu - 1))
