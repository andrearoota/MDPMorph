import numpy as np

NAME = "CartPoleSymmetry"


def transform(s0, rng):
    # Reflect all state coordinates to test policy symmetry under state reflection.
    return -s0.copy()


def score(src, fu):
    # Measure deviation from the expected action symmetry: action(s) + action(-s) == 1.
    # Returns a float representing the violation strength.
    return float(abs(src.actions[0] + fu.actions[0] - 1))
