import numpy as np

NAME = "SymmetricActionConsistency"


def transform(s0, rng):
    # Create a symmetric initial state by negating all observations.
    # A correctly trained agent should exploit this symmetry (pushing left on one side
    # corresponds to pushing right on the mirrored side).
    return -s0


def score(src, fu):
    # Check if the first actions are complementary (sum to 1).
    # For a symmetric policy: action(s) + action(-s) = 1.
    # A faulty agent may not learn this symmetry, leading to score > tau.
    return abs(float(src.actions[0] + fu.actions[0]) - 1.0)
