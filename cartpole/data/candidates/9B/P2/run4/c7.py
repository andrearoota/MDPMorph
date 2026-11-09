import numpy as np

NAME = "sign_flip_symmetry"


def transform(s0, rng):
    # Sign-flip all state components to create a symmetric test case
    return -s0.copy()


def score(src, fu):
    # For a deterministic agent on symmetric CartPole environment,
    # starting from s0 and -s0 should give equal episode lengths.
    # Return the absolute difference in lengths (should be 0 for correct behavior).
    return abs(src.length - fu.length)
