import numpy as np

NAME = "episode_length_continuity"


def transform(s0, rng):
    # Add small perturbation to create related test case
    return s0 + rng.normal(0, 0.01, size=4)


def score(src, fu):
    # Check if episode lengths are too different
    length_diff = abs(src.length - fu.length)
    return float(length_diff)
