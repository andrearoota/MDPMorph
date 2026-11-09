import numpy as np

NAME = "Symmetric Episode Length"


def transform(s0, rng):
    # The CartPole environment is symmetric with respect to negating all state variables.
    # A correctly trained agent should produce episodes of equal length for s and -s.
    return -s0.copy()


def score(src, fu):
    # Measure the magnitude of violation by checking if episode lengths differ.
    return abs(float(src.length) - float(fu.length))
