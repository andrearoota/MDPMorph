import numpy as np

NAME = "Symmetric State Length Equality"


def transform(s0, rng):
    # Return the follow-up initial state by negating all values.
    # This exploits the symmetry of the CartPole environment physics and rewards.
    return -s0.copy()


def score(src, fu):
    # Return the absolute difference in episode lengths.
    # A correctly trained agent should produce similar episode lengths for symmetric initial states.
    # Corrupted agents often fail to maintain this symmetry due to weight corruption.
    return abs(float(src.length) - float(fu.length))
