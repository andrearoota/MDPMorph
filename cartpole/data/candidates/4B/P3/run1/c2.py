import numpy as np

NAME = "Symmetric State Episode Length"


def transform(s0, rng):
    # Transform the initial state by negating all components to create a symmetric follow-up test case.
    # This leverages the inherent symmetry of the CartPole environment dynamics and bounds.
    return -s0


def score(src, fu):
    # Return the absolute difference in episode lengths (total rewards).
    # A correctly trained agent should produce similar lengths for symmetric states; large differences indicate corruption.
    return float(abs(src.length - fu.length))
