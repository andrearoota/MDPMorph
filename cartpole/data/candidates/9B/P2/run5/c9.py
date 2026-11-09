import numpy as np

NAME = "sign_flip_episode_length_consistency"


def transform(s0, rng):
    # Negate all state components to create a symmetric test case
    s1 = -s0.copy()
    return s1


def score(src, fu):
    # Return the absolute difference in episode lengths
    # A well-trained agent should have similar performance on both states,
    # so the length difference should be small (typically < 50 steps)
    return float(abs(src.length - fu.length))
