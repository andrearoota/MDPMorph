import numpy as np

NAME = "CartPoleSymmetricEpisodeLength"


def transform(s0, rng):
    # Negate all state components to create the symmetric follow-up state.
    return -s0


def score(src, fu):
    # Measure the absolute difference in episode lengths between source and follow-up.
    # A correct agent should produce similar lengths for symmetric states.
    return abs(src.length - fu.length)
