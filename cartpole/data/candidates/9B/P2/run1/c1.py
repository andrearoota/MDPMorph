import numpy as np

NAME = "state_sign_flip_symmetry"


def transform(s0, rng):
    # Negate all state components to create a symmetric follow-up state
    return -s0


def score(src, fu):
    # Check episode length consistency under state sign flip
    # For a correctly trained agent, episodes from negated states should have similar lengths
    length_diff = abs(src.length - fu.length)
    return float(length_diff)
