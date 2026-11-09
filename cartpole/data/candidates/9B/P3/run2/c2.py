import numpy as np

NAME = "state_negation_length_consistency"


def transform(s0, rng):
    # Negate all observations (reflect through origin)
    s1 = -s0.copy()
    return s1


def score(src, fu):
    # Episode length difference should be small for symmetric policy
    return abs(src.length - fu.length)
