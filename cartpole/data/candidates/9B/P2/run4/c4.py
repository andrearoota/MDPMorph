import numpy as np

NAME = "state_reflection_symmetry"


def transform(s0, rng):
    # Reflect all state dimensions (negate values) to create a symmetric test case
    return -s0.copy()


def score(src, fu):
    # Episode lengths should be nearly identical under state reflection for a correct agent
    # The difference in episode lengths measures how strongly the relation is violated
    length_diff = abs(src.length - fu.length)
    return length_diff
