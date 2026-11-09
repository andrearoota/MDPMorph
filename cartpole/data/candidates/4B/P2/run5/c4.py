import numpy as np

NAME = "Symmetric Initial Action"


def transform(s0, rng):
    # Transform the initial state by negating all components.
    # This creates a symmetric state (-s) relative to s.
    return -s0.copy()


def score(src, fu):
    # Relation: For symmetric states s and -s, the agent should take complementary actions (a and 1-a).
    # We check if the first actions sum to 1.
    # Score is the absolute deviation from 1. Larger means more violated.
    a_src = src.actions[0]
    a_fu = fu.actions[0]
    return abs(a_src + a_fu - 1)
