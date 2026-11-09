import numpy as np
import math

NAME = "Symmetry under state negation"


def transform(s0, rng):
    # Negate all components of the initial state to create a mirrored environment instance.
    # A correct policy should choose the complementary action (1 - action) for this mirrored state.
    return -s0


def score(src, fu):
    # Check if the actions taken at the first step respect the symmetry relation.
    # Relation: action(s) + action(-s) == 1
    if src.length > 0 and fu.length > 0:
        a_src = src.actions[0]
        a_fu = fu.actions[0]
        return float(abs(a_src + a_fu - 1))
    else:
        return 0.0
