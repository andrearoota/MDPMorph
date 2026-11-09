import numpy as np
import math

NAME = "State Symmetry"


def transform(s0, rng):
    # Negate all components of the state vector to create a physically symmetric starting state.
    return -s0


def score(src, fu):
    # A correctly trained agent should yield identical episode lengths for symmetric starting states.
    # The score is the absolute difference in step counts.
    return abs(float(src.length) - float(fu.length))
