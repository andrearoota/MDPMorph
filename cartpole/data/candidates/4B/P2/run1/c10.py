import numpy as np

NAME = "DeterministicPolicyConsistency"


def transform(s0, rng):
    # Return an identical copy of the initial state to test policy determinism at t=0.
    return s0.copy()


def score(src, fu):
    # Check if the actions taken at the first step are identical for both episodes.
    # If they differ, the relation is violated (score > tau).
    if src.actions[0] != fu.actions[0]:
        return 1.0
    else:
        return 0.0
