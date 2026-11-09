import numpy as np

NAME = "policy_determinism"


def transform(s0, rng):
    return s0.copy()


def score(src, fu):
    # For a deterministic agent from identical initial states,
    # actions must be identical at each step (before noise causes divergence).
    # This detects policy corruption or non-deterministic faults.
    return float(np.sum(src.actions != fu.actions))
