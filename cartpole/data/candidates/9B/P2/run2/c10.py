import numpy as np

NAME = "deterministic_policy_consistency"


def transform(s0, rng):
    # Return an identical copy of the source initial state
    # This creates a follow-up test case with the same starting conditions
    return s0.copy()


def score(src, fu):
    # For a deterministic agent starting from the same state,
    # action sequences must be identical regardless of environment noise.
    # Return 1.0 if actions differ (violation), else 0.0 (satisfied).
    if src.actions.shape != fu.actions.shape:
        return float('inf')
    return float(np.any(src.actions != fu.actions))
