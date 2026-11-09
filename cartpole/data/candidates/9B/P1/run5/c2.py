import numpy as np

NAME = "state_sign_flip"


def transform(s0, rng):
    """Negate all state components to create a mirror test case."""
    return -s0.copy()


def score(src, fu):
    """
    Measures violation of action-flip symmetry under state negation.
    
    For a correctly trained agent with symmetric policy:
    - Running on s and -s should produce opposite actions at each step
    - Score = 0.0 means perfect symmetry (correct agent)
    - Higher scores indicate policy asymmetry or corruption
    """
    min_len = min(src.length, fu.length)
    if min_len == 0:
        return 0.0
    
    mismatch_count = sum(1 for i in range(min_len) 
                         if src.actions[i] != 1 - fu.actions[i])
    return float(mismatch_count / min_len)
