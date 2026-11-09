import numpy as np

NAME = "state_symmetry_consistency"


def transform(s0, rng):
    """Negate all state variables to create a mirrored initial state."""
    return -s0.copy()


def score(src, fu):
    """
    Check if the agent's actions are consistent under state negation.
    For a correctly trained agent, flipping all state signs should flip all action choices.
    Returns sum of absolute differences between corresponding actions (higher = more violated).
    Only compares up to min length of episodes.
    """
    min_len = min(src.length, fu.length)
    action_diff = 0.0
    
    for i in range(min_len):
        if src.actions[i] != fu.actions[i]:
            action_diff += 1.0
    
    return float(action_diff)
