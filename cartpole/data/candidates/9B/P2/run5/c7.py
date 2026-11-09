import numpy as np

NAME = "deterministic_first_action"


def transform(s0, rng):
    """Identity transformation: return an unchanged copy of s0."""
    return s0.copy()


def score(src, fu):
    """Check that both episodes take the same first action from identical initial state.
    
    Returns 1.0 if actions differ (relation violated), 0.0 if they match.
    Correctly trained agent never violates this (score <= tau where tau = 0).
    """
    return 1.0 if src.actions[0] != fu.actions[0] else 0.0
