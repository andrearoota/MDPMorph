import numpy as np

NAME = "deterministic_action_consistency"


def transform(s0, rng):
    # Return a copy of s0 to ensure identical initial state in both episodes.
    return s0.copy()


def score(src, fu):
    # Check if the first action taken is consistent between source and follow-up.
    # For a deterministic agent with intact weights, identical inputs yield identical outputs.
    if src.actions[0] != fu.actions[0]:
        return 1.0
    else:
        return 0.0
