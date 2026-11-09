import numpy as np

NAME = "Action Consistency under Perturbation"


def transform(s0, rng):
    """
    Adds small random noise to the initial state to create a follow-up test case.
    This tests whether the agent's decision is stable for minor changes in input state.
    """
    # Add uniform noise in the range [-0.02, 0.02] to each dimension of s0
    noise = rng.uniform(-0.02, 0.02, size=4)
    return s0 + noise


def score(src, fu):
    """
    Checks if the first action taken is consistent between source and follow-up episodes.
    Returns 1.0 if actions differ (violation), 0.0 if they match (satisfied).
    """
    # Ensure both traces have at least one step before accessing actions
    if src.length == 0 or fu.length == 0:
        return 1.0
    
    # Compare the action taken at the first step
    if src.actions[0] != fu.actions[0]:
        return 1.0
    else:
        return 0.0
