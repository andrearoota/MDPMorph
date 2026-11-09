import numpy as np

NAME = "cartpole_symmetry"


def transform(s0, rng):
    """Negate all observation values to create a symmetric follow-up state."""
    return -s0.copy()


def score(src, fu):
    """Measure violation of symmetry: actions should be flipped when states are negated.
    
    Returns the number of time steps where the action was not properly flipped.
    A correctly trained agent will have 0 violations (score = 0).
    """
    # Check that actions are properly inverted between source and follow-up episodes
    # For each step, if src.action is 0, fu.action should be 1, and vice versa
    violation_count = 0
    
    for i in range(min(len(src.actions), len(fu.actions))):
        expected_action = 1 - src.actions[i]
        actual_action = fu.actions[i]
        if actual_action != expected_action:
            violation_count += 1
    
    return float(violation_count)
