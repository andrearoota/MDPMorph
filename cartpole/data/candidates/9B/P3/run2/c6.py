import numpy as np

NAME = "state_symmetry_action"


def transform(s0, rng):
    """Negate all state values to create a symmetric follow-up test case."""
    return -s0.copy()


def score(src, fu):
    """Measure violation of action symmetry when states are negated.
    
    For a correctly trained agent with symmetric physics, the actions in
    opposite (negated) states should be opposites. We check if src.action + fu.action == 1.
    """
    expected_sum = 1.0
    actual_sum = float(src.actions[0]) + float(fu.actions[0])
    return abs(actual_sum - expected_sum)
