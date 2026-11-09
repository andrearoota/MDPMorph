import numpy as np

NAME = "state_symmetry_action_flip"


def transform(s0, rng):
    """Negate all observations to test environment symmetry"""
    return -s0.copy()


def score(src, fu):
    """Measure violation of action flip symmetry under state negation"""
    # Get first actions if available (handle immediate termination)
    a_src = src.actions[0] if len(src.actions) > 0 else 0
    a_fu = fu.actions[0] if len(fu.actions) > 0 else 0
    
    # For symmetric policy: action in source + action in follow-up should equal 1
    expected_sum = 1.0
    violation = abs((a_src + a_fu) - expected_sum)
    
    return float(violation)
