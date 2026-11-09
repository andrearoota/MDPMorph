import numpy as np

NAME = "state_symmetry"


def transform(s0, rng):
    """Negate all observations to create a symmetric test case for symmetry testing."""
    return -s0.copy()


def score(src, fu):
    """Count action mismatches between source and flipped episodes up to minimum length."""
    min_len = min(src.length, fu.length)
    
    violations = 0
    for t in range(min_len):
        # For a symmetric policy: if action is 0 at state s, it should be 1 at state -s
        expected_opposite_action = 1 - src.actions[t]
        
        if fu.actions[t] != expected_opposite_action:
            violations += 1
    
    return float(violations)
