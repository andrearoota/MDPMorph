import numpy as np

NAME = "state_symmetry"


def transform(s0, rng):
    """Negate all observations to create a symmetric test case."""
    return -s0.copy()


def score(src, fu):
    """Measure violation of action symmetry under state negation.
    
    For a correctly trained agent, if src takes action a at step t,
    then fu should take action 1-a at step t (opposite action).
    Returns the number of mismatches up to min episode length.
    """
    violations = 0
    max_steps = min(len(src.actions), len(fu.actions))
    
    for t in range(max_steps):
        expected_action = 1 - fu.actions[t]
        if src.actions[t] != expected_action:
            violations += 1
    
    return float(violations)
