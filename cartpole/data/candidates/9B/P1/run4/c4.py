import numpy as np

NAME = "symmetry_action_inversion"


def transform(s0, rng):
    # Negate all state values to create a symmetric follow-up test case
    return -s0.copy()


def score(src, fu):
    # Measure how many time steps have non-inverted actions relative to symmetry
    # For a correct agent: action in src + action in fu = 1 at each step
    n = min(len(src.actions), len(fu.actions))
    if n == 0:
        return 0.0
    
    violations = 0.0
    for t in range(n):
        # Actions should be complementary under state negation
        expected_fu_action = 1 - src.actions[t]
        if fu.actions[t] != expected_fu_action:
            violations += 1.0
    
    return violations / n
