import numpy as np

NAME = "state_symmetry"


def transform(s0, rng):
    """Flip all signs of the state to create a symmetric follow-up test case."""
    return -s0.copy()


def score(src, fu):
    """
    Measure violation of state-sign symmetry: for opposite states,
    actions should be opposite (0 vs 1). Return number of action mismatches.
    """
    src_actions = src.actions
    fu_actions = fu.actions
    
    # Check that each action is the opposite when starting from negated state
    violations = 0.0
    for a_src, a_fu in zip(src_actions, fu_actions):
        if a_src == a_fu:
            violations += 1.0
    
    return float(violations)
