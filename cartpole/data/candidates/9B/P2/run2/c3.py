import numpy as np

NAME = "spatial_symmetry_action_consistency"


def transform(s0, rng):
    """Negate all observation values to create a symmetric follow-up state."""
    return -s0.copy()


def score(src, fu):
    """
    Check that the agent chooses opposite actions in negated states.
    Returns 0.0 if actions are consistent with symmetry, otherwise returns difference magnitude.
    """
    # For deterministic agent: action in s should be opposite to action in -s
    src_action = src.actions[0]
    fu_action = fu.actions[0]
    
    # Expected: if we negate state, action should flip (0→1 or 1→0)
    expected_fu_action = 1 - src_action
    
    # Return violation magnitude (0 if satisfied, larger if violated)
    return abs(fu_action - expected_fu_action)
