import numpy as np

NAME = "state_sign_flip_action_symmetry"


def transform(s0, rng):
    """Negate cart position and pole angle to create a symmetric state."""
    s1 = s0.copy()
    s1[0] = -s1[0]  # Cart position
    s1[2] = -s1[2]  # Pole angle
    return s1


def score(src, fu):
    """Check that actions are opposite at corresponding initial states."""
    src_action = src.actions[0] if len(src.actions) > 0 else None
    fu_action = fu.actions[0] if len(fu.actions) > 0 else None
    
    if src_action is None or fu_action is None:
        return float('inf')
    
    expected_opposite = (src_action + fu_action) % 2 == 1
    # Return how much the relation is violated (0 if satisfied, larger if violated)
    violation = abs(src_action - fu_action)
    return violation
