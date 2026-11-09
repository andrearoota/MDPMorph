import numpy as np

NAME = "cartpole_symmetry_action_consistency"


def transform(s0, rng):
    """Create a mirrored state by negating cart position and pole angle."""
    s_mirror = s0.copy()
    s_mirror[0] = -s_mirror[0]  # Cart position: x -> -x
    s_mirror[2] = -s_mirror[2]  # Pole angle: theta -> -theta
    return s_mirror


def score(src, fu):
    """Measure violation of action symmetry under state mirroring.
    
    A correctly trained deterministic agent should take opposite first actions
    when given mirrored states (negated cart position and pole angle).
    """
    # Get first actions from both episodes
    src_action = src.actions[0] if len(src.actions) > 0 else -1
    fu_action = fu.actions[0] if len(fu.actions) > 0 else -1
    
    # Expected: opposite actions for mirrored states
    expected_opposite = (src_action != fu_action).astype(float)
    
    # Return how much this expectation is violated
    # If both take same action on mirrored states, score is 1.0 (violated)
    # If they take opposite actions, score is 0.0 (not violated)
    return float(src_action == fu_action)
