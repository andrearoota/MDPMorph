import numpy as np

NAME = "symmetry_action_consistency"


def transform(s0, rng):
    """Negate all state components to create a symmetric follow-up test case."""
    return -s0.copy()


def score(src, fu):
    """Check that actions are opposite when states are negated. 
    Returns 0 if symmetry holds (correct agent), larger if violated."""
    # For the source and follow-up episodes:
    # If states are negated, actions should be flipped (0 <-> 1)
    
    # Compare first action of each episode
    src_action = src.actions[0]
    fu_action = fu.actions[0]
    
    # Check if action is properly flipped
    expected_fu_action = 1 - src_action
    
    # Calculate violation measure: distance from expected behavior
    if np.isclose(src_action, fu_action):
        return abs(src_action - expected_fu_action) * 10.0  # Large penalty if same action
    else:
        return 0.0  # No violation if actions are different
    
    # Return a value <= tau (we want tau to be small like 0.5, so violations > 0 trigger detection)
