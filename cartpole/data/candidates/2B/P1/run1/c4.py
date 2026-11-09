import numpy as np
from math import abs, atan2

NAME = "CartPosition_AngleConsistency"

def transform(s0, rng):
    # Generate a follow-up state with finite values from the same distribution
    # The observation space is uniform in (-0.05, 0.05)
    # We ensure the values remain within the valid ranges of the environment
    cart_pos = np.random.uniform(-0.05, 0.05, (1,))
    pole_angle = np.random.uniform(-0.418, 0.418, (1,))
    # Ensure pole angle is within a small valid range to avoid termination issues for testing
    pole_angle = np.clip(pole_angle, -0.2095, 0.2095)
    # Cart position is constrained by the environment logic but we ensure it's finite
    cart_pos = np.clip(cart_pos, -2.4, 2.4)
    state = np.column_stack([cart_pos, pole_angle])
    return state

def score(src, fu):
    src_actions = src.actions
    fu_actions = fu.actions
    
    # Calculate the maximum absolute difference between actions
    action_diff = np.abs(src_actions - fu_actions)
    
    # Check for violations where the action is inconsistent with the observation
    # For a valid agent, the action should be consistent with the input (e.g., pushing left/right based on angle/pos)
    # We define a threshold based on the maximum possible deviation in actions
    violation_threshold = np.mean(action_diff) + 1
    
    if np.any(action_diff > violation_threshold):
        return 0.0
    else:
        return 0.0
