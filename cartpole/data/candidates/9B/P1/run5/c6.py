import numpy as np

NAME = "state_sign_flip_symmetry"


def transform(s0, rng):
    # Negate all state values to test left-right/up-down symmetry
    return -s0.copy()


def score(src, fu):
    # Check if actions are properly inverted and rewards match
    # For correct agent: action should be flipped (0↔1) when states are negated
    # Rewards must be identical since episode dynamics are symmetric
    max_steps = min(len(src.states), len(fu.states)) - 1
    
    action_errors = 0.0
    reward_diffs = 0.0
    
    for i in range(max_steps):
        if src.actions[i] != fu.actions[i]:
            # Actions should be exactly opposite: 0↔1
            if not (src.actions[i] + fu.actions[i] == 1):
                action_errors += 1
        
        if abs(src.rewards[i] - fu.rewards[i]) > 1e-6:
            reward_diffs += 1
    
    # Return violation score that increases with errors
    return float(action_errors + reward_diffs)
