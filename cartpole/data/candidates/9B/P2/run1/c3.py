import numpy as np

NAME = "state_sign_symmetry"


def transform(s0, rng):
    # Flip all signs of the initial state to create a related test case
    return -s0.copy()


def score(src, fu):
    # For a correctly trained deterministic agent with symmetric policy:
    # Actions at corresponding states should be exactly opposite (0↔1)
    # Episode lengths and rewards should match since rewards are +1 per step
    
    # Check episode length consistency
    if src.length != fu.length:
        return float('inf')
    
    # Check that all actions are exactly opposite
    action_diff = np.sum(np.abs(src.actions.astype(int) - (1 - fu.actions.astype(int))))
    
    return float(action_diff)
