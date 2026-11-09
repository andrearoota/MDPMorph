import numpy as np

NAME = "state_negation_action_reversal"


def transform(s0, rng):
    """Negate all state components to create a symmetric follow-up case."""
    return -s0.copy()


def score(src, fu):
    """Measure violation by comparing actions at each step. 
    Returns the count of mismatched actions (higher = more violated)."""
    # Episode lengths should be equal for valid symmetry
    length_diff = abs(src.length - fu.length)
    
    # Actions should be opposite when states are negated
    action_mismatch = 0.0
    min_len = min(src.length, fu.length)
    for t in range(min_len):
        expected_action = 1 - src.actions[t] if src.actions[t] is not None else (1 - fu.actions[t])
        # Check if actions are opposite or both invalid
        if src.actions[t] != fu.actions[t]:
            action_mismatch += 1.0
    
    return length_diff + action_mismatch
