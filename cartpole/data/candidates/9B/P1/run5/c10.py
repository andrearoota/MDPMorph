import numpy as np

NAME = "symmetric_state_flip_action"


def transform(s0, rng):
    # Flip all continuous state variables to test symmetry
    return -s0.copy()


def score(src, fu):
    # For a symmetric policy: flipping the state should flip the action (0↔1)
    src_a = src.actions[0]
    fu_a = fu.actions[0]
    
    expected_a = 1 - src_a
    
    # Return violation measure (0 if relation holds, >0 if violated)
    return float(abs(src_a - expected_a))
