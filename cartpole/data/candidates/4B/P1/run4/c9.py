import numpy as np

NAME = "state_symmetry_action_flip"


def transform(s0, rng):
    # Create a mirrored initial state by negating all components.
    return -s0.copy()


def score(src, fu):
    # Count action mismatches and length differences to measure symmetry violation.
    mismatch_count = 0
    min_len = min(src.length, fu.length)
    
    for i in range(min_len):
        # Expected sum of actions for symmetric states is 1 (0+1 or 1+0)
        if src.actions[i] + fu.actions[i] != 1:
            mismatch_count += 1
    
    length_diff = abs(src.length - fu.length)
    
    return float(mismatch_count + length_diff)
